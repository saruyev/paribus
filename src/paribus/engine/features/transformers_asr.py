"""Any ASR model transformers knows: the `transformers-asr` type.

transformers carries many ASR families natively (Parakeet CTC and TDT, wav2vec2, LASR,
Moonshine, Canary, Qwen3-ASR, Voxtral, Granite Speech...). They come in two kinds, and
this type reads each the way transformers itself does:

- **unprompted** models (CTC, transducers, plain encoder-decoders) go through the
  `automatic-speech-recognition` pipeline. They cannot be told the language. Long audio
  is read in one pass, or in overlapping chunks when `chunk_length_s` is set, and the
  pipeline gives timestamps where the model has them (`timestamps`, CTC only today).
- **prompted** models are asked in words: "transcribe this, in Spanish". How to ask, and
  how to read the answer back, differs per family, so each family is a `Family` in a
  small registry keyed by transformers' `model_type`. A model whose type has a family is
  prompted and can be told the language; the built-in families (Canary, Qwen3-ASR) live
  in `transformers_families`, and a new one is added with `register_family`, the way a
  user's plugin does.

Whisper is refused here: `whisper-transformers` reads it, language detection and
long-form modes included, and two half-different Whisper paths would only blur a grid.

Only wall time is measured: transformers has no engine time of its own. Long audio is
the model's to handle: nothing here cuts it, so what a model does past its training
length is a result, not a skip.
"""

import gc
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.asr import (
    AsrConfig,
    check_language,
    register_asr,
    transcribe_channels,
)
from paribus.engine.types import TextSegment, Transcript

# `max_new_tokens: auto`: room for fast speech, ~3x what Chinese or Japanese (~4 tokens
# a second) or fast English (~5) need, plus a margin for short clips. A model's own
# generation config often has none (Canary: transformers then stops at 20 tokens) or one
# too small for long audio (Qwen3-ASR: 512), which would cut speech, not measure it.
TOKENS_PER_SECOND = 12
TOKEN_MARGIN = 64

# What `generate` does when the generation config leaves a value None.
_WHEN_UNSET: dict[str, Any] = {"num_beams": 1, "do_sample": False}

# One piece of decoded text: (start s, end s or None when the model gave none, text).
type Piece = tuple[float, float | None, str]


@dataclass(frozen=True)
class Ask:
    """What a prompted model is asked to do with one channel.

    Attributes:
        samples: The channel, at the processor's sampling rate.
        sample_rate: That rate.
        language: ISO 639-1 code to transcribe in; None leaves it to the model.
        model: The Hugging Face repo, for processors that want it in the request.
        prompt: The config's `prompt`: the family's own request arguments.
    """

    samples: Samples
    sample_rate: int
    language: str | None
    model: str
    prompt: Mapping[str, Any]


@dataclass(frozen=True)
class Heard:
    """What a prompted model answered, read back.

    Attributes:
        text: The transcript.
        language: ISO 639-1 code of the language the model says it wrote in; None when
            it does not say.
    """

    text: str
    language: str | None = None


@dataclass(frozen=True)
class Family:
    """How one family of prompted models is asked to transcribe, and read back.

    Attributes:
        ask: (processor, ask) -> the model's inputs, as `generate` takes them.
        read: (processor, the tokens the model generated after its prompt) -> answer.
    """

    ask: Callable[[Any, Ask], Any]
    read: Callable[[Any, Any], Heard]


# Prompted families by transformers' `model_type`.
FAMILIES: dict[str, Family] = {}


def register_family(model_type: str, family: Family) -> None:
    """Make models of `model_type` prompted; a type can be registered only once.

    Raises:
        ValueError: If `model_type` already has a family.
    """
    if model_type in FAMILIES:
        raise ValueError(f"model type {model_type!r} already has a family")
    FAMILIES[model_type] = family


@dataclass(frozen=True)
class Decoded:
    """What one channel decoded to.

    Attributes:
        text: The whole text, as the model wrote it.
        pieces: The text, piece by piece, where the model times it; else one piece.
        language: ISO 639-1 code of the language written in; None if unknown.
    """

    text: str
    pieces: list[Piece]
    language: str | None = None


# What the loader builds: one channel at the processor's rate and the language to
# expect (None: the model decides) -> what it decoded.
type Decode = Callable[[Samples, str | None], Decoded]


class TransformersAsrConfig(AsrConfig):
    """Settings of a transformers ASR model; None leaves a value to transformers.

    Attributes:
        model: Hugging Face repo of the weights, in transformers' format.
        revision: Commit sha of the weights; pin it so a rerun uses the same.
        device: `cpu`, `cuda` or `mps`.
        dtype: `float32`, `float16` or `bfloat16`.
        chunk_length_s: Unprompted models: read long audio in chunks this long; None
            reads it in one pass.
        stride_length_s: Unprompted, chunked: the overlap on each side of a chunk; None
            is transformers' default, a sixth of the chunk.
        batch_size: Unprompted, chunked: chunks decoded at once.
        timestamps: Unprompted models: `word` or `char` timestamps where the pipeline
            has them; `none` gives the text as one segment.
        prompt: Prompted models: the family's own request arguments (Canary's
            `punctuation`, Qwen3-ASR's `prompt` of context words), passed as they are.
        max_new_tokens: Prompted models: the most tokens one answer may have. `auto`
            gives each clip room for fast speech (`TOKENS_PER_SECOND` of audio plus
            `TOKEN_MARGIN`), so speech is never cut and a loop stops at a few times
            its length; a number is one limit for every clip.
    """

    type: Literal["transformers-asr"] = "transformers-asr"
    model: str
    revision: str | None = None
    device: Literal["cpu", "cuda", "mps"] = "cpu"
    dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    chunk_length_s: float | None = Field(default=None, gt=0)
    stride_length_s: float | None = Field(default=None, ge=0)
    batch_size: int = Field(default=1, ge=1)
    timestamps: Literal["none", "word", "char"] = "none"
    prompt: dict[str, Any] = Field(default_factory=dict)
    max_new_tokens: Annotated[int, Field(ge=1)] | Literal["auto"] = "auto"

    def token_budget(self, duration_s: float) -> int:
        """The token limit of one answer about `duration_s` of audio."""
        if self.max_new_tokens == "auto":
            return math.ceil(duration_s * TOKENS_PER_SECOND) + TOKEN_MARGIN
        return self.max_new_tokens


@dataclass(frozen=True)
class Loaded:
    """A loaded model and what is known about it, as `load_transformers_asr` finds them.

    Attributes:
        decode: Decodes one channel.
        sample_rate: The rate the model's processor reads.
        prompted: Whether the model is prompted, so it can be told the language.
        runtime: Framework, versions, device, precision and weights, for `runtime()`.
        settings: How the model reads audio and decodes, defaults included.
    """

    decode: Decode
    sample_rate: int
    prompted: bool
    runtime: dict[str, str]
    settings: dict[str, Any]


class TransformersAsr:
    """A transformers ASR model, one channel at a time at its processor's rate."""

    def __init__(self, config: TransformersAsrConfig, loaded: Loaded) -> None:
        """Keep a loaded model; `load_transformers_asr` builds one from the config."""
        self._config = config
        self._loaded: Loaded | None = loaded
        self.sample_rate = loaded.sample_rate

    @property
    def languages(self) -> Sequence[str]:
        """The configured languages, as the model's authors state them."""
        return self._config.languages

    @property
    def forces_language(self) -> bool:
        """Only a prompted model can be told the language."""
        return self._open().prompted

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """Transcribe every channel, the language forced or left to the model."""
        check_language(self, language)
        return transcribe_channels(audio, self.sample_rate, self._one, language)

    def runtime(self) -> dict[str, str]:
        """Versions of `transformers` and torch, device, precision and the weights' commit."""
        return dict(self._open().runtime)

    def settings(self) -> dict[str, Any]:
        """What reading and decoding used.

        That is the model's generation config, the way the audio was read, the family's
        request arguments, and `options`.
        """
        return dict(self._open().settings)

    def close(self) -> None:
        """Drop the model, so its weights are freed before the next model loads."""
        self._loaded = None
        gc.collect()

    def _open(self) -> Loaded:
        """The loaded model.

        Raises:
            RuntimeError: If the model was closed.
        """
        if self._loaded is None:
            raise RuntimeError("this transformers-asr model was closed")
        return self._loaded

    def _one(self, samples: Samples, language: str | None) -> Transcript:
        """Transcribe one channel; timed pieces become segments, empty ones dropped.

        The text is the model's own, not the pieces joined: `char` pieces are letters.
        """
        decoded = self._open().decode(samples, language)
        duration = samples.shape[0] / self.sample_rate
        segments = [
            TextSegment(start=start, end=max(duration if end is None else end, start), text=text)
            for start, end, text in ((s, e, t.strip()) for s, e, t in decoded.pieces)
            if text
        ]
        return Transcript(
            text=decoded.text.strip(),
            segments=segments,
            language=decoded.language,
        )


def load_transformers_asr(config: TransformersAsrConfig) -> TransformersAsr:
    """Load the weights once, here, so only transcription is timed.

    A model whose `model_type` has a family is read as prompted, any other through the
    pipeline.

    Raises:
        ImportError: If transformers or torch is not installed.
        ValueError: If the model is Whisper, which `whisper-transformers` reads, or has
            no feature extractor.
    """
    try:
        import torch
        import transformers
    except ImportError as error:
        raise ImportError(
            "ASR type 'transformers-asr' needs the extra: pip install 'paribus[transformers-asr]'"
        ) from error
    torch.set_num_threads(config.threads)
    model_type = transformers.AutoConfig.from_pretrained(
        config.model, revision=config.revision
    ).model_type
    if model_type == "whisper":
        raise ValueError(f"{config.model} is Whisper: use the 'whisper-transformers' type")
    family = FAMILIES.get(model_type)
    loaded = _prompted(config, family) if family else _unprompted(config)
    return TransformersAsr(config, loaded)


def _runtime(config: TransformersAsrConfig, model: Any, path: str) -> dict[str, str]:
    """What the model runs on, and which weights: the commit transformers resolved."""
    import torch
    import transformers

    return {
        "framework": "transformers",
        "version": transformers.__version__,
        "torch": torch.__version__,
        "device": config.device,
        "dtype": config.dtype,
        "model": config.model,
        "commit": snapshot_commit(config.model, config.revision),
        "model_type": model.config.model_type,
        "path": path,
    }


def snapshot_commit(model: str, revision: str | None) -> str:
    """The commit of the weights loaded, or `unknown`.

    The commit is the snapshot folder `model` resolved to in the Hugging Face cache;
    `unknown` is for a local folder or a cache that does not say.
    """
    from huggingface_hub import try_to_load_from_cache

    try:
        found = try_to_load_from_cache(model, "config.json", revision=revision)
    except ValueError:  # a local path is not a repo id
        return "unknown"
    if not isinstance(found, str):
        return "unknown"
    snapshot = Path(found).parent
    return snapshot.name if snapshot.parent.name == "snapshots" else "unknown"


def generation_defaults(model: Any) -> dict[str, Any]:
    """What `generate` applies unless told otherwise.

    That is the model's generation config, flat, its unset values replaced by what
    transformers then does, None ones left out (they only matter when sampling). Empty for
    a model that does not generate (CTC).
    """
    config = getattr(model, "generation_config", None)
    if config is None:
        return {}
    flat = {key: value for key, value in config.to_dict().items() if not isinstance(value, dict)}
    unset = {key: value for key, value in _WHEN_UNSET.items() if flat.get(key) is None}
    return {key: value for key, value in (flat | unset).items() if value is not None}


def _unprompted(config: TransformersAsrConfig) -> Loaded:
    """Read the model through the `automatic-speech-recognition` pipeline."""
    import torch
    import transformers

    chunking: dict[str, Any] = {}
    if config.chunk_length_s is not None:
        stride = config.stride_length_s
        chunking = {
            "chunk_length_s": config.chunk_length_s,
            "stride_length_s": config.chunk_length_s / 6 if stride is None else stride,
            "batch_size": config.batch_size,
        }
    pipe = transformers.pipeline(
        "automatic-speech-recognition",
        model=config.model,
        revision=config.revision,
        dtype=getattr(torch, config.dtype),
        device=config.device,
        **chunking,
    )
    if pipe.feature_extractor is None:
        raise ValueError(f"{config.model} has no feature extractor, so it reads no audio")
    rate = int(pipe.feature_extractor.sampling_rate)
    call: dict[str, Any] = {}
    if config.timestamps != "none":
        call["return_timestamps"] = config.timestamps
    if config.options:
        call["generate_kwargs"] = dict(config.options)

    def decode(samples: Samples, language: str | None) -> Decoded:
        """One channel through the pipeline; `language` is always None here."""
        result: Any = pipe({"raw": samples, "sampling_rate": rate}, **call)
        return Decoded(str(result["text"]), pipeline_pieces(result))

    reading = {"reader": pipe.type, "dtype": config.dtype, "timestamps": config.timestamps}
    settings = generation_defaults(pipe.model) | reading | chunking | config.options
    return Loaded(decode, rate, False, _runtime(config, pipe.model, "pipeline"), settings)


def pipeline_pieces(result: Mapping[str, Any]) -> list[Piece]:
    """The pipeline's timed chunks as pieces, or all its text as one open piece."""
    chunks = result.get("chunks") or []
    if not chunks:
        return [(0.0, None, str(result.get("text", "")))]
    return [
        (float(chunk["timestamp"][0] or 0.0), _end(chunk["timestamp"][1]), str(chunk["text"]))
        for chunk in chunks
    ]


def _prompted(config: TransformersAsrConfig, family: Family) -> Loaded:
    """Read the model the way its family asks: processor, `generate`, read back."""
    import torch
    import transformers

    dtype = getattr(torch, config.dtype)
    processor = transformers.AutoProcessor.from_pretrained(  # type: ignore[no-untyped-call]
        config.model, revision=config.revision
    )
    model = transformers.AutoModelForSpeechSeq2Seq.from_pretrained(
        config.model, revision=config.revision, dtype=dtype
    ).to(config.device)
    model.eval()
    rate = int(processor.feature_extractor.sampling_rate)

    def decode(samples: Samples, language: str | None) -> Decoded:
        """Ask about one channel, generate, and read the answer back."""
        ask = Ask(samples, rate, language, config.model, config.prompt)
        inputs = family.ask(processor, ask).to(config.device, dtype=dtype)
        limit = {"max_new_tokens": config.token_budget(samples.shape[0] / rate)}
        with torch.inference_mode():
            generated = model.generate(**inputs, **(limit | config.options))
        ids = getattr(generated, "sequences", generated)
        heard = family.read(processor, new_tokens(model, inputs, ids))
        return Decoded(heard.text, [(0.0, None, heard.text)], heard.language or language)

    prompt = {f"prompt.{key}": value for key, value in config.prompt.items()}
    budget: int | str = config.max_new_tokens
    if budget == "auto":
        budget = f"auto: {TOKENS_PER_SECOND} per second + {TOKEN_MARGIN}"
    reading = {"reader": "prompted", "dtype": config.dtype, "max_new_tokens": budget} | prompt
    settings = generation_defaults(model) | reading | config.options
    return Loaded(decode, rate, True, _runtime(config, model, "prompted"), settings)


def new_tokens(model: Any, inputs: Mapping[str, Any], ids: Any) -> Any:
    """The tokens of the first sequence that come after its prompt.

    `generate` returns the prompt and the answer together: the decoder prompt of an
    encoder-decoder (Canary), the whole chat of a decoder-only model (Qwen3-ASR).
    """
    key = "decoder_input_ids" if model.config.is_encoder_decoder else "input_ids"
    prompt = inputs.get(key)
    return ids[0, 0 if prompt is None else prompt.shape[1] :]


def _end(value: Any) -> float | None:
    """A chunk's end time; None when the model left it open."""
    return None if value is None else float(value)


register_asr("transformers-asr", TransformersAsrConfig, load_transformers_asr)

# The built-in families register themselves on import, the way a user's plugin does.
from paribus.engine.features import transformers_families  # noqa: E402, F401
