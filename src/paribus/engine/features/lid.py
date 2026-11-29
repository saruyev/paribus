"""Language identification: which language each channel, and each stretch of it, is in.

paribus ships no LID model of its own. A `LanguageId` wraps a public model (SpeechBrain's
ECAPA on VoxLingua107) or the user's own one behind one small protocol. Such models score
a fixed window of audio against every language they know, with probabilities that sum
to one (a window is in one language, unlike AudioSet's classes). The helpers here do the
rest: `windows` cuts a channel, `language_windows` scores every window, `pool` turns the
windows into one answer per channel, and `restrict` keeps only the languages a caller
expects, so "English or Spanish?" is not answered with Galician.

Scores are kept per window as well as pooled, because a call can switch language: one
answer for a whole French call with an English sentence in it hides the sentence. LIDs
are built from YAML by `build_lid`, and a new one is added with `register_lid`, never by
editing this module.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from paribus.engine.audio import AudioData, Samples, per_channel, windows
from paribus.engine.registry import Registry
from paribus.engine.types import normalize_language

# Language code -> probability, for one window or one channel; the values sum to 1.
type LangScores = dict[str, float]

# Language probabilities shaped (windows, languages), in the order of the model's labels.
type Probs = npt.NDArray[np.float32]

# How much of each window is audio rather than zero padding, in (0, 1]: all 1 but the
# last. A model that can ignore padding (ECAPA takes relative lengths) is given it.
type Lengths = npt.NDArray[np.float32]

# What a model wrapper supplies: windows (windows, frames) and their lengths -> Probs.
type Classify = Callable[[Samples, Lengths], Probs]


class LanguageId(Protocol):
    """A language-ID model, as the rest of paribus sees it.

    Like a VAD or a tagger, it takes audio exactly as the pipeline has it and never mixes
    channels; a model that needs another rate resamples its own copy.
    """

    @property
    def languages(self) -> Sequence[str]:
        """Return the codes of the languages the model knows, in the order of its outputs."""
        ...

    def scores(self, audio: AudioData) -> list[LangScores]:
        """Return every channel's language probabilities, pooled over its windows."""
        ...

    def window_scores(self, audio: AudioData) -> list[list[LangScores]]:
        """Return every channel's language probabilities per window, in time order."""
        ...


class LidConfig(BaseModel):
    """Settings every language-ID model has.

    Attributes:
        type: The registered LID type.
        name: Tells two configs of one type apart in reports; defaults to `type`.
        window_s: Length of the windows scored, in seconds. Short windows can see a
            switch of language but know less about each stretch.
        pool: How windows become one answer per channel: `mean` averages the
            probabilities; `log_mean` averages their logarithms, so a language has to be
            likely in every window, not just very likely in one.
        threads: CPU threads the model may use; one by default, so speeds compare fairly.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str
    name: str | None = None
    window_s: float = Field(default=10.0, gt=0)
    pool: Literal["mean", "log_mean"] = "mean"
    threads: int = Field(default=1, ge=1)

    @property
    def label(self) -> str:
        """Return the name shown in reports: `name` if set, else `type`."""
        return self.name or self.type


class EcapaConfig(LidConfig):
    """Settings of SpeechBrain's ECAPA-TDNN language ID, trained on VoxLingua107.

    Attributes:
        model: Hugging Face model id of the checkpoint.
        revision: Commit sha of the checkpoint; pin it so a rerun scores with the same
            weights. None takes the latest, which is fine only for trying things out.
        batch_size: Windows scored at once; more is faster and uses more memory.
    """

    type: Literal["ecapa"] = "ecapa"
    model: str = "speechbrain/lang-id-voxlingua107-ecapa"
    revision: str | None = None
    batch_size: int = Field(default=8, ge=1)


def language_code(label: str) -> str:
    """Turn a model's label into a language code: `en: English` -> `en`, `iw` -> `he`.

    A code with no ISO 639-1 form (`haw`, `ceb`) is kept as the model writes it, in lower
    case, rather than failing: the model knows that language even if ISO 639-1 does not.
    """
    code = label.split(":", 1)[0].strip()
    try:
        return normalize_language(code)
    except ValueError:
        return code.lower()


def pool(
    scores: Sequence[LangScores], how: str, weights: Sequence[float] | None = None
) -> LangScores:
    """Turn one channel's per-window scores into one answer that sums to 1.

    `weights` (default: all equal) count each window by how much audio it holds, so a
    last window of half a second does not weigh as much as a full one.

    Raises:
        ValueError: If there are no windows, or not one weight per window.
    """
    if not scores:
        raise ValueError("pooling needs at least one window")
    shares = np.ones(len(scores)) if weights is None else np.asarray(weights, dtype=np.float64)
    if len(shares) != len(scores):
        raise ValueError(f"{len(shares)} weights for {len(scores)} windows")
    codes = list(scores[0])
    table = np.array([[window[code] for code in codes] for window in scores], dtype=np.float64)
    if how == "log_mean":
        tiny = 1e-12  # a probability of exactly 0 would make every log mean minus infinity
        pooled = np.exp(np.average(np.log(np.maximum(table, tiny)), axis=0, weights=shares))
    else:
        pooled = np.average(table, axis=0, weights=shares)
    return _normalized(dict(zip(codes, pooled.tolist(), strict=True)))


def window_lengths(frames: int, sample_rate: int, window_s: float) -> Lengths:
    """How much of each window `windows` cuts is audio, in (0, 1]: 1 but for the last one."""
    size = max(1, round(window_s * sample_rate))
    count = max(1, -(-frames // size))
    lengths = np.ones(count, dtype=np.float32)
    lengths[-1] = max(frames - (count - 1) * size, 1) / size
    return lengths


def restrict(scores: LangScores, allowed: Sequence[str]) -> LangScores:
    """Keep only the `allowed` languages and renormalize them to sum to 1.

    This is the caller's knowledge, not the model's: a support line knows its calls are in
    English or Spanish, and a Spanish call should not come back as Galician.

    Raises:
        ValueError: If an allowed code is not one the model knows, so a typo cannot pass
            for a language with probability zero.
    """
    unknown = [code for code in allowed if code not in scores]
    if unknown:
        raise ValueError(f"the model does not know the languages {unknown}")
    return _normalized({code: scores[code] for code in allowed})


def language_windows(
    audio: AudioData,
    sample_rate: int,
    classify: Classify,
    labels: Sequence[str],
    config: LidConfig,
) -> list[list[LangScores]]:
    """Score every window of every channel: the usual body of `LanguageId.window_scores`.

    Each channel of a copy at `sample_rate` is cut into windows of `config.window_s`, and
    `classify` scores them all at once: (windows, frames) and their `Lengths` ->
    (windows, languages). A model wrapper only has to supply `classify` and its labels.
    """
    codes = [language_code(label) for label in labels]

    def channel(samples: Samples) -> list[LangScores]:
        """Score the windows of one channel."""
        cut = windows(samples, sample_rate, config.window_s)
        probs = classify(cut, window_lengths(samples.shape[0], sample_rate, config.window_s))
        return [dict(zip(codes, row.tolist(), strict=True)) for row in probs]

    return per_channel(audio, sample_rate, channel)


def language_channels(
    audio: AudioData,
    sample_rate: int,
    classify: Classify,
    labels: Sequence[str],
    config: LidConfig,
) -> list[LangScores]:
    """Score every channel, pooled by `config.pool` with windows weighed by their length.

    This is the usual body of `LanguageId.scores`.
    """
    frames = round(audio.samples.shape[1] * sample_rate / audio.sample_rate)
    weights = window_lengths(frames, sample_rate, config.window_s).tolist()
    return [
        pool(scores, config.pool, weights)
        for scores in language_windows(audio, sample_rate, classify, labels, config)
    ]


def _normalized(scores: Mapping[str, float]) -> LangScores:
    """Scale scores to sum to 1; all zeros become equal shares (nothing is known)."""
    total = sum(scores.values())
    if total <= 0:
        return {code: 1 / len(scores) for code in scores}
    return {code: value / total for code, value in scores.items()}


# LID types by the `type` key of their config.
LIDS: Registry[LidConfig, LanguageId] = Registry("LID")


def register_lid[C: LidConfig](
    lid_type: str, config_cls: type[C], factory: Callable[[C], LanguageId]
) -> None:
    """Make `lid_type` buildable by `build_lid`; a type can be registered only once.

    Raises:
        ValueError: If `lid_type` is already registered.
    """
    LIDS.register(lid_type, config_cls, factory)


def build_lid(raw: Mapping[str, Any]) -> LanguageId:
    """Build a LID from its YAML settings, validated by the config class of its `type`.

    Raises:
        ValueError: If `type` is missing or not registered.
        ValidationError: If the settings do not match the type's config.
    """
    return LIDS.build(raw)


def _ecapa(config: EcapaConfig) -> LanguageId:
    """Build the ECAPA LID, importing it only now, since it needs `paribus[lid]`.

    Raises:
        ImportError: If `speechbrain` or `torch` is not installed.
    """
    try:
        from paribus.engine.features.ecapa_lid import load_ecapa
    except ModuleNotFoundError as error:
        if error.name not in {"speechbrain", "torch"}:
            raise
        raise ImportError("LID type 'ecapa' needs the extra: pip install 'paribus[lid]'") from None
    return load_ecapa(config)


register_lid("ecapa", EcapaConfig, _ecapa)
