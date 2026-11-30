"""A NeMo ASR model behind the sidecar protocol: Parakeet, Canary, any `ASRModel`.

What is timed as `engine_ms` is `model.transcribe` on samples already in memory, the call
you would make yourself. Applying the request's decoding settings
(`change_decoding_strategy`) is preparation and is timed apart, as `state_ms`; it runs
only when the settings differ from the last request's.

Settings, by NeMo's own names:

- `decoding.<path>`: a field of the model's decoding config, e.g. `decoding.strategy`,
  `decoding.beam.beam_size`. Every request starts from the model's own config, so
  nothing carries over; a path the config does not have is refused.
- `timestamps`: ask the model for segment timestamps (off by default, as in NeMo).
- `pnc`: punctuation and capitals, for models told what to do by a prompt (Canary).
- `language`: for those same models, the spoken language; a model that cannot be told
  it (Parakeet, a CTC or RNNT model) refuses it.
"""

import copy
from array import array
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from paribus_sidecar import RequestError, Stopwatch

_DECODING = "decoding."


@dataclass(frozen=True)
class Source:
    """Which model to load and where.

    Attributes:
        model: A Hugging Face repo id, or the path of a `.nemo` file.
        revision: The repo's commit, tag or branch; pin a commit for a result you can repeat.
        device: Where the model runs: `cpu`, `cuda`, `cuda:1`, `mps`.
        languages: The languages the model knows, ISO 639-1: NeMo models do not all say,
            so they are given where the model is named.
        checkpoint: The `.nemo` file that was loaded, once it is known.
    """

    model: str
    revision: str = "main"
    device: str = "cpu"
    languages: tuple[str, ...] = ()
    checkpoint: str = ""


@dataclass(frozen=True)
class Library:
    """The parts of NeMo, torch and OmegaConf the engine calls, so tests can fake them.

    Attributes:
        versions: `nemo`, `torch` and `cuda` versions, for `hello`.
        prompted: The class of models told the language by a prompt (EncDecMultiTaskModel).
        to_dict: A decoding config as plain dicts.
        to_config: Plain dicts as a decoding config NeMo accepts.
        inference: A context without gradients (torch.inference_mode).
    """

    versions: dict[str, str]
    prompted: type
    to_dict: Callable[[Any], dict[str, Any]]
    to_config: Callable[[dict[str, Any]], Any]
    inference: Callable[[], AbstractContextManager[Any]]


@dataclass(frozen=True)
class Request:
    """One `run`'s settings, sorted by where they go.

    Attributes:
        language: The language to tell the model, None for its own choice.
        decoding: Decoding config paths and their values.
        timestamps: Whether to ask for segment timestamps.
        pnc: Punctuation and capitals, for prompted models.
    """

    language: str | None
    decoding: dict[str, Any]
    timestamps: bool
    pnc: bool


def parse_request(params: dict[str, Any], prompted: bool) -> Request:
    """Sort `params` by where they go.

    Raises:
        RequestError: For a setting this model does not have, or a value of the wrong type.
    """
    decoding = {}
    for key, value in params.items():
        if key.startswith(_DECODING):
            decoding[key.removeprefix(_DECODING)] = value
        elif key in ("language", "pnc") and not prompted:
            raise RequestError(f"this model cannot be given `{key}`: it takes no prompt")
        elif key in ("timestamps", "pnc") and not isinstance(value, bool):
            raise RequestError(f"`{key}` must be true or false, got {value!r}")
        elif key not in ("language", "timestamps", "pnc"):
            raise RequestError(f"unknown setting `{key}`")
    language = params.get("language")
    return Request(
        language=None if language is None else str(language),
        decoding=decoding,
        timestamps=params.get("timestamps", False),
        pnc=params.get("pnc", True),
    )


def with_overrides(defaults: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """A copy of the decoding config with `overrides` (dotted paths) applied.

    Raises:
        RequestError: If a path is not in the config: NeMo would ignore it silently.
    """
    config = copy.deepcopy(defaults)
    for path, value in overrides.items():
        *parents, leaf = path.split(".")
        node: Any = config
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
        if not isinstance(node, dict) or leaf not in node:
            raise RequestError(f"the decoding config has no `{path}`")
        node[leaf] = value
    return config


def flat(config: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Nested dicts as dotted paths: `{"beam": {"beam_size": 4}}` → `{"beam.beam_size": 4}`."""
    out: dict[str, Any] = {}
    for key, value in config.items():
        if isinstance(value, dict) and value:
            out |= flat(value, f"{prefix}{key}.")
        else:
            out[f"{prefix}{key}"] = value
    return out


def segments(hypothesis: Any, duration_s: float) -> list[dict[str, Any]]:
    """The protocol's segments from a NeMo hypothesis.

    With timestamps, NeMo's own segments (`timestamp["segment"]`, in seconds); without,
    one segment over the whole clip.
    """
    stamps = getattr(hypothesis, "timestamp", None)
    if isinstance(stamps, dict) and stamps.get("segment"):
        return [
            {"t0": float(s["start"]), "t1": float(s["end"]), "text": str(s["segment"])}
            for s in stamps["segment"]
        ]
    return [{"t0": 0.0, "t1": duration_s, "text": str(hypothesis.text or "")}]


class NemoEngine:
    """A loaded NeMo model answering `hello` and `run`."""

    def __init__(self, model: Any, source: Source, library: Library) -> None:
        """Keep the model and settle its decoding config to every default NeMo fills in."""
        self._model = model
        self._source = source
        self._library = library
        self._prompted = isinstance(model, library.prompted)
        model.change_decoding_strategy(None)  # merges the config with NeMo's own defaults
        self._defaults = library.to_dict(model.cfg.decoding)
        self._applied = self._defaults

    def hello(self) -> dict[str, Any]:
        """The model, its languages, NeMo's and torch's versions and the device."""
        versions = self._library.versions
        source = self._source
        return {
            "sample_rate": int(self._model.cfg.sample_rate),
            "languages": list(source.languages),
            "forces_language": self._prompted,
            "engine": {
                "name": "nemo",
                "version": versions["nemo"],
                "commit": "unknown",
                "backends": [source.device],
                "system_info": f"torch {versions['torch']}, cuda {versions['cuda']}",
            },
            "binding": None,
            "model": {
                "path": source.model,
                "revision": source.revision,
                "commit": snapshot_commit(Path(source.checkpoint)),
                "checkpoint": source.checkpoint,
                "class": type(self._model).__name__,
            },
            "ctx_params": {"device": source.device},
        }

    def run(self, samples: "array[float]", params: dict[str, Any]) -> dict[str, Any]:
        """Transcribe one channel with the model's defaults plus `params`."""
        request = parse_request(params, self._prompted)
        decoding = with_overrides(self._defaults, request.decoding)
        with Stopwatch() as state:
            self._set_decoding(decoding)
        audio = np.frombuffer(samples, dtype=np.float32)
        kwargs = self._transcribe_kwargs(request)
        with self._library.inference(), Stopwatch() as watch:
            hypotheses = self._model.transcribe(
                [audio], batch_size=1, verbose=False, return_hypotheses=True, **kwargs
            )
        if isinstance(hypotheses, tuple):  # (best, all) from some RNNT models
            hypotheses = hypotheses[0]
        applied: dict[str, Any] = {"timestamps": request.timestamps}
        if self._prompted:
            applied |= {"pnc": request.pnc, "language": request.language}
        return {
            "engine_ms": watch.ms,
            "state_ms": state.ms,
            "language": request.language,
            "params": flat(decoding, _DECODING) | applied,
            "segments": segments(hypotheses[0], len(audio) / self._model.cfg.sample_rate),
        }

    def close(self) -> None:
        """Let the model go."""
        self._model = None

    def _set_decoding(self, decoding: dict[str, Any]) -> None:
        """Rebuild NeMo's decoder only when the config differs from the last request's."""
        if decoding != self._applied:
            self._model.change_decoding_strategy(self._library.to_config(decoding))
            self._applied = decoding

    def _transcribe_kwargs(self, request: Request) -> dict[str, Any]:
        """`transcribe`'s own arguments: timestamps, and the prompt for a prompted model."""
        kwargs: dict[str, Any] = {"timestamps": request.timestamps}
        if self._prompted:
            kwargs["pnc"] = "yes" if request.pnc else "no"
            if request.language is not None:
                kwargs |= {"source_lang": request.language, "target_lang": request.language}
        return kwargs


def checkpoint(source: Source, download: Callable[..., str]) -> Path:
    """The `.nemo` file to load: the given path, or the one in the repo at `revision`.

    Raises:
        FileNotFoundError: If the repo holds no `.nemo` file, or more than one.
    """
    path = Path(source.model).expanduser()
    if path.suffix == ".nemo" and path.is_file():
        return path
    folder = Path(download(repo_id=source.model, revision=source.revision, allow_patterns="*.nemo"))
    found = sorted(folder.glob("*.nemo"))
    if len(found) != 1:
        raise FileNotFoundError(f"expected one .nemo file in {source.model}, found {found}")
    return found[0]


def snapshot_commit(path: Path) -> str:
    """The repo commit a checkpoint was downloaded at: its Hugging Face snapshot folder.

    `revision` may be a branch (`main`) that moves; the snapshot's sha is what was run.
    A local file outside the Hugging Face cache has none: "unknown".
    """
    if path.parent.parent.name == "snapshots":
        return path.parent.name
    return "unknown"


def load_engine(source: Source) -> NemoEngine:
    """Import NeMo, load the model on its device, and wrap it; slow, done before `hello`."""
    import nemo
    import torch
    from huggingface_hub import snapshot_download
    from nemo.collections.asr.models import ASRModel, EncDecMultiTaskModel
    from omegaconf import OmegaConf

    path = checkpoint(source, snapshot_download)
    try:
        model = ASRModel.restore_from(str(path), map_location=torch.device(source.device))
    except TypeError as error:
        if "MPS" not in str(error):
            raise
        raise RuntimeError(
            f"{source.model} holds float64 tensors, which MPS does not support; "
            "run it with --device cpu or cuda"
        ) from error
    model.eval()
    library = Library(
        versions={
            "nemo": nemo.__version__,
            "torch": torch.__version__,
            "cuda": str(torch.version.cuda),
        },
        prompted=EncDecMultiTaskModel,
        # Enums (BlankLMScoreMode) as their names: JSON has no enums, and NeMo turns the
        # names back into enums when it merges the config.
        to_dict=lambda config: OmegaConf.to_container(config, resolve=True, enum_to_str=True),
        to_config=OmegaConf.create,
        inference=torch.inference_mode,
    )
    return NemoEngine(model, replace(source, checkpoint=str(path)), library)
