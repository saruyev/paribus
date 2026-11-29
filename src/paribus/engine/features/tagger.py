"""Audio tagging: how likely music, noise and speech are in a record's audio.

paribus ships no tagger of its own. A `Tagger` wraps a public AudioSet model (AST,
EfficientAT) or the user's own one behind one small protocol. Such models score
hundreds of classes ("Pop music", "Guitar", "Static", ...) on windows of a few seconds;
a slice rule needs a few words (`music_prob > 0.5`). The helpers here bridge the two:
`windows` cuts a channel the way the model was trained, `group_scores` turns class
probabilities into group scores (a group's score is its most likely class), and `pool`
turns windows into one score per group for the whole channel.

Which classes make up which group is data, not code: `audioset_groups.yaml` next to
this module, overridable per config. Taggers are built from YAML by `build_tagger`, and
a new one is added with `register_tagger`, never by editing this module.
"""

from collections.abc import Callable, Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt
import yaml
from pydantic import BaseModel, ConfigDict, Field

from paribus.engine.audio import AudioData, Samples, per_channel

# Group name -> probability for one channel, e.g. {"music": 0.93, "speech": 0.99}.
type Tags = dict[str, float]

# Group name -> its score in every window of one channel, in time order.
type WindowScores = dict[str, list[float]]

# Class probabilities shaped (windows, classes), in the order of the model's labels.
type Probs = npt.NDArray[np.float32]

_GROUPS_FILE = Path(__file__).with_name("audioset_groups.yaml")
_LABELS_FILE = Path(__file__).with_name("audioset_labels.txt")


class Tagger(Protocol):
    """An audio tagger, as the rest of paribus sees it.

    Like a VAD, a tagger takes audio exactly as the pipeline has it and never mixes
    channels; a model that needs another rate resamples its own copy (see
    `tag_channels`), and that cost is part of the tagger's cost.
    """

    @property
    def labels(self) -> Sequence[str]:
        """Return the model's class names, in the order of its outputs."""
        ...

    def tags(self, audio: AudioData) -> list[Tags]:
        """Return the group scores of every channel, in channel order.

        Mono audio gives a list with one entry. Each entry has one score in [0, 1] per
        group of the tagger's config, pooled over windows as the config says.
        """
        ...

    def window_scores(self, audio: AudioData) -> list[WindowScores]:
        """Return every channel's group scores per window, before pooling.

        `tags` is these pooled; the benchmark uses them to compare ways of pooling
        without running the model again.
        """
        ...


@cache
def default_groups() -> dict[str, list[str]]:
    """Return the shipped AudioSet groups, read once from `audioset_groups.yaml`."""
    with _GROUPS_FILE.open(encoding="utf-8") as handle:
        groups: dict[str, list[str]] = yaml.safe_load(handle)
    return groups


@cache
def audioset_labels() -> list[str]:
    """Return the 527 AudioSet class names in model output order, for checkpoints without names."""
    lines = _LABELS_FILE.read_text(encoding="utf-8").splitlines()
    return [line for line in lines if line and not line.startswith("#")]


class TaggerConfig(BaseModel):
    """Settings every tagger has.

    Attributes:
        type: The registered tagger type.
        name: Tells two configs of one type apart in reports; defaults to `type`.
        groups: Group name -> the model classes it is made of. Defaults to the shipped
            AudioSet groups.
        window_s: Length of the windows the model scores, in seconds. The default is
            what the shipped models were trained on.
        pool: How window scores become one score per channel: `max` notices a short
            jingle in a long call, `mean` says how much of the call has it.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str
    name: str | None = None
    groups: dict[str, list[str]] = Field(default_factory=default_groups, min_length=1)
    window_s: float = Field(default=10.0, gt=0)
    pool: Literal["max", "mean"] = "max"

    @property
    def label(self) -> str:
        """Return the name shown in reports: `name` if set, else `type`."""
        return self.name or self.type


class AstConfig(TaggerConfig):
    """Settings of the AST tagger.

    Attributes:
        model: Hugging Face model id of the checkpoint.
        revision: Commit sha of the checkpoint; pin it so a rerun scores with the same
            weights. None takes the latest, which is fine only for trying things out.
        batch_size: Windows scored at once; more is faster and uses more memory.
        threads: CPU threads torch may use. One by default, so speeds compare fairly
            with the single-threaded VADs.
    """

    type: Literal["ast"] = "ast"
    model: str = "MIT/ast-finetuned-audioset-10-10-0.4593"
    revision: str | None = None
    batch_size: int = Field(default=8, ge=1)
    threads: int = Field(default=1, ge=1)


class EfficientAtConfig(TaggerConfig):
    """Settings of an EfficientAT MobileNetV3 tagger (`mn10_as` by default).

    Attributes:
        width: Width multiplier of the network; 1.0 is `mn10`, and must match the weights.
        weights_url: Where the trained weights are downloaded from: the author's GitHub
            release. Downloads are cached by torch.
        sha256: Checksum the downloaded weights must have, so a changed file fails
            instead of silently scoring with other weights.
        batch_size: Windows scored at once; more is faster and uses more memory.
        threads: CPU threads torch may use. One by default, so speeds compare fairly
            with the single-threaded VADs.
    """

    type: Literal["efficientat"] = "efficientat"
    width: float = Field(default=1.0, gt=0)
    weights_url: str = (
        "https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/mn10_as_mAP_471.pt"
    )
    sha256: str = Field(
        default="0bd7dc2443af498c289a2e739f02ebb515d6aa3fd3ab9db539c86123ae368a4e",
        pattern=r"^[0-9a-f]{64}$",
    )
    batch_size: int = Field(default=8, ge=1)
    threads: int = Field(default=1, ge=1)


def windows(samples: Samples, sample_rate: int, window_s: float) -> Samples:
    """Cut one channel into back-to-back windows of `window_s`, shaped (windows, frames).

    The last window is padded with zeros, so a clip shorter than one window still gives
    one window, and no audio at the end is dropped.
    """
    size = max(1, round(window_s * sample_rate))
    count = max(1, -(-samples.shape[0] // size))
    padded = np.zeros(count * size, dtype=np.float32)
    padded[: samples.shape[0]] = samples
    return padded.reshape(count, size)


def group_scores(
    probs: Probs, labels: Sequence[str], groups: Mapping[str, Sequence[str]]
) -> npt.NDArray[np.float32]:
    """Return each group's score per window, shaped (windows, groups), in `groups` order.

    A group's score in a window is the probability of its most likely class there: a
    window with a guitar is music, however unlikely "Pop music" is.

    Raises:
        ValueError: If a group names a class the model does not have, so a typo in the
            groups cannot pass for a score of zero.
    """
    index = {label: position for position, label in enumerate(labels)}
    columns = []
    for group, classes in groups.items():
        unknown = [name for name in classes if name not in index]
        if unknown:
            raise ValueError(f"group {group!r} names classes the model does not have: {unknown}")
        columns.append(probs[:, [index[name] for name in classes]].max(axis=1))
    return np.stack(columns, axis=1).astype(np.float32)


def pool(scores: WindowScores, how: str) -> Tags:
    """Turn one channel's per-window group scores into one score per group.

    `max` takes the highest window, `mean` the average over windows.
    """
    if how == "max":
        return {group: max(values) for group, values in scores.items()}
    return {group: sum(values) / len(values) for group, values in scores.items()}


def window_channels(
    audio: AudioData,
    sample_rate: int,
    classify: Callable[[Samples], Probs],
    labels: Sequence[str],
    config: TaggerConfig,
) -> list[WindowScores]:
    """Score every window of every channel: the usual body of `Tagger.window_scores`.

    Each channel of a copy at `sample_rate` is cut into windows, `classify` scores them
    all at once (windows, frames) -> (windows, classes), and the class probabilities are
    grouped. A model wrapper only has to supply `classify`.
    """

    def channel(samples: Samples) -> WindowScores:
        """Score the windows of one channel."""
        probs = classify(windows(samples, sample_rate, config.window_s))
        scores = group_scores(probs, labels, config.groups)
        return {group: scores[:, i].tolist() for i, group in enumerate(config.groups)}

    return per_channel(audio, sample_rate, channel)


def tag_channels(
    audio: AudioData,
    sample_rate: int,
    classify: Callable[[Samples], Probs],
    labels: Sequence[str],
    config: TaggerConfig,
) -> list[Tags]:
    """Score every channel of `audio`, pooled by `config.pool`: the body of `Tagger.tags`."""
    return [
        pool(scores, config.pool)
        for scores in window_channels(audio, sample_rate, classify, labels, config)
    ]


# Tagger types by the `type` key of their config: the config class that validates the
# settings, and the factory that builds the tagger from a validated config.
_TAGGER_TYPES: dict[str, tuple[type[TaggerConfig], Callable[[Any], Tagger]]] = {}


def register_tagger[C: TaggerConfig](
    tagger_type: str, config_cls: type[C], factory: Callable[[C], Tagger]
) -> None:
    """Make `tagger_type` buildable by `build_tagger`.

    A type can be registered only once, so a plugin cannot silently replace a built-in
    tagger.

    Raises:
        ValueError: If `tagger_type` is already registered.
    """
    if tagger_type in _TAGGER_TYPES:
        raise ValueError(f"tagger type {tagger_type!r} is already registered")
    _TAGGER_TYPES[tagger_type] = (config_cls, factory)


def build_tagger(raw: Mapping[str, Any]) -> Tagger:
    """Build a tagger from its settings as written in YAML, picking the class by `type`.

    The whole mapping is validated by the registered config class, so unknown keys and
    wrong values fail here, before any model is loaded.

    Raises:
        ValueError: If `type` is missing or not registered.
        ValidationError: If the settings do not match the type's config.
    """
    tagger_type = raw.get("type")
    known = ", ".join(sorted(_TAGGER_TYPES)) or "none registered"
    if tagger_type is None:
        raise ValueError(f"tagger config needs a 'type', one of: {known}")
    if tagger_type not in _TAGGER_TYPES:
        raise ValueError(f"unknown tagger type {tagger_type!r}, known: {known}")
    config_cls, factory = _TAGGER_TYPES[tagger_type]
    return factory(config_cls.model_validate(raw))


def _ast(config: AstConfig) -> Tagger:
    """Build an AST tagger, importing it only now, since it needs `paribus[tagger]`.

    Raises:
        ImportError: If `transformers` or `torch` is not installed.
    """
    try:
        from paribus.engine.features.ast_tagger import load_ast
    except ModuleNotFoundError as error:
        if error.name not in {"transformers", "torch"}:
            raise
        raise ImportError(
            "tagger type 'ast' needs the extra: pip install 'paribus[tagger]'"
        ) from None
    return load_ast(config)


register_tagger("ast", AstConfig, _ast)


def _efficientat(config: EfficientAtConfig) -> Tagger:
    """Build an EfficientAT tagger, importing it only now, since it needs torch.

    Raises:
        ImportError: If `torch` is not installed.
    """
    try:
        from paribus.engine.features.efficientat import load_efficientat
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        message = "tagger type 'efficientat' needs the extra: pip install 'paribus[tagger]'"
        raise ImportError(message) from None
    return load_efficientat(config)


register_tagger("efficientat", EfficientAtConfig, _efficientat)
