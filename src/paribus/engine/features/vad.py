"""Voice activity detection: find where speech is in a record's audio.

paribus ships no VAD of its own. A `Vad` wraps a public model (Silero, WebRTC) or the
user's own one behind one small protocol, and the VAD benchmark and audio features only
ever talk to that protocol. VADs are built from YAML settings by `build_vad`, the same
way sources are built by `build_source`: the `type` key picks a registered config class,
which validates the rest, so a new VAD is added with `register_vad`, never by editing
this module.
"""

from collections.abc import Callable, Mapping
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from paribus.engine.audio import Samples

# A speech span in seconds from the start of the audio: (start, end), start <= end.
type Span = tuple[float, float]


class Vad(Protocol):
    """A voice activity detector, as the rest of paribus sees it.

    Attributes:
        sample_rate: The rate `speech` expects. The caller resamples, so a model that
            needs 16 kHz never receives 44.1 kHz audio by mistake.
    """

    sample_rate: int

    def speech(self, samples: Samples) -> list[Span]:
        """Return the speech spans of mono audio at `sample_rate`, sorted, not overlapping.

        Args:
            samples: float32 in [-1, 1], shaped (frames,). Mono is the caller's choice
                (see `AudioData.mono`), since mixing two channels can mix two speakers.
        """
        ...


class VadConfig(BaseModel):
    """Settings every VAD has: its type and an optional name for reports.

    `name` tells two configs of one type apart in results (`silero-t0.3` and
    `silero-t0.7`); without it, reports fall back to the type.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: str
    name: str | None = None

    @property
    def label(self) -> str:
        """Return the name shown in reports: `name` if set, else `type`."""
        return self.name or self.type


# VAD types by the `type` key of their config: the config class that validates the
# settings, and the factory that builds the VAD from a validated config.
_VAD_TYPES: dict[str, tuple[type[VadConfig], Callable[[Any], Vad]]] = {}


def register_vad[C: VadConfig](
    vad_type: str, config_cls: type[C], factory: Callable[[C], Vad]
) -> None:
    """Make `vad_type` buildable by `build_vad`.

    A type can be registered only once, so a plugin cannot silently replace a built-in VAD.

    Raises:
        ValueError: If `vad_type` is already registered.
    """
    if vad_type in _VAD_TYPES:
        raise ValueError(f"VAD type {vad_type!r} is already registered")
    _VAD_TYPES[vad_type] = (config_cls, factory)


def build_vad(raw: Mapping[str, Any]) -> Vad:
    """Build a VAD from its settings as written in YAML, picking the class by `type`.

    The whole mapping is validated by the registered config class, so unknown keys and
    wrong values fail here, before any model is loaded.

    Raises:
        ValueError: If `type` is missing or not registered.
        ValidationError: If the settings do not match the type's config.
    """
    vad_type = raw.get("type")
    known = ", ".join(sorted(_VAD_TYPES)) or "none registered"
    if vad_type is None:
        raise ValueError(f"VAD config needs a 'type', one of: {known}")
    if vad_type not in _VAD_TYPES:
        raise ValueError(f"unknown VAD type {vad_type!r}, known: {known}")
    config_cls, factory = _VAD_TYPES[vad_type]
    return factory(config_cls.model_validate(raw))
