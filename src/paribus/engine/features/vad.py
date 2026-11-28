"""Voice activity detection: find where speech is in a record's audio.

paribus ships no VAD of its own. A `Vad` wraps a public model (Silero, WebRTC) or the
user's own one behind one small protocol, and the VAD benchmark and audio features only
ever talk to that protocol. VADs are built from YAML settings by `build_vad`, the same
way sources are built by `build_source`: the `type` key picks a registered config class,
which validates the rest, so a new VAD is added with `register_vad`, never by editing
this module.
"""

from collections.abc import Callable, Iterable, Mapping
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from paribus.engine.audio import AudioData, Samples

# A speech span in seconds from the start of the audio: (start, end), start <= end.
type Span = tuple[float, float]


class Vad(Protocol):
    """A voice activity detector, as the rest of paribus sees it.

    A VAD takes audio exactly as the pipeline has it, at its own rate and with all its
    channels, and gives it back untouched. If its model needs another rate, it resamples
    its own copy (see `per_channel`); the cost of that is part of the VAD's cost.
    Channels are never mixed: averaging the two sides of a call mixes two speakers, and
    can cancel signals out.
    """

    def speech(self, audio: AudioData) -> list[list[Span]]:
        """Return the speech spans of every channel, in channel order.

        Each channel's spans are in seconds from the start of the audio, sorted and not
        overlapping. Mono audio gives a list with one entry.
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


class SileroConfig(VadConfig):
    """Settings of Silero VAD, passed to its `get_speech_timestamps` as they are.

    Attributes:
        threshold: Speech probability above which a 32 ms window counts as speech.
            Lower finds more quiet speech and more false speech in noise.
        min_speech_ms: Speech shorter than this is dropped.
        min_silence_ms: Pauses shorter than this do not end a speech span.
        speech_pad_ms: Each span is widened by this on both sides.
    """

    type: Literal["silero"] = "silero"
    threshold: float = Field(default=0.5, gt=0, lt=1)
    min_speech_ms: int = Field(default=250, ge=0)
    min_silence_ms: int = Field(default=100, ge=0)
    speech_pad_ms: int = Field(default=30, ge=0)


class WebRtcConfig(VadConfig):
    """Settings of the WebRTC VAD, the classic energy-and-GMM baseline.

    Attributes:
        aggressiveness: 0 (least) to 3 (most) eager to call a frame non-speech.
        frame_ms: Length of the frames it judges one by one: 10, 20 or 30 ms.
    """

    type: Literal["webrtc"] = "webrtc"
    aggressiveness: int = Field(default=2, ge=0, le=3)
    frame_ms: Literal[10, 20, 30] = 30


def frames_to_spans(pairs: Iterable[tuple[int, int]], sample_rate: int) -> list[Span]:
    """Turn (start, end) positions in frames into spans in seconds.

    Models report speech in frames; converting here, at full precision, keeps every
    wrapper from rounding on its own (Silero's `return_seconds` rounds to 0.1 s, which
    would cost a 10 ms metric up to 50 ms on each edge).
    """
    return [(start / sample_rate, end / sample_rate) for start, end in pairs]


def per_channel(
    audio: AudioData, sample_rate: int, detect: Callable[[Samples], list[Span]]
) -> list[list[Span]]:
    """Run a one-channel detector on every channel of a copy of `audio` at `sample_rate`.

    This is the usual body of `Vad.speech`: `detect` gets one channel, shaped (frames,),
    at the rate its model needs, and returns spans in seconds. `audio` itself is not
    changed.
    """
    copy = audio.resampled(sample_rate)
    return [detect(channel) for channel in copy.samples]


def union(channels: Iterable[Iterable[Span]]) -> list[Span]:
    """Return where any channel has speech, as sorted spans that do not overlap."""
    merged: list[Span] = []
    for start, end in sorted(span for spans in channels for span in spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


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


def _silero(config: SileroConfig) -> Vad:
    """Build a `SileroVad`, importing it only now, since it needs `paribus[vad]`.

    Raises:
        ImportError: If the `silero_vad` package is not installed.
    """
    try:
        from paribus.engine.features.silero import SileroVad
    except ModuleNotFoundError as error:
        if error.name not in {"silero_vad", "torch"}:
            raise
        raise ImportError("VAD type 'silero' needs the extra: pip install 'paribus[vad]'") from None
    return SileroVad(config)


register_vad("silero", SileroConfig, _silero)


def _webrtc(config: WebRtcConfig) -> Vad:
    """Build a `WebRtcVad`, importing it only now, since it needs `paribus[vad]`.

    Raises:
        ImportError: If the `webrtcvad` package is not installed.
    """
    try:
        from paribus.engine.features.webrtc import WebRtcVad
    except ModuleNotFoundError as error:
        if error.name != "webrtcvad":
            raise
        raise ImportError("VAD type 'webrtc' needs the extra: pip install 'paribus[vad]'") from None
    return WebRtcVad(config)


register_vad("webrtc", WebRtcConfig, _webrtc)
