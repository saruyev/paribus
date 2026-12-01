"""Level statistics of one channel: peak, clipping and loudness, at the audio's own rate.

These are the signal facts a slice rule can use without any model: is the channel too
quiet to transcribe, is it clipped, how loud is it as a listener hears it. Each is
measured on one channel at its native rate (architecture section 5.1): channels are
never mixed, and nothing is resampled.

Loudness is integrated loudness in LUFS (ITU-R BS.1770-4: K-weighting, 400 ms blocks,
absolute and relative gating), computed by `pyloudnorm` (MIT license), which designs
its filters for any sample rate. It needs the `features` extra.

A value that cannot be measured is None, never a made-up number: the peak of digital
silence (minus infinity dBFS), and the loudness of a channel shorter than one 400 ms
block or with every block gated out as silence.
"""

import math

import numpy as np
from pydantic import BaseModel, ConfigDict

from paribus.engine.audio import AudioData, Samples

# A sample at or above this magnitude counts as clipped. Decoded integer audio tops out
# just below 1.0 (32767 / 32768 for 16-bit), so the level sits a little under full scale.
CLIP_LEVEL = 0.999

# Length of a BS.1770 gating block, in seconds; a shorter channel has no loudness.
_BLOCK_S = 0.4


class ChannelLevels(BaseModel):
    """Level statistics of one channel.

    Attributes:
        peak_dbfs: The largest absolute sample in dB relative to full scale (0 dBFS is
            1.0); None for digital silence.
        clipping_ratio: Share of samples at or above `CLIP_LEVEL` in magnitude.
        loudness_lufs: Integrated loudness (BS.1770-4) in LUFS; None when the channel is
            shorter than a 400 ms block or every block is gated out.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    peak_dbfs: float | None
    clipping_ratio: float
    loudness_lufs: float | None


def peak_dbfs(samples: Samples) -> float | None:
    """Return the channel's peak in dBFS, or None when every sample is zero."""
    if samples.size == 0:
        return None
    peak = float(np.max(np.abs(samples)))
    return None if peak == 0.0 else 20.0 * math.log10(peak)


def clipping_ratio(samples: Samples) -> float:
    """Return the share of samples at or above `CLIP_LEVEL` in magnitude; 0 for no samples."""
    if samples.size == 0:
        return 0.0
    return float(np.count_nonzero(np.abs(samples) >= CLIP_LEVEL) / samples.size)


def loudness_lufs(samples: Samples, sample_rate: int) -> float | None:
    """Return the channel's integrated loudness in LUFS, or None when it has none.

    Raises:
        ImportError: If `pyloudnorm` is not installed (the `features` extra).
    """
    try:
        import pyloudnorm
    except ModuleNotFoundError as error:
        if error.name != "pyloudnorm":
            raise
        raise ImportError("loudness needs the extra: pip install 'paribus[features]'") from None
    if samples.size < _BLOCK_S * sample_rate:
        return None
    meter = pyloudnorm.Meter(sample_rate, block_size=_BLOCK_S)
    # Gated-out silence is log10(0): -inf, which is "no loudness", not an error.
    with np.errstate(divide="ignore"):
        value = float(meter.integrated_loudness(samples.astype(np.float64)))
    return value if math.isfinite(value) else None


def channel_levels(samples: Samples, sample_rate: int) -> ChannelLevels:
    """Return all level statistics of one channel, shaped (frames,)."""
    return ChannelLevels(
        peak_dbfs=peak_dbfs(samples),
        clipping_ratio=clipping_ratio(samples),
        loudness_lufs=loudness_lufs(samples, sample_rate),
    )


class AudioLevels(BaseModel):
    """What the audio of one record is, before any model looks at it.

    Attributes:
        duration_s: Length of the decoded audio in seconds (a track's holes excluded:
            the samples are the frames back to back).
        sample_rate: The audio's own rate.
        codec: The track's codec, from the file's header (`opus`, `pcm_s16le`).
        channels: The level statistics of every channel, in channel order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    duration_s: float
    sample_rate: int
    codec: str
    channels: list[ChannelLevels]


def audio_levels(audio: AudioData, codec: str) -> AudioLevels:
    """Measure every channel of `audio` at its own rate; `codec` comes from the header."""
    return AudioLevels(
        duration_s=audio.duration,
        sample_rate=audio.sample_rate,
        codec=codec,
        channels=[channel_levels(samples, audio.sample_rate) for samples in audio.samples],
    )
