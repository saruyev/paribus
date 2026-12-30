"""Tests for paribus.engine.features.signal: levels and SNR estimate of one channel."""

import math

import numpy as np
import pytest

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.signal import (
    MAX_SNR_DB,
    audio_levels,
    clipping_ratio,
    estimate_snr,
    loudness_lufs,
    peak_dbfs,
)


def _sine(amplitude: float, seconds: float, rate: int = 48000) -> Samples:
    """Return a 997 Hz sine, the BS.1770 calibration tone, of the given peak amplitude."""
    t = np.arange(int(seconds * rate)) / rate
    return (amplitude * np.sin(2 * np.pi * 997 * t)).astype(np.float32)


def test_peak_is_in_dbfs_and_silence_has_none() -> None:
    """Half scale is about -6 dBFS; digital silence and no samples have no peak."""
    peak = peak_dbfs(np.array([0.0, -0.5, 0.25], dtype=np.float32))
    assert peak == pytest.approx(-6.0206, abs=1e-3)
    assert peak_dbfs(np.zeros(100, dtype=np.float32)) is None
    assert peak_dbfs(np.zeros(0, dtype=np.float32)) is None


def test_clipping_counts_samples_at_full_scale() -> None:
    """Samples at or above the clip level in magnitude count, either sign."""
    samples = np.array([1.0, -1.0, 0.9995, 0.5], dtype=np.float32)
    assert clipping_ratio(samples) == 0.75
    assert clipping_ratio(np.zeros(0, dtype=np.float32)) == 0.0


@pytest.mark.parametrize("rate", [8000, 16000, 48000])
def test_loudness_matches_the_calibration_tone_at_any_rate(rate: int) -> None:
    """A full-scale 997 Hz sine reads -3.01 LUFS (BS.1770), so amplitude 0.1 reads -23.01.

    The K-weighting filters are designed per rate; at 8 kHz the high shelf sits close to
    Nyquist and the reading drifts by about 0.2 dB, hence the tolerance.
    """
    value = loudness_lufs(_sine(0.1, 3.0, rate), rate)
    assert value == pytest.approx(-23.01, abs=0.25)


def test_loudness_is_none_when_it_cannot_be_measured() -> None:
    """Under one 400 ms block, or silence that every block is gated out of: no loudness."""
    assert loudness_lufs(_sine(0.1, 0.3), 48000) is None
    assert loudness_lufs(np.zeros(48000, dtype=np.float32), 48000) is None


def test_audio_levels_measure_every_channel_apart() -> None:
    """A loud and a silent channel keep their own levels; nothing is mixed."""
    loud = _sine(0.1, 1.0, 16000)
    audio = AudioData(np.stack([loud, np.zeros_like(loud)]), 16000)

    levels = audio_levels(audio, "pcm_s16le")

    assert (levels.duration_s, levels.sample_rate, levels.codec) == (1.0, 16000, "pcm_s16le")
    first, second = levels.channels
    assert first.peak_dbfs == pytest.approx(-20.0, abs=0.01)
    assert first.loudness_lufs is not None
    assert math.isfinite(first.loudness_lufs)
    assert (second.peak_dbfs, second.loudness_lufs, second.clipping_ratio) == (None, None, 0.0)


def _noise_then_tone(speech_amplitude: float, noise_amplitude: float) -> Samples:
    """Return 2 s of 8 kHz audio: 1 s of noise (0-1 s), then 1 s of a tone (1-2 s)."""
    rate = 8000
    rng = np.random.default_rng(0)
    noise = noise_amplitude * rng.standard_normal(rate)
    tone = speech_amplitude * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
    return np.concatenate([noise, tone]).astype(np.float32)


def test_snr_is_speech_power_over_pause_power_in_db() -> None:
    """A tone ten times the noise's amplitude (about) is about 17 dB above it."""
    samples = _noise_then_tone(speech_amplitude=1.0, noise_amplitude=0.1)

    snr = estimate_snr(samples, 8000, [(1.0, 2.0)])

    # Tone power 0.5, noise power 0.01: 10 * log10(50) = 17.0 dB.
    assert snr == pytest.approx(17.0, abs=0.3)


def test_snr_is_capped_when_the_pauses_are_digital_silence() -> None:
    """No noise at all is not an infinite SNR."""
    samples = _noise_then_tone(speech_amplitude=1.0, noise_amplitude=0.0)

    assert estimate_snr(samples, 8000, [(1.0, 2.0)]) == MAX_SNR_DB


@pytest.mark.parametrize(
    "spans",
    [[], [(0.0, 2.0)], [(0.0, 1.8)]],
    ids=["no speech", "all speech", "under half a second of pause"],
)
def test_snr_is_none_without_speech_or_enough_pause(spans: list[tuple[float, float]]) -> None:
    """The estimate needs both speech and at least `MIN_NOISE_S` of non-speech."""
    samples = _noise_then_tone(speech_amplitude=1.0, noise_amplitude=0.1)

    assert estimate_snr(samples, 8000, spans) is None


def test_snr_ignores_spans_outside_the_audio() -> None:
    """A VAD may pad a span past either end; that changes nothing."""
    samples = _noise_then_tone(speech_amplitude=1.0, noise_amplitude=0.1)

    assert estimate_snr(samples, 8000, [(1.0, 2.0)]) == estimate_snr(samples, 8000, [(1.0, 2.05)])
    assert estimate_snr(samples, 8000, [(-0.1, 0.0), (1.0, 2.0)]) is not None
