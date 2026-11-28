"""Tests for the Silero VAD wrapper, run where the `paribus[vad]` extra is installed."""

import numpy as np
import pytest

pytest.importorskip("silero_vad")

from paribus.engine.audio import AudioData
from paribus.engine.features.vad import build_vad


def test_silence_has_no_speech() -> None:
    """Digital silence gives no spans."""
    vad = build_vad({"type": "silero"})
    assert vad.speech(AudioData(np.zeros((1, 3 * 16000), dtype=np.float32), 16000)) == [[]]


def test_spans_are_sorted_and_inside_the_audio() -> None:
    """Whatever the model hears in noise, its spans are ordered and within the clip."""
    vad = build_vad({"type": "silero", "threshold": 0.3})
    rng = np.random.default_rng(0)
    noise = (0.1 * rng.standard_normal(3 * 16000)).astype(np.float32)
    (spans,) = vad.speech(AudioData(noise[None, :], 16000))
    assert all(0 <= start <= end <= 3.0 for start, end in spans)
    assert spans == sorted(spans)
