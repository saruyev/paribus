"""Tests for the WebRTC VAD wrapper, run where the `paribus[vad]` extra is installed."""

import numpy as np
import pytest

pytest.importorskip("webrtcvad")

from paribus.engine.audio import AudioData
from paribus.engine.features.vad import build_vad
from paribus.engine.features.webrtc import _runs


def test_runs_joins_adjacent_speech_frames() -> None:
    """Runs of True become half-open index ranges, including one at the end."""
    assert _runs([]) == []
    assert _runs([False, True, True, False, True]) == [(1, 3), (4, 5)]
    assert _runs([True, True]) == [(0, 2)]


def test_silence_has_no_speech() -> None:
    """Digital silence gives no spans."""
    vad = build_vad({"type": "webrtc"})
    assert vad.speech(AudioData(np.zeros((1, 3 * 16000), dtype=np.float32), 16000)) == [[]]


def test_spans_are_sorted_and_inside_the_audio() -> None:
    """Whatever the detector hears in noise, its spans are ordered and within the clip."""
    vad = build_vad({"type": "webrtc", "aggressiveness": 0, "frame_ms": 10})
    rng = np.random.default_rng(0)
    noise = (0.3 * rng.standard_normal(3 * 16000 + 77)).astype(np.float32)
    (spans,) = vad.speech(AudioData(noise[None, :], 16000))
    assert all(0 <= start < end <= 3.0 for start, end in spans)
    assert spans == sorted(spans)
