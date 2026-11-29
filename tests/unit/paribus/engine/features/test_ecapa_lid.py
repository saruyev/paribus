"""Tests for paribus.engine.features.ecapa_lid, on a fake model: no speechbrain, no download."""

from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from paribus.engine.audio import AudioData
from paribus.engine.features.ecapa_lid import EcapaLid
from paribus.engine.features.lid import EcapaConfig

_LABELS = ["en: English", "fr: French", "iw: Hebrew"]


class _LoudIsFrench:
    """Stands in for `EncoderClassifier`: log posteriors, French when a window is loud."""

    def __init__(self) -> None:
        """Keep every `wav_lens` it is given, to check what reaches the model."""
        self.lengths: list[list[float]] = []

    def classify_batch(self, wavs: Any, wav_lens: Any) -> tuple[Any, ...]:
        """Return log-softmax rows, as the real model does, plus unused best guesses."""
        self.lengths.append(wav_lens.tolist())
        loud = wavs.abs().amax(dim=1) > 0.5
        logits = torch.stack([~loud, loud, torch.zeros_like(loud)], dim=1).float() * 4
        return torch.log_softmax(logits, dim=1), None, None, None


def test_scores_are_probabilities_per_window_and_language_codes() -> None:
    """Rows sum to 1, labels become codes, and a loud second window is French."""
    model = _LoudIsFrench()
    lid = EcapaLid(EcapaConfig(window_s=1.0, batch_size=1), model, _LABELS)
    samples = np.zeros((1, 24000), dtype=np.float32)
    samples[0, 20000] = 0.9

    (windows,) = lid.window_scores(AudioData(samples, 16000))

    assert list(lid.languages) == ["en", "fr", "he"]
    assert [max(window, key=window.__getitem__) for window in windows] == ["en", "fr"]
    assert all(sum(window.values()) == pytest.approx(1.0) for window in windows)
    assert model.lengths == [[1.0], [0.5]]  # batches of one; the last window is half audio


def test_audio_at_another_rate_is_resampled_for_the_model() -> None:
    """8 kHz audio of 1 s still gives one full 1 s window at 16 kHz."""
    model = _LoudIsFrench()
    lid = EcapaLid(EcapaConfig(window_s=1.0), model, _LABELS)

    (scores,) = lid.scores(AudioData(np.zeros((1, 8000), dtype=np.float32), 8000))

    assert model.lengths == [[1.0]]
    assert max(scores, key=scores.__getitem__) == "en"
