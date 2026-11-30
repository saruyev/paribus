"""Tests for paribus.components.tagger.efficientat and its vendored network: no download."""

from pathlib import Path

import numpy as np
import pytest
import torch

from paribus.components.tagger import EfficientAtConfig
from paribus.components.tagger.efficientat import EfficientAtTagger, _weights
from paribus.components.tagger.vendor.efficientat import MelSpectrogram, mobilenet
from paribus.components.tagger.vendor.efficientat.mel import _kaldi_mel_banks
from paribus.engine.audio import AudioData

_GROUPS = {"speech": ["Speech"], "music": ["Music"], "noise": ["Static"]}


def _tagger(batch_size: int = 8) -> EfficientAtTagger:
    """The narrowest network (mn01 width), random weights, seeded."""
    torch.manual_seed(0)
    config = EfficientAtConfig(groups=_GROUPS, window_s=1.0, batch_size=batch_size)
    return EfficientAtTagger(config, mobilenet(width_mult=0.1))


def test_mel_banks_match_kaldi() -> None:
    """Reference values from torchaudio's `get_mel_banks` with the models' settings."""
    banks = _kaldi_mel_banks(128, 1024, 32000, 0.0, 15000.0)

    assert banks.shape == (128, 512)
    for row, first, last, peak in [
        (0, 1, 1, 0.188595),
        (64, 83, 87, 0.988558),
        (127, 457, 480, 0.997341),
    ]:
        nonzero = banks[row].nonzero()
        assert (int(nonzero.min()), int(nonzero.max())) == (first, last)
        assert float(banks[row].max()) == pytest.approx(peak, abs=1e-6)


def test_ten_seconds_become_a_thousand_mel_frames() -> None:
    """10 ms hops: the models were trained on (128 mels, 1000 frames) per 10 s."""
    spec = MelSpectrogram().eval()(torch.zeros(2, 320000))

    assert spec.shape == (2, 128, 1000)


def test_scores_are_independent_probabilities_over_audioset() -> None:
    """One sigmoid per AudioSet class, for every window."""
    windows = np.random.default_rng(0).uniform(-0.5, 0.5, (3, 32000)).astype(np.float32)

    probs = _tagger()._classify(windows)

    assert probs.shape == (3, 527)
    assert ((probs > 0) & (probs < 1)).all()


def test_batches_give_the_same_scores_as_one_pass() -> None:
    """Splitting windows into batches must not change any window's score."""
    windows = np.random.default_rng(1).uniform(-0.5, 0.5, (5, 32000)).astype(np.float32)

    np.testing.assert_allclose(
        _tagger(batch_size=2)._classify(windows),
        _tagger(batch_size=8)._classify(windows),
        atol=1e-5,
    )


def test_tags_resample_a_copy_and_keep_channels() -> None:
    """16 kHz stereo in, one dict per channel out, the input left as it was."""
    samples = np.random.default_rng(2).uniform(-0.5, 0.5, (2, 24000)).astype(np.float32)
    audio = AudioData(samples.copy(), 16000)

    tags = _tagger().tags(audio)

    assert [set(channel) for channel in tags] == [set(_GROUPS)] * 2
    np.testing.assert_array_equal(audio.samples, samples)


def test_a_network_without_527_outputs_is_refused() -> None:
    """Names come from AudioSet's list, so the output count must match it."""
    with pytest.raises(ValueError, match="10 outputs"):
        EfficientAtTagger(EfficientAtConfig(), mobilenet(width_mult=0.1, num_classes=10))


def test_weights_with_another_checksum_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cached file that is not the expected one fails instead of loading."""
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "mn10_as_mAP_471.pt").write_bytes(b"not the weights")

    with pytest.raises(ValueError, match="expected 0bd7dc24"):
        _weights(EfficientAtConfig())
