"""Tests for paribus.engine.features.ast_tagger, on a tiny random AST: no download."""

import numpy as np
import pytest

pytest.importorskip("transformers")

from transformers import ASTConfig, ASTFeatureExtractor, ASTForAudioClassification

from paribus.engine.audio import AudioData
from paribus.engine.features.ast_tagger import AstTagger
from paribus.engine.features.tagger import AstConfig

_LABELS = ["Speech", "Music", "Static"]
_GROUPS = {"speech": ["Speech"], "music": ["Music"], "noise": ["Static"]}


def _tagger(batch_size: int = 8) -> AstTagger:
    """An AST with two tiny layers and three classes, random weights, seeded."""
    import torch

    torch.manual_seed(0)
    model_config = ASTConfig(
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_length=128,
        num_mel_bins=32,
        id2label=dict(enumerate(_LABELS)),
        label2id={label: index for index, label in enumerate(_LABELS)},
    )
    extractor = ASTFeatureExtractor(num_mel_bins=32, max_length=128)
    config = AstConfig(groups=_GROUPS, window_s=1.0, batch_size=batch_size)
    return AstTagger(config, extractor, ASTForAudioClassification(model_config))


def test_labels_follow_the_model_outputs() -> None:
    """Group scores are looked up by these names, so their order must be the logits'."""
    assert list(_tagger().labels) == _LABELS


def test_scores_are_independent_probabilities() -> None:
    """Multi-label: a sigmoid per class, so scores need not add up to one."""
    rng = np.random.default_rng(0)
    windows = rng.uniform(-0.5, 0.5, (3, 16000)).astype(np.float32)

    probs = _tagger()._classify(windows)

    assert probs.shape == (3, 3)
    assert ((probs > 0) & (probs < 1)).all()
    assert not np.allclose(probs.sum(axis=1), 1.0)


def test_batches_give_the_same_scores_as_one_pass() -> None:
    """Splitting windows into batches must not change any window's score."""
    rng = np.random.default_rng(1)
    windows = rng.uniform(-0.5, 0.5, (5, 16000)).astype(np.float32)

    np.testing.assert_allclose(
        _tagger(batch_size=2)._classify(windows),
        _tagger(batch_size=8)._classify(windows),
        atol=1e-5,
    )


def test_tags_resample_a_copy_and_keep_channels() -> None:
    """8 kHz stereo in, one dict per channel out, the input left as it was."""
    samples = np.random.default_rng(2).uniform(-0.5, 0.5, (2, 12000)).astype(np.float32)
    audio = AudioData(samples.copy(), 8000)

    tags = _tagger().tags(audio)

    assert [set(channel) for channel in tags] == [set(_GROUPS)] * 2
    assert audio.sample_rate == 8000
    np.testing.assert_array_equal(audio.samples, samples)
