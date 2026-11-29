"""Tests for paribus.engine.features.tagger: windows, groups, pooling and the registry."""

import numpy as np
import pytest

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.tagger import (
    Probs,
    TaggerConfig,
    audioset_labels,
    build_tagger,
    default_groups,
    group_scores,
    pool,
    register_tagger,
    tag_channels,
    window_channels,
    windows,
)

_LABELS = ["Speech", "Music", "Guitar", "Static"]
_GROUPS = {"speech": ["Speech"], "music": ["Music", "Guitar"], "noise": ["Static"]}


def test_windows_pad_the_last_one_with_zeros() -> None:
    """2.5 s at 2 Hz in 1 s windows is three windows, the last half silence."""
    samples = np.arange(1, 6, dtype=np.float32)

    cut = windows(samples, sample_rate=2, window_s=1.0)

    assert cut.tolist() == [[1, 2], [3, 4], [5, 0]]


def test_a_clip_shorter_than_a_window_is_one_window() -> None:
    """A short clip is still scored, padded to the model's window."""
    assert windows(np.ones(3, dtype=np.float32), sample_rate=10, window_s=1.0).shape == (1, 10)


def test_a_group_scores_its_most_likely_class() -> None:
    """A window with a guitar is music, however unlikely "Music" itself is."""
    probs = np.array([[0.9, 0.1, 0.8, 0.0], [0.2, 0.3, 0.1, 0.6]], dtype=np.float32)

    scores = group_scores(probs, _LABELS, _GROUPS)

    np.testing.assert_allclose(scores, [[0.9, 0.8, 0.0], [0.2, 0.3, 0.6]])


def test_a_class_the_model_does_not_have_fails() -> None:
    """A typo in the groups is an error, not a score of zero."""
    probs = np.zeros((1, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="Gitar"):
        group_scores(probs, _LABELS, {"music": ["Music", "Gitar"]})


def test_pool_by_max_or_mean() -> None:
    """`max` keeps a short jingle, `mean` says how much of the clip has it."""
    scores = {"music": [0.9, 0.1], "noise": [0.0, 0.4]}

    assert pool(scores, "max") == pytest.approx({"music": 0.9, "noise": 0.4})
    assert pool(scores, "mean") == pytest.approx({"music": 0.5, "noise": 0.2})


def test_tag_channels_scores_every_channel_apart() -> None:
    """Stereo gives one result per channel, each from that channel's own windows."""

    def classify(batch: Samples) -> Probs:
        """Call a window music when it is loud, speech otherwise."""
        loud = np.abs(batch).max(axis=1) > 0.5
        return np.stack([~loud, loud, loud * 0, loud * 0], axis=1).astype(np.float32)

    samples = np.zeros((2, 20), dtype=np.float32)
    samples[1, 15] = 0.9  # a short loud burst in the second window of channel 1
    config = TaggerConfig(type="fake", groups=_GROUPS, window_s=1.0)

    tags = tag_channels(AudioData(samples, 10), 10, classify, _LABELS, config)

    assert tags == [
        {"speech": 1.0, "music": 0.0, "noise": 0.0},
        {"speech": 1.0, "music": 1.0, "noise": 0.0},
    ]


def test_window_channels_keep_every_window_for_later_pooling() -> None:
    """The window scores `tags` pools are available as they are, per channel."""

    def classify(batch: Samples) -> Probs:
        """Music in loud windows."""
        loud = np.abs(batch).max(axis=1) > 0.5
        return np.stack([~loud, loud, loud * 0, loud * 0], axis=1).astype(np.float32)

    samples = np.zeros((1, 20), dtype=np.float32)
    samples[0, 15] = 0.9
    config = TaggerConfig(type="fake", groups=_GROUPS, window_s=1.0)

    (scores,) = window_channels(AudioData(samples, 10), 10, classify, _LABELS, config)

    assert scores == {"speech": [1.0, 0.0], "music": [0.0, 1.0], "noise": [0.0, 0.0]}


def test_the_shipped_groups_are_music_noise_and_speech() -> None:
    """The default groups load from the packaged file and do not overlap."""
    groups = default_groups()

    assert set(groups) == {"music", "noise", "speech"}
    assert "Music" in groups["music"] and "Speech" in groups["speech"]
    assert not set(groups["music"]) & set(groups["noise"])
    assert TaggerConfig(type="x").groups == groups


def test_every_shipped_group_class_is_an_audioset_class() -> None:
    """A misspelled class in the shipped groups would fail every real run."""
    labels = audioset_labels()

    assert len(labels) == 527 and labels[0] == "Speech"
    for group, classes in default_groups().items():
        assert set(classes) <= set(labels), group


def test_a_tagger_type_cannot_be_registered_twice() -> None:
    """A plugin cannot silently replace another tagger."""
    register_tagger("test_twice", TaggerConfig, lambda config: None)  # type: ignore[arg-type,return-value]

    with pytest.raises(ValueError, match="already registered"):
        register_tagger("test_twice", TaggerConfig, lambda config: None)  # type: ignore[arg-type,return-value]


def test_build_tagger_names_the_known_types() -> None:
    """An unknown type says which ones exist."""
    with pytest.raises(ValueError, match="unknown tagger type 'nope'"):
        build_tagger({"type": "nope"})
