"""Tests for paribus.engine.features.tagger_eval: only known corruption is judged."""

from dataclasses import dataclass

import pytest

from paribus.engine.features.tagger_eval import (
    Scoring,
    TaggedClip,
    added_tag,
    score_clips,
    summarize,
)

_TRUTH = {"music": ["musan_music"], "noise": ["musan_noise"]}
_GROUPS = ["music", "noise"]


@dataclass(frozen=True)
class _Phrase:
    """Which phrase and side a clip is of: what pairs it with its clean version."""

    source_id: str | None = "p1"
    channel: int | None = None


def _clip(
    condition: str, music: float, noise: float, added: str | None = None, of: _Phrase = _Phrase()
) -> TaggedClip:
    """A clip with the given music and noise scores, of phrase `p1` by default."""
    tags = {"music": music, "noise": noise, "speech": 0.9}
    return TaggedClip(condition, of.source_id, of.channel, added, tags)


def test_added_tag_comes_from_the_background_source() -> None:
    """`musan_music/track-03` was music; no background means nothing was added."""
    assert added_tag("musan_music/track-03", _TRUTH) == "music"
    assert added_tag(None, _TRUTH) is None


def test_an_unmapped_background_source_fails() -> None:
    """A source missing from the truth must not pass for "nothing added"."""
    with pytest.raises(ValueError, match="'rain_pool'"):
        added_tag("rain_pool/0001", _TRUTH)


def test_a_set_without_known_corruption_cannot_be_scored() -> None:
    """A clean-only run has nothing to measure; it says so instead of a number."""
    with pytest.raises(ValueError, match="cannot be measured"):
        score_clips([_clip("clean", 0.1, 0.2)], _GROUPS, Scoring())


def test_noise_already_in_the_source_cancels_out() -> None:
    """The baseline is already noisy (0.6); only the rise counts, not the level."""
    clips = [_clip("clean", 0.1, 0.6), _clip("noise_snr10", 0.12, 0.9, added="noise")]

    (result,), unpaired = score_clips(clips, _GROUPS, Scoring())

    assert unpaired == 0
    assert result.paired and result.target == "noise"
    assert result.rise == pytest.approx(0.3)
    assert result.found and not result.confused


def test_a_rise_of_the_other_group_is_confusion() -> None:
    """Noise was added and the music score jumped: taken for music."""
    clips = [_clip("clean", 0.1, 0.2), _clip("noise_snr0", 0.5, 0.25, added="noise")]

    (result,), _ = score_clips(clips, _GROUPS, Scoring())

    assert not result.found and result.confused


def test_pairs_are_the_same_phrase_and_channel() -> None:
    """Each side of a call is compared with that side, not with the other one."""
    clips = [
        _clip("clean", 0.1, 0.1, of=_Phrase(channel=0)),
        _clip("clean", 0.1, 0.5, of=_Phrase(channel=1)),
        _clip("noise_snr10", 0.1, 0.4, added="noise", of=_Phrase(channel=0)),
        _clip("noise_snr10", 0.1, 0.4, added="noise", of=_Phrase(channel=1)),
    ]

    results, _ = score_clips(clips, _GROUPS, Scoring())

    assert [r.rise for r in results] == [pytest.approx(0.3), pytest.approx(-0.1)]


def test_a_corrupted_clip_without_baseline_is_counted_not_guessed() -> None:
    """Its phrase has no clean version, so it is left out and reported."""
    clips = [
        _clip("clean", 0.1, 0.1),
        _clip("music_snr0", 0.9, 0.1, "music", of=_Phrase(source_id="p2")),
    ]

    results, unpaired = score_clips(clips, _GROUPS, Scoring())

    assert results == [] and unpaired == 1


def test_background_only_clips_are_judged_by_threshold() -> None:
    """Only music in the clip: its own score must reach the threshold."""
    clips = [
        _clip("only_music", 0.8, 0.6, added="music", of=_Phrase(source_id=None)),
        _clip("only_music", 0.3, 0.1, added="music", of=_Phrase(source_id=None)),
    ]

    results, _ = score_clips(clips, _GROUPS, Scoring())

    assert [(r.paired, r.found, r.confused) for r in results] == [
        (False, True, True),
        (False, False, False),
    ]


def test_summary_rates() -> None:
    """Win rate needs no margin; found and confused are shares of all judged clips."""
    clips = [
        _clip("clean", 0.1, 0.1),
        _clip("clean", 0.1, 0.1, of=_Phrase(source_id="p2")),
        _clip("music_snr20", 0.15, 0.1, added="music"),
        _clip("music_snr20", 0.6, 0.1, added="music", of=_Phrase(source_id="p2")),
    ]
    results, _ = score_clips(clips, _GROUPS, Scoring())

    summary = summarize(results)

    assert (summary.clips, summary.paired) == (2, 2)
    assert summary.win_rate == 1.0
    assert summary.mean_rise == pytest.approx(0.275)
    assert summary.found_rate == 0.5
    assert summary.confused_rate == 0.0
