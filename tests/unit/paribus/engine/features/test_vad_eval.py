"""Tests for frame-level VAD scoring on hand-made spans."""

import pytest

from paribus.engine.features.vad_eval import (
    ClipScore,
    Scoring,
    Truth,
    frame_mask,
    merge_gaps,
    score_clip,
    summarize,
)

# No collar and no gap merging, so counts can be checked by hand.
_BARE = Scoring(frame_ms=10, collar_ms=0, min_gap_ms=0)


def test_merge_gaps_joins_short_pauses_only() -> None:
    """A 0.1 s pause is merged at 0.25 s, a 0.5 s pause is kept; input order does not matter."""
    spans = [(2.0, 3.0), (0.0, 1.0), (1.1, 1.5)]
    assert merge_gaps(spans, 0.25) == [(0.0, 1.5), (2.0, 3.0)]


def test_frame_mask_uses_frame_centres() -> None:
    """A frame is speech when its centre is inside a span; a partial last frame counts."""
    mask = frame_mask([(0.01, 0.03)], 0.045, 10)
    assert mask.tolist() == [False, True, True, False, False]


def test_score_clip_counts_frames() -> None:
    """Truth 0-1 s, prediction 0.5-1.5 s, in a 2 s clip: 50 frames of each outcome."""
    truth = Truth(spans=[(0.0, 1.0)], kind="alignment", duration=2.0)
    score = score_clip(truth, [(0.5, 1.5)], elapsed=0.2, scoring=_BARE)
    assert (score.tp, score.fp, score.fn, score.tn) == (50, 50, 50, 50)
    assert score.truth_ratio == pytest.approx(0.5)
    assert score.predicted_ratio == pytest.approx(0.5)


def test_collar_skips_frames_near_truth_edges() -> None:
    """With a 50 ms collar, a prediction 40 ms late costs nothing."""
    truth = Truth(spans=[(0.5, 1.0)], kind="alignment", duration=2.0)
    score = score_clip(truth, [(0.54, 1.0)], elapsed=0.0, scoring=Scoring(collar_ms=50))
    assert score.fn == 0
    assert score.fp == 0


def test_summary_of_alignment_clips() -> None:
    """Precision, recall and F1 come from pooled frame counts."""
    truth = Truth(spans=[(0.0, 1.0)], kind="alignment", duration=2.0)
    summary = summarize([score_clip(truth, [(0.5, 1.5)], elapsed=0.2, scoring=_BARE)])
    assert summary.precision == pytest.approx(0.5)
    assert summary.recall == pytest.approx(0.5)
    assert summary.f1 == pytest.approx(0.5)
    assert summary.false_alarm_rate == pytest.approx(0.5)
    assert summary.rtf == pytest.approx(0.1)
    assert summary.recall_bounds is None
    assert summary.false_trigger_rate is None


def test_utterance_bounds_give_no_precision() -> None:
    """Bounds-only truth feeds recall_bounds and false alarms, never precision."""
    truth = Truth(spans=[(0.0, 1.0)], kind="utterance_bounds", duration=2.0)
    summary = summarize([score_clip(truth, [(0.0, 0.5), (1.5, 2.0)], elapsed=0.0, scoring=_BARE)])
    assert summary.precision is None
    assert summary.f1 is None
    assert summary.recall_bounds == pytest.approx(0.5)
    assert summary.false_alarm_rate == pytest.approx(0.5)


def test_clips_without_speech_measure_false_triggers() -> None:
    """One silent clip with 0.3 s of found speech and one clean: rate 0.5, 0.15 s on average."""
    empty = Truth(spans=[], kind="alignment", duration=1.0)
    scores = [
        score_clip(empty, [(0.2, 0.5)], elapsed=0.0, scoring=_BARE),
        score_clip(empty, [], elapsed=0.0, scoring=_BARE),
    ]
    summary = summarize(scores)
    assert summary.false_trigger_rate == pytest.approx(0.5)
    assert summary.false_trigger_seconds == pytest.approx(0.15)
    assert summary.recall is None  # no truth speech to recall
    assert summary.precision == 0.0  # everything it called speech was wrong


def test_summary_of_nothing() -> None:
    """An empty group gives Nones, not division errors."""
    summary = summarize([])
    assert summary.clips == 0
    assert summary.rtf is None
    assert summary.ratio_error is None


def test_f1_is_zero_when_nothing_is_right() -> None:
    """No true positives gives F1 0, not a division error."""
    score = ClipScore(
        "alignment",
        tp=0,
        fp=5,
        fn=5,
        tn=0,
        truth_ratio=0.5,
        predicted_ratio=0.5,
        duration=1.0,
        elapsed=0.0,
    )
    assert summarize([score]).f1 == 0.0


def test_f1_is_zero_when_the_vad_finds_nothing() -> None:
    """Nothing called speech on a clip with speech: precision is undefined, F1 is 0."""
    truth = Truth(spans=[(0.0, 1.0)], kind="alignment", duration=2.0)
    summary = summarize([score_clip(truth, [], elapsed=0.0, scoring=_BARE)])
    assert summary.precision is None
    assert summary.recall == 0.0
    assert summary.f1 == 0.0
