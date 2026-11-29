"""Tests for judging a language-ID model against a test set's languages."""

import pytest

from paribus.engine.features.lid import LangScores
from paribus.engine.features.lid_eval import (
    Judging,
    LidClip,
    Scoring,
    score_clip,
    summarize,
    window_seconds,
)

MEAN = Judging(pool="mean", allowed=None, scoring=Scoring(threshold=0.5))


def _scores(fr: float, en: float, gl: float = 0.0) -> LangScores:
    """One window's scores over three languages."""
    return {"fr": fr, "en": en, "gl": gl}


def _clip(
    windows: list[LangScores],
    spans: list[tuple[float, float, str]] | None = None,
    seconds: float | None = None,
) -> LidClip:
    """A French clip scored in 2-second windows."""
    return LidClip(
        condition="c",
        language="fr",
        language_spans=spans,
        seconds=seconds if seconds is not None else 2.0 * len(windows),
        window_s=2.0,
        windows=windows,
    )


def test_a_confident_right_answer_is_correct_and_answered() -> None:
    """The pooled top language is the clip's and clears the threshold."""
    result = score_clip(_clip([_scores(0.9, 0.1), _scores(0.7, 0.3)]), MEAN)
    assert (result.top, result.correct, result.answered) == ("fr", True, True)
    assert result.p_truth == pytest.approx(0.8)
    assert result.insert_found is None


def test_an_unsure_answer_abstains_even_when_right() -> None:
    """Below the threshold the model is taken to say it doesn't know."""
    result = score_clip(_clip([_scores(0.4, 0.3, 0.3)]), MEAN)
    assert (result.correct, result.answered) == (True, False)


def test_restricting_turns_a_neighbour_language_into_the_right_one() -> None:
    """Galician leads overall, but among French and English French does."""
    clip = _clip([_scores(0.3, 0.1, 0.6)])
    assert score_clip(clip, MEAN).top == "gl"
    closed = Judging(pool="mean", allowed=["fr", "en"], scoring=Scoring())
    result = score_clip(clip, closed)
    assert (result.top, result.answered) == ("fr", True)
    assert result.p_truth == pytest.approx(0.75)


def test_a_language_outside_the_allowed_ones_is_refused() -> None:
    """A clip that could never be right says nothing about the model."""
    closed = Judging(pool="mean", allowed=["en", "gl"], scoring=Scoring())
    with pytest.raises(ValueError, match="not among the allowed"):
        score_clip(_clip([_scores(0.5, 0.5)]), closed)


def test_a_short_last_window_weighs_less() -> None:
    """2 s of English then 0.5 s of French: the English window counts four times more."""
    result = score_clip(_clip([_scores(0.0, 1.0), _scores(1.0, 0.0)], seconds=2.5), MEAN)
    assert result.p_truth == pytest.approx(0.2)


def test_window_seconds_cuts_only_the_last_window() -> None:
    """Every window holds `window_s` of audio but the last."""
    assert window_seconds(5.0, 2.0, 3) == pytest.approx([2.0, 2.0, 1.0])


def test_an_insert_heard_in_its_own_window_is_found() -> None:
    """French, then English in the second window: that window says English."""
    spans = [(0.0, 2.0, "fr"), (2.2, 3.8, "en"), (4.0, 6.0, "fr")]
    windows = [_scores(0.9, 0.1), _scores(0.2, 0.8), _scores(0.9, 0.1)]
    result = score_clip(_clip(windows, spans), MEAN)
    assert result.correct
    assert result.insert_found is True
    assert (result.window_hits, result.window_count) == (3, 3)


def test_an_insert_drowned_in_a_long_window_is_missed() -> None:
    """A window that is mostly French cannot find the English in it, even if it says French."""
    spans = [(0.0, 1.5, "fr"), (1.5, 1.9, "en")]
    result = score_clip(_clip([_scores(0.9, 0.1)], spans), MEAN)
    assert result.insert_found is False
    assert (result.window_hits, result.window_count) == (1, 1)


def test_a_window_without_speech_is_not_judged() -> None:
    """Silence between phrases has no language to get right."""
    spans = [(0.0, 1.0, "fr"), (4.5, 5.5, "en")]
    windows = [_scores(0.9, 0.1), _scores(0.5, 0.5), _scores(0.1, 0.9)]
    result = score_clip(_clip(windows, spans), MEAN)
    assert (result.window_hits, result.window_count, result.insert_found) == (2, 2, True)


def test_summary_rates_and_the_most_frequent_wrong_answer() -> None:
    """Accuracy, abstains and the wrong answer most clips got."""
    results = [
        score_clip(_clip([_scores(0.9, 0.1)]), MEAN),
        score_clip(_clip([_scores(0.1, 0.9)]), MEAN),
        score_clip(_clip([_scores(0.2, 0.2, 0.6)]), MEAN),
        score_clip(_clip([_scores(0.1, 0.8, 0.1)]), MEAN),
    ]
    summary = summarize(results)
    assert summary.clips == 4
    assert summary.accuracy == pytest.approx(0.25)
    assert summary.top_wrong == "en"
    assert summary.top_wrong_rate == pytest.approx(0.5)
    assert summary.abstain_rate == 0.0
    assert summary.accuracy_answered == pytest.approx(0.25)
    assert summary.insert_found_rate is None
    assert summary.window_accuracy is None


def test_summary_pools_insert_windows_over_clips() -> None:
    """Window accuracy counts windows, not clips; clips without an insert are left out."""
    spans = [(0.0, 2.0, "fr"), (2.0, 4.0, "en")]
    results = [
        score_clip(_clip([_scores(0.9, 0.1), _scores(0.2, 0.8)], spans), MEAN),
        score_clip(_clip([_scores(0.9, 0.1), _scores(0.9, 0.1)], spans), MEAN),
        score_clip(_clip([_scores(0.9, 0.1)]), MEAN),
    ]
    summary = summarize(results)
    assert summary.insert_found_rate == pytest.approx(0.5)
    assert summary.window_accuracy == pytest.approx(3 / 4)


def test_nothing_to_summarize_is_an_error() -> None:
    """An empty group would otherwise divide by zero."""
    with pytest.raises(ValueError, match="nothing"):
        summarize([])
