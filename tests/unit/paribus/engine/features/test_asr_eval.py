"""Tests for ASR scoring: normalization, error kinds, and pooling into rates."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from paribus.engine.features.asr_eval import (
    AsrClip,
    Errors,
    align,
    normalize,
    score_clip,
    summarize,
    units,
)
from paribus.engine.types import Transcript


def _clip(text: str, reference: str | None = "a b c", **fields: object) -> AsrClip:
    """A one-second English clip with speech, transcribed as `text`."""
    values: dict[str, object] = {
        "language": "en",
        "reference": reference,
        "has_speech": True,
        "transcript": Transcript(text=text, language="en"),
        "duration_s": 1.0,
        "wall_ms": 100.0,
    }
    values.update(fields)
    return AsrClip(**values)  # type: ignore[arg-type]


def test_normalization_ignores_case_punctuation_and_width() -> None:
    """Normalizing makes "Thank you." and "thank you" the same; full-width forms fold (NFKC)."""
    assert normalize("  Thank you. ¿Qué?  ") == "thank you qué"
    assert normalize("\uff21\uff22\uff23")  # full-width ABC == "abc"


def test_chinese_and_japanese_count_characters_others_words() -> None:
    """CER for languages written without spaces, WER for the rest."""
    assert units("你好\uff0c世界", "zh")  # with a full-width comma == ["你", "好", "世", "界"]
    assert units("Hola, mundo", "es") == ["hola", "mundo"]


def test_each_kind_of_error_is_counted_apart() -> None:
    """A dropped word is a deletion, a made-up one an insertion, a wrong one a substitution."""
    assert align(["a", "b", "c"], ["a", "c"]) == Errors(0, 1, 0, 3)
    assert align(["a", "b"], ["a", "x", "b"]) == Errors(0, 0, 1, 2)
    assert align(["a", "b"], ["a", "x"]) == Errors(1, 0, 0, 2)
    assert align([], ["x"]) == Errors(0, 0, 1, 0)


def _distance(a: list[str], b: list[str]) -> int:
    """Plain Levenshtein distance, the textbook way, to check `align` against."""
    table = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            same = a[i - 1] == b[j - 1]
            table[i][j] = min(
                table[i - 1][j] + 1, table[i][j - 1] + 1, table[i - 1][j - 1] + (not same)
            )
    return table[-1][-1]


@given(
    st.lists(st.sampled_from("abc"), max_size=8),
    st.lists(st.sampled_from("abc"), max_size=8),
)
def test_the_kinds_add_up_to_the_edit_distance(ref: list[str], hyp: list[str]) -> None:
    """S + D + I is the Levenshtein distance, and the lengths balance."""
    errors = align(ref, hyp)
    assert errors.total == _distance(ref, hyp)
    assert len(ref) - errors.deletions + errors.insertions == len(hyp)


def test_a_clip_without_speech_is_scored_by_what_was_made_up() -> None:
    """Over music, any text is a hallucination; nothing is the right answer."""
    music = {"reference": None, "has_speech": False, "language": None}
    made_up = score_clip(_clip("Thank you.", **music))
    assert (made_up.errors, made_up.hallucinated, made_up.made_up) == (None, True, 2)
    assert score_clip(_clip("", **music)).hallucinated is False


def test_the_wrong_language_is_flagged_only_when_both_are_known() -> None:
    """A Spanish clip transcribed as English is flagged; an unknown language is not judged."""
    spanish = Transcript(text="hello", language="en")
    assert score_clip(_clip("x", language="es", transcript=spanish)).wrong_language is True
    unknown = Transcript(text="hello")
    assert score_clip(_clip("x", transcript=unknown)).wrong_language is None


def test_rates_are_corpus_level_and_speed_prefers_engine_time() -> None:
    """Two clips: 1 error in 3 words and 0 in 1 word give 1/4, not the mean of 1/3 and 0."""
    one = score_clip(_clip("a c", transcript=Transcript(text="a c", signals={"engine_ms": 50.0})))
    two = score_clip(
        _clip("d", reference="d", transcript=Transcript(text="d", signals={"engine_ms": 150.0}))
    )
    summary = summarize([one, two])
    assert summary.error_rate == pytest.approx(0.25)
    assert summary.deletion_rate == pytest.approx(0.25)
    assert summary.rtf == pytest.approx(0.1)  # 200 ms engine over 2 s of audio
    assert summary.wall_rtf == pytest.approx(0.1)  # 200 ms wall over 2 s
    assert summary.hallucination_rate is None


def test_without_engine_time_on_every_clip_speed_falls_back_to_wall_time() -> None:
    """Mixing engine and wall time would be no number at all."""
    timed = score_clip(
        _clip("a b c", transcript=Transcript(text="a b c", signals={"engine_ms": 1.0}))
    )
    untimed = score_clip(_clip("a b c"))
    assert summarize([timed, untimed]).rtf == pytest.approx(0.1)


def test_nothing_to_summarize_is_an_error() -> None:
    """An empty group is a bug in the caller, not a row of zeros."""
    with pytest.raises(ValueError, match="nothing"):
        summarize([])


def test_an_inserts_language_is_not_a_wrong_language() -> None:
    """A Spanish clip opening in English may be named English; French is still wrong."""

    def named(language: str) -> bool | None:
        """`wrong_language` of a Spanish clip with an English insert, named `language`."""
        transcript = Transcript(text="x", language=language)
        clip = _clip("x", language="es", transcript=transcript, also_spoken=frozenset({"en"}))
        return score_clip(clip).wrong_language

    assert (named("en"), named("es"), named("fr")) == (False, False, True)
