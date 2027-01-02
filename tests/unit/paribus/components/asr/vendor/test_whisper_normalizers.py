"""Tests for the vendored Whisper normalizers: what they fold together, and what they keep."""

from paribus.components.asr.vendor.whisper_normalizers import (
    BasicTextNormalizer,
    EnglishTextNormalizer,
)


def test_english_numbers_and_titles_read_the_same_either_way() -> None:
    """Spelled-out and written forms of one sentence normalize to the same text."""
    normalize = EnglishTextNormalizer()

    assert normalize("Dr. Smith paid twenty dollars") == normalize("doctor smith paid $20")


def test_english_contractions_and_fillers_do_not_cost_words() -> None:
    """A contraction is expanded and a filler word is dropped."""
    normalize = EnglishTextNormalizer()

    assert normalize("Uh, I won't go") == normalize("I will not go")


def test_english_british_spelling_is_folded_to_american() -> None:
    """The spelling map makes 'colour' and 'color' one word."""
    normalize = EnglishTextNormalizer()

    assert normalize("The colour") == normalize("the color")


def test_basic_drops_brackets_and_punctuation_but_keeps_diacritics() -> None:
    """Bracketed notes go, punctuation goes, and 'й' and 'é' stay as written."""
    normalize = BasicTextNormalizer()

    assert normalize("Привет, Йога [шум] (смех)") == "привет йога "
    assert normalize("Café!") == "café "


def test_basic_leaves_numbers_as_they_are() -> None:
    """The basic normalizer has no number rules, so '25' and 'twenty five' differ."""
    normalize = BasicTextNormalizer()

    assert normalize("25") != normalize("twenty five")
