"""Tests for testsets.population: dealing phrases to conditions in known shares."""

from dataclasses import dataclass
from typing import Any

import pytest

from testsets.population import allocate, share_counts
from testsets.recipe import Condition


@dataclass(frozen=True)
class _Phrase:
    """A stand-in for a built phrase: only the key and the language matter here."""

    key: str
    language: str | None = "en"


def _conditions(*specs: tuple[str, float] | dict[str, Any]) -> list[Condition]:
    """Conditions from `(name, share)` pairs or full mappings."""
    return [
        Condition.model_validate(
            spec if isinstance(spec, dict) else {"name": spec[0], "share": spec[1]}
        )
        for spec in specs
    ]


def _phrases(count: int, language: str = "en") -> list[_Phrase]:
    """`count` phrases with distinct keys in one language."""
    return [_Phrase(f"{language}/{number:03d}", language) for number in range(count)]


def test_share_counts_add_up_to_the_total() -> None:
    """Largest remainder: 10 phrases at 1/3 each give 4, 3, 3, never 3, 3, 3."""
    assert share_counts(10, [1 / 3, 1 / 3, 1 / 3]) == [4, 3, 3]
    assert share_counts(7, [0.5, 0.25, 0.25]) == [3, 2, 2]
    assert share_counts(0, [0.5, 0.5]) == [0, 0]


def test_every_phrase_goes_to_exactly_one_condition() -> None:
    """The deal is a partition: no phrase twice, none left out, counts as the shares say."""
    phrases = _phrases(20)
    dealt = allocate(phrases, _conditions(("clean", 0.5), ("music", 0.3), ("noise", 0.2)), 1)

    assert {name: len(group) for name, group in dealt.items()} == {
        "clean": 10,
        "music": 6,
        "noise": 4,
    }
    keys = [phrase.key for group in dealt.values() for phrase in group]
    assert sorted(keys) == sorted(phrase.key for phrase in phrases)


def test_the_deal_depends_on_the_seed_only() -> None:
    """The same seed deals the same phrases, in load order; another seed deals others."""
    phrases = _phrases(30)
    conditions = _conditions(("clean", 0.5), ("music", 0.5))

    first = allocate(phrases, conditions, 1)

    assert first == allocate(phrases, conditions, 1)
    assert first != allocate(phrases, conditions, 2)
    assert first["music"] == sorted(first["music"], key=lambda phrase: phrase.key)


def test_a_condition_with_languages_is_served_first() -> None:
    """A code-switch condition gets its English phrases even when listed after `clean`."""
    phrases = _phrases(6, "en") + _phrases(4, "de")
    conditions = _conditions(
        ("clean", 0.4),
        ("music", 0.2),
        {"name": "switch", "share": 0.4, "languages": ["en"]},
    )

    dealt = allocate(phrases, conditions, 3)

    assert len(dealt["switch"]) == 4
    assert {phrase.language for phrase in dealt["switch"]} == {"en"}


def test_too_few_phrases_in_a_conditions_languages_is_an_error() -> None:
    """Asking for more English phrases than exist fails with the condition's name."""
    phrases = _phrases(2, "en") + _phrases(8, "de")
    conditions = _conditions(("clean", 0.5), {"name": "switch", "share": 0.5, "languages": ["en"]})

    with pytest.raises(ValueError, match="'switch' needs 5 phrases"):
        allocate(phrases, conditions, 1)


def test_conditions_without_speech_get_no_phrases() -> None:
    """A `speech: none` condition makes its own clips and takes no share of the phrases."""
    silence = {
        "name": "silence",
        "speech": "none",
        "count": 3,
        "ops": [{"generate": {"fill": "zero", "seconds": 1}}],
    }

    dealt = allocate(_phrases(4), _conditions(("clean", 1.0), silence), 1)

    assert set(dealt) == {"clean"}
    assert len(dealt["clean"]) == 4
