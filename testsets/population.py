"""Split phrases among the conditions of a `population` recipe, in the recipe's shares.

A paired set gives every condition the same phrases, which is right for scoring a
component but not for slice search: there a slice must be a part of the input, the way
music is a part of real traffic. In a population each phrase goes to exactly one
condition, so the set's truth is "this share of the input is music at 5 dB".

Phrases are ranked by a hash of the recipe seed and their key, then dealt out in that
order. The same recipe always deals the same phrases to the same conditions.
"""

import hashlib
from collections.abc import Sequence
from typing import Protocol

from testsets.recipe import Condition


class Dealt(Protocol):
    """What the allocation needs to know about a phrase: who it is and its language."""

    @property
    def key(self) -> str:
        """Unique key of the phrase within the recipe; it decides the phrase's rank."""
        ...

    @property
    def language(self) -> str | None:
        """Language of the phrase, matched against a condition's `languages`."""
        ...


def allocate[P: Dealt](
    phrases: Sequence[P], conditions: Sequence[Condition], seed: int
) -> dict[str, list[P]]:
    """Give each phrase to exactly one speech condition, in the conditions' shares.

    Conditions with `languages` are served first, so a code-switch condition gets its
    English phrases before an unrestricted condition can take them all; the others
    follow in recipe order. Each condition takes the best-ranked phrases still free that
    it accepts. Conditions without speech get no phrases.

    Args:
        phrases: Every phrase of the recipe, in load order.
        conditions: The recipe's conditions; every speech condition has a `share`.
        seed: The recipe seed, so a different seed deals a different population.

    Returns:
        Phrases by condition name, for every speech condition, each list in load order.

    Raises:
        ValueError: If a condition accepts fewer free phrases than its share needs.
    """
    speech = [condition for condition in conditions if condition.speech == "all"]
    counts = share_counts(len(phrases), [condition.share or 0.0 for condition in speech])
    free = sorted(phrases, key=lambda phrase: rank("population", seed, phrase.key))
    taken: dict[str, set[str]] = {}
    for condition, count in sorted(
        zip(speech, counts, strict=True), key=lambda pair: pair[0].languages is None
    ):
        fits = [p for p in free if condition.languages is None or p.language in condition.languages]
        if len(fits) < count:
            raise ValueError(
                f"condition {condition.name!r} needs {count} phrases, "
                f"only {len(fits)} free ones are in its languages"
            )
        taken[condition.name] = {phrase.key for phrase in fits[:count]}
        free = [phrase for phrase in free if phrase.key not in taken[condition.name]]
    return {c.name: [p for p in phrases if p.key in taken[c.name]] for c in speech}


def share_counts(total: int, shares: Sequence[float]) -> list[int]:
    """Turn shares that add up to 1 into whole counts that add up to `total`.

    Largest remainder: each share gets the floor of `share * total`, then the phrases
    left over go one each to the largest fractional parts, the earlier condition first
    on a tie. A count is never off its exact value by a whole phrase or more.
    """
    exact = [share * total for share in shares]
    counts = [int(value) for value in exact]
    by_remainder = sorted(range(len(shares)), key=lambda i: (counts[i] - exact[i], i))
    for index in by_remainder[: total - sum(counts)]:
        counts[index] += 1
    return counts


def rank(purpose: str, seed: int, key: str) -> str:
    """A stable place in a seeded draw: a hash of what the draw is for, the seed and a key.

    `purpose` keeps two draws apart: the phrases dealt first to a condition are not also
    the first to be duplicated.
    """
    return hashlib.sha256(f"{purpose}:{seed}:{key}".encode()).hexdigest()
