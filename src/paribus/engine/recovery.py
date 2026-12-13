"""Score a slice search against a known truth: which injected slices it found, which it invented.

A population test set (architecture section 14) puts every row in exactly one condition
(`clean`, `pad_zero`, `music_snr5`, ...), so the true slices are known. This module compares
the slices a search reported with them, with no model and no IO, so the same code scores the
no-agent baseline today and the agent later.

- **Recall** is per condition: a condition is *recovered* when some reported slice has a
  Jaccard overlap with its rows of at least `min_jaccard`. Recall over a set of target
  conditions is the share of them recovered.
- **Precision** is per slice: a slice is *true* when at least `min_purity` of its rows sit in
  a corrupted (non-clean) condition, whichever one. A slice that mixes several corruptions
  (say "speech ratio below 0.3": every padded and every silent clip) is true, because it
  describes real damage even though it matches no single condition. Everything else is a
  *false slice*: the search reported structure that is not an injected corruption.

A condition counts as a target of the symptom only when the symptom is truly enriched in it
(`relevant_conditions`): music mixed in at 5 dB is a slice of the input but not a slice of
hallucinations, and a search must not be punished for ignoring it.

Synthetic data measures sensitivity only (architecture section 1).
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from paribus.engine.slices import Frame, StatsConfig, correct, slice_stats

type _Mask = NDArray[np.bool_]


@dataclass(frozen=True)
class RecoveryConfig:
    """When a reported slice counts as a condition, and as true.

    Attributes:
        min_jaccard: Smallest Jaccard overlap for a slice to recover a condition.
        min_purity: Smallest share of a slice's rows in corrupted conditions for it to be true.
        clean: Name of the condition that is not a corruption.
    """

    min_jaccard: float = 0.5
    min_purity: float = 0.8
    clean: str = "clean"

    def __post_init__(self) -> None:
        """Reject thresholds outside (0, 1].

        Raises:
            ValueError: If either threshold is not in (0, 1].
        """
        if not (0 < self.min_jaccard <= 1 and 0 < self.min_purity <= 1):
            raise ValueError("min_jaccard and min_purity must be in (0, 1]")


@dataclass(frozen=True)
class ConditionRecovery:
    """How well the reported slices cover one injected condition.

    Attributes:
        condition: The condition's name.
        rows: Rows in the condition.
        best_slice: Index of the reported slice that overlaps it most, None if no slice
            touches it.
        jaccard: That slice's Jaccard overlap with the condition (0.0 without a slice).
        coverage: Share of the condition's rows inside that slice (0.0 without a slice).
        recovered: Whether `jaccard` reaches the threshold.
    """

    condition: str
    rows: int
    best_slice: int | None
    jaccard: float
    coverage: float
    recovered: bool


@dataclass(frozen=True)
class SliceVerdict:
    """Whether one reported slice describes injected damage.

    Attributes:
        index: Position of the slice in the reported list.
        rows: Rows in the slice.
        purity: Share of its rows in corrupted conditions (0.0 for an empty slice).
        best_condition: The condition it overlaps most, None if it touches none.
        jaccard: Its Jaccard overlap with that condition.
        true: Whether `purity` reaches the threshold.
    """

    index: int
    rows: int
    purity: float
    best_condition: str | None
    jaccard: float
    true: bool


@dataclass(frozen=True)
class Recovery:
    """The score of one search against the truth.

    Attributes:
        conditions: One entry per corrupted condition, in name order.
        slices: One verdict per reported slice, in report order.
        targets: The conditions recall is counted over.
        recall: Recovered targets / targets; None without targets.
        precision: True slices / reported slices; None without slices.
    """

    conditions: list[ConditionRecovery]
    slices: list[SliceVerdict]
    targets: tuple[str, ...]
    recall: float | None
    precision: float | None

    @property
    def false_slices(self) -> list[SliceVerdict]:
        """Return the reported slices that are not true, in report order."""
        return [verdict for verdict in self.slices if not verdict.true]


def _condition_masks(keys: Sequence[str], truth: Mapping[str, str]) -> dict[str, _Mask]:
    """Return one membership mask per condition, aligned to `keys`.

    Args:
        keys: Row keys of the frame, in frame order.
        truth: Row key to the condition the row was built with.

    Returns:
        Masks by condition name, in name order.

    Raises:
        ValueError: If a row has no condition.
    """
    missing = [key for key in keys if key not in truth]
    if missing:
        raise ValueError(f"rows without a condition: {missing[:3]}")
    labels = np.array([truth[key] for key in keys], dtype=object)
    return {name: labels == name for name in sorted(set(labels.tolist()))}


def _jaccard(left: _Mask, right: _Mask) -> float:
    """Return |left and right| / |left or right|, 0.0 when both are empty."""
    union = int((left | right).sum())
    return 0.0 if union == 0 else int((left & right).sum()) / union


def _best_slice(condition: _Mask, masks: Sequence[_Mask]) -> tuple[int | None, float, float]:
    """Return the slice overlapping `condition` most: its index, Jaccard and coverage.

    Ties go to the earlier slice. A slice that shares no row is not a match.
    """
    best: tuple[int | None, float, float] = (None, 0.0, 0.0)
    size = int(condition.sum())
    for index, mask in enumerate(masks):
        jaccard = _jaccard(condition, mask)
        if jaccard > best[1]:
            best = (index, jaccard, int((condition & mask).sum()) / size if size else 0.0)
    return best


def _condition_recovery(
    name: str, mask: _Mask, masks: Sequence[_Mask], config: RecoveryConfig
) -> ConditionRecovery:
    """Score one condition against the reported slices."""
    index, jaccard, coverage = _best_slice(mask, masks)
    return ConditionRecovery(
        name, int(mask.sum()), index, jaccard, coverage, jaccard >= config.min_jaccard
    )


def _verdict(
    index: int, mask: _Mask, conditions: Mapping[str, _Mask], config: RecoveryConfig
) -> SliceVerdict:
    """Judge one slice: purity against corrupted conditions, and its closest condition."""
    rows = int(mask.sum())
    corrupted = sum(int((mask & m).sum()) for name, m in conditions.items() if name != config.clean)
    purity = corrupted / rows if rows else 0.0
    closest = max(conditions, key=lambda name: _jaccard(conditions[name], mask))
    jaccard = _jaccard(conditions[closest], mask)
    return SliceVerdict(
        index, rows, purity, closest if jaccard > 0 else None, jaccard, purity >= config.min_purity
    )


def recover(
    keys: Sequence[str],
    truth: Mapping[str, str],
    masks: Sequence[_Mask],
    targets: Sequence[str],
    config: RecoveryConfig = RecoveryConfig(),
) -> Recovery:
    """Score reported slices against the injected conditions.

    Args:
        keys: Row keys of the frame the slices were found on, in frame order.
        truth: Row key to its condition; every key must be present.
        masks: Membership of each reported slice, aligned to `keys`, in report order.
        targets: Conditions recall counts; each must be a corrupted condition of `truth`.
        config: Overlap and purity thresholds.

    Returns:
        Per-condition recovery, per-slice verdicts, recall and precision.

    Raises:
        ValueError: If a row has no condition, a mask is misaligned, or a target is unknown
            or is the clean condition.
    """
    conditions = _condition_masks(keys, truth)
    for mask in masks:
        if mask.dtype != np.bool_ or mask.shape != (len(keys),):
            raise ValueError("slice masks must be Boolean and aligned with keys")
    unknown = [name for name in targets if name not in conditions or name == config.clean]
    if unknown:
        raise ValueError(f"targets that are not corrupted conditions: {unknown}")
    rows = [
        _condition_recovery(name, mask, masks, config)
        for name, mask in conditions.items()
        if name != config.clean
    ]
    verdicts = [_verdict(i, mask, conditions, config) for i, mask in enumerate(masks)]
    hit = sum(row.recovered for row in rows if row.condition in targets)
    return Recovery(
        rows,
        verdicts,
        tuple(targets),
        hit / len(targets) if targets else None,
        sum(v.true for v in verdicts) / len(verdicts) if verdicts else None,
    )


def relevant_conditions(
    frame: Frame, truth: Mapping[str, str], clean: str = "clean", alpha: float = 0.05
) -> list[str]:
    """Return the corrupted conditions where the frame's symptom is truly enriched.

    A condition qualifies when its symptom rate beats the rate outside it
    with a BH-corrected q-value below `alpha`, counted across the conditions tested. A symptom
    that never occurs outside the condition (an undefined lift) is the strongest case, so the
    comparison is on rates. This is
    the truth a search can be asked for: with an ideal signal, these are the slices that
    exist, not every corruption that was injected.

    Args:
        frame: Rows with the symptom flags the search will use.
        truth: Row key to condition.
        clean: Name of the condition that is not a corruption.
        alpha: Largest q-value that counts as enriched.

    Returns:
        Condition names in name order.

    Raises:
        ValueError: If a row has no condition.
    """
    conditions = {
        name: mask for name, mask in _condition_masks(frame.keys, truth).items() if name != clean
    }
    config = StatsConfig(bootstrap=0)
    stats = correct([slice_stats(frame, mask, config) for mask in conditions.values()])
    return [
        name
        for name, item in zip(conditions, stats, strict=True)
        if item.rate_in is not None
        and item.rate_in > (item.rate_out or 0.0)
        and item.q_value is not None
        and item.q_value < alpha
    ]
