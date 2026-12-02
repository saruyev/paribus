"""How far each signal agrees with gold, overall and per stratum.

Architecture section 4: every signal has a measured reliability, and a finding says
which rung it rests on. For each signal, each stratum and the whole set, this counts
the rows where both the signal and gold answer and reports:

- the confusion counts of the flag against gold, and precision and recall with a
  Wilson 95% interval, which stays inside [0, 1] and is honest on small counts;
- AUROC of the score: the chance that a row with the symptom scores higher than one
  without, threshold-free, so a good signal at a bad threshold still shows as good;
- how many gold rows the signal could not answer (a missing feature), because a
  signal that is right but silent half the time is not the same signal.

Per the evidence rules (section 1) the numbers are per stratum, and a stratum with
fewer than `min_n` judged rows is marked rather than hidden. A signal is judged only
on its own symptom.
"""

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from paribus.engine.gold import GoldRow
from paribus.engine.signals import SignalRow
from paribus.engine.strata import MISSING

# The stratum label of all rows together.
ALL = "(all)"

# z of a two-sided 95% interval.
_Z95 = 1.959963984540054

type Interval = tuple[float, float]


@dataclass(frozen=True)
class Judged:
    """One row as a signal and gold see it.

    Attributes:
        score: The signal's score, higher is worse; None if it could not say.
        flag: The signal's flag; None if it could not say.
        gold: Whether gold says the symptom is present.
    """

    score: float | None
    flag: bool | None
    gold: bool


@dataclass(frozen=True)
class Reliability:
    """How one signal agrees with gold on one stratum.

    Attributes:
        signal: The signal's name.
        symptom: The symptom it is evidence of.
        stratum: The stratum, or `ALL`.
        rows: Rows with a gold answer for the symptom.
        unanswered: Of those, rows where the signal's flag was None.
        positives: Answered rows where gold says the symptom is present.
        tp: Flagged and present.
        fp: Flagged and absent.
        fn: Not flagged and present.
        tn: Not flagged and absent.
        precision: tp / (tp + fp); None when nothing was flagged.
        precision_ci: Its Wilson 95% interval.
        recall: tp / (tp + fn); None when gold has no positives.
        recall_ci: Its Wilson 95% interval.
        auroc: Area under the ROC curve of the score; None without both classes.
        too_few: Fewer than `min_n` answered rows: read with care.
    """

    signal: str
    symptom: str
    stratum: str
    rows: int
    unanswered: int
    positives: int
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float | None
    precision_ci: Interval | None
    recall: float | None
    recall_ci: Interval | None
    auroc: float | None
    too_few: bool


def wilson(successes: int, n: int) -> Interval | None:
    """Return the Wilson 95% interval of `successes` out of `n`; None for n = 0."""
    if n == 0:
        return None
    p = successes / n
    z2 = _Z95 * _Z95
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = _Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def auroc(scored: Sequence[tuple[float, bool]]) -> float | None:
    """Return the AUROC of `(score, label)` pairs (Mann-Whitney, ties count half).

    None when the pairs do not hold both labels.
    """
    positives = sum(label for _, label in scored)
    negatives = len(scored) - positives
    if positives == 0 or negatives == 0:
        return None
    ranks = _average_ranks([score for score, _ in scored])
    positive_ranks = sum(rank for rank, (_, label) in zip(ranks, scored, strict=True) if label)
    return (positive_ranks - positives * (positives + 1) / 2) / (positives * negatives)


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Return the 1-based rank of each value, tied values sharing their mean rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            ranks[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def measure(key: tuple[str, str, str], judged: Sequence[Judged], min_n: int) -> Reliability:
    """Return the reliability of one `(signal, symptom, stratum)` from its judged rows."""
    signal, symptom, stratum = key
    answered = [row for row in judged if row.flag is not None]
    tp = sum(row.flag is True and row.gold for row in answered)
    fp = sum(row.flag is True and not row.gold for row in answered)
    fn = sum(row.flag is False and row.gold for row in answered)
    tn = len(answered) - tp - fp - fn
    scored = [(row.score, row.gold) for row in judged if row.score is not None]
    return Reliability(
        signal=signal,
        symptom=symptom,
        stratum=stratum,
        rows=len(judged),
        unanswered=len(judged) - len(answered),
        positives=tp + fn,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=tp / (tp + fp) if tp + fp else None,
        precision_ci=wilson(tp, tp + fp),
        recall=tp / (tp + fn) if tp + fn else None,
        recall_ci=wilson(tp, tp + fn),
        auroc=auroc(scored),
        too_few=len(answered) < min_n,
    )


def reliability(
    signal_rows: Iterable[SignalRow],
    gold: Iterable[GoldRow],
    strata: Mapping[str, str],
    min_n: int = 30,
) -> list[Reliability]:
    """Return each signal's reliability vs gold, over all rows and per stratum.

    `strata` maps a record id to its stratum; a record it does not name is `MISSING`.
    Rows without a gold answer for the signal's symptom are left out. Results are
    sorted by signal, then `ALL` first and the strata by name.
    """
    truth = {(row.record_id, row.channel): row.labels for row in gold}
    groups: dict[tuple[str, str, str], list[Judged]] = defaultdict(list)
    for row in signal_rows:
        label = truth.get((row.record_id, row.channel), {}).get(row.symptom)
        if label is None:
            continue
        judged = Judged(row.score, row.flag, label)
        stratum = strata.get(row.record_id, MISSING)
        groups[row.signal, row.symptom, ALL].append(judged)
        groups[row.signal, row.symptom, stratum].append(judged)
    keys = sorted(groups, key=lambda key: (key[0], key[2] != ALL, key[2]))
    return [measure(key, groups[key], min_n) for key in keys]
