"""Scoring a VAD against ground-truth speech spans, frame by frame.

Truth and prediction are both turned into masks of short frames (10 ms by default) and
compared frame by frame. Two corrections keep the score about the VAD and not about the
truth: pauses in the truth shorter than `min_gap_ms` are merged away (forced alignments
mark 30-100 ms gaps between words that no VAD should cut), and frames within
`collar_ms` of a truth edge are not scored (a 20 ms disagreement on where a word starts
is not an error worth counting).

Truth comes in two kinds. `alignment` (forced alignments) is exact, so precision and
recall are both meaningful. `utterance_bounds` marks the whole utterance, pauses
included, as speech: there, predicted silence inside the bounds may be right, so recall
is only a lower bound and precision is not reported. Frames outside the bounds are
silence or added background either way, so false alarms are counted for both kinds.
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from paribus.engine.features.vad import Span

type TruthKind = Literal["alignment", "utterance_bounds"]
type Mask = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class Scoring:
    """How clips are scored; one object, since the three settings always travel together.

    Attributes:
        frame_ms: Length of the frames truth and prediction are compared on.
        collar_ms: Frames this close to a truth edge are not scored.
        min_gap_ms: Pauses in the truth shorter than this are treated as speech.
    """

    frame_ms: float = 10.0
    collar_ms: float = 50.0
    min_gap_ms: float = 250.0


@dataclass(frozen=True)
class Truth:
    """What a clip really contains: its speech spans, their kind and the clip's length.

    Attributes:
        spans: Ground-truth speech spans in seconds; empty for a clip without speech.
        kind: `alignment` (exact) or `utterance_bounds` (pauses counted as speech).
        duration: Length of the clip in seconds.
    """

    spans: Sequence[Span]
    kind: TruthKind
    duration: float


@dataclass(frozen=True)
class ClipScore:
    """The comparison of one clip's prediction with its truth.

    Attributes:
        kind: The truth kind, which decides what `summarize` may compute from the counts.
        tp: Scored frames that are speech in both.
        fp: Scored frames the VAD calls speech and the truth does not.
        fn: Scored frames of truth speech the VAD missed.
        tn: Scored frames that are non-speech in both.
        truth_ratio: Share of the clip that is speech in the (merged) truth.
        predicted_ratio: Share of the clip the VAD calls speech.
        duration: Length of the clip in seconds.
        elapsed: Seconds the VAD took on the clip.
    """

    kind: TruthKind
    tp: int
    fp: int
    fn: int
    tn: int
    truth_ratio: float
    predicted_ratio: float
    duration: float
    elapsed: float

    @property
    def has_speech(self) -> bool:
        """Return whether the truth has any speech in this clip."""
        return self.truth_ratio > 0


@dataclass(frozen=True)
class Summary:
    """Scores of a group of clips; a value is None where the group gives no basis for it.

    Attributes:
        clips: Number of clips.
        audio_seconds: Their total length.
        precision: Over `alignment` clips only.
        recall: Over `alignment` clips only.
        f1: Harmonic mean of the two.
        recall_bounds: Over `utterance_bounds` clips; a lower bound of the true recall.
        false_alarm_rate: Share of scored non-speech frames called speech, all clips.
        false_trigger_rate: Share of clips without speech where the VAD found any.
        false_trigger_seconds: Mean seconds of speech found in clips without speech.
        ratio_error: Mean absolute difference of predicted and true speech ratio.
        rtf: Real-time factor, VAD time over audio time; below 1 is faster than real time.
    """

    clips: int
    audio_seconds: float
    precision: float | None
    recall: float | None
    f1: float | None
    recall_bounds: float | None
    false_alarm_rate: float | None
    false_trigger_rate: float | None
    false_trigger_seconds: float | None
    ratio_error: float | None
    rtf: float | None


def merge_gaps(spans: Iterable[Span], min_gap: float) -> list[Span]:
    """Sort spans and join those separated by less than `min_gap` seconds (or overlapping)."""
    merged: list[Span] = []
    for start, end in sorted(spans):
        if merged and start - merged[-1][1] < min_gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def frame_mask(spans: Iterable[Span], duration: float, frame_ms: float) -> Mask:
    """Return one flag per frame: True where the frame's centre lies inside a span."""
    frame = frame_ms / 1000
    centres = (np.arange(_frame_count(duration, frame_ms)) + 0.5) * frame
    mask = np.zeros(len(centres), dtype=np.bool_)
    for start, end in spans:
        mask |= (centres >= start) & (centres < end)
    return mask


def score_clip(
    truth: Truth, predicted: Iterable[Span], elapsed: float, scoring: Scoring
) -> ClipScore:
    """Compare one clip's predicted spans with its truth, skipping frames in the collar."""
    spans = merge_gaps(truth.spans, scoring.min_gap_ms / 1000)
    real = frame_mask(spans, truth.duration, scoring.frame_ms)
    said = frame_mask(predicted, truth.duration, scoring.frame_ms)
    scored = ~_collar(spans, truth.duration, scoring)
    return ClipScore(
        kind=truth.kind,
        tp=int(np.sum(real & said & scored)),
        fp=int(np.sum(~real & said & scored)),
        fn=int(np.sum(real & ~said & scored)),
        tn=int(np.sum(~real & ~said & scored)),
        truth_ratio=_ratio(real),
        predicted_ratio=_ratio(said),
        duration=truth.duration,
        elapsed=elapsed,
    )


def summarize(scores: Sequence[ClipScore]) -> Summary:
    """Aggregate clip scores; frame counts are pooled, so long clips weigh more."""
    exact = [s for s in scores if s.kind == "alignment"]
    bounds = [s for s in scores if s.kind == "utterance_bounds"]
    silent = [s for s in scores if not s.has_speech]
    tp, fp, fn = (sum(getattr(s, name) for s in exact) for name in ("tp", "fp", "fn"))
    precision, recall = _share(tp, tp + fp), _share(tp, tp + fn)
    all_fp, all_tn = sum(s.fp for s in scores), sum(s.tn for s in scores)
    audio = sum(s.duration for s in scores)
    return Summary(
        clips=len(scores),
        audio_seconds=audio,
        precision=precision,
        recall=recall,
        f1=_f1(precision, recall),
        recall_bounds=_share(sum(s.tp for s in bounds), sum(s.tp + s.fn for s in bounds)),
        false_alarm_rate=_share(all_fp, all_fp + all_tn),
        false_trigger_rate=_mean([float(s.predicted_ratio > 0) for s in silent]),
        false_trigger_seconds=_mean([s.predicted_ratio * s.duration for s in silent]),
        ratio_error=_mean([abs(s.predicted_ratio - s.truth_ratio) for s in scores]),
        rtf=_share(sum(s.elapsed for s in scores), audio),
    )


def _frame_count(duration: float, frame_ms: float) -> int:
    """Return how many frames cover `duration`; a last partial frame counts."""
    return math.ceil(round(duration * 1000 / frame_ms, 6))


def _collar(spans: Sequence[Span], duration: float, scoring: Scoring) -> Mask:
    """Return the frames within `collar_ms` of any edge of the truth spans."""
    collar = scoring.collar_ms / 1000
    edges = [edge for span in spans for edge in span]
    return frame_mask(
        [(edge - collar, edge + collar) for edge in edges], duration, scoring.frame_ms
    )


def _ratio(mask: Mask) -> float:
    """Return the share of True frames, 0 for an empty mask."""
    return float(mask.mean()) if len(mask) else 0.0


def _share(part: float, whole: float) -> float | None:
    """Return part / whole, or None when there is nothing to divide by."""
    return part / whole if whole else None


def _mean(values: Sequence[float]) -> float | None:
    """Return the mean, or None for no values."""
    return sum(values) / len(values) if values else None


def _f1(precision: float | None, recall: float | None) -> float | None:
    """Return the harmonic mean of precision and recall.

    A VAD that finds none of the speech scores 0 even though its precision is undefined
    (it called nothing speech): an empty cell there would read as "no basis" when it is
    a complete miss. Without recall (no speech in the group) there is no F1.
    """
    if recall == 0:
        return 0.0
    if precision is None or recall is None:
        return None
    return _share(2 * precision * recall, precision + recall) or 0.0
