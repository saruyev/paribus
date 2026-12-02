"""Measure a slice's traffic, symptom, audio duration, cost and processing time.

Missing measurements make affected totals and shares undefined rather than partial.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from paribus.engine.slices import Frame, check_mask


@dataclass(frozen=True)
class SliceImpact:
    """What a slice costs: its share of the traffic and of the symptom, and its price.

    A measure (`audio_s`, `cost`, `wall_s`) is None whenever any row it needs is not measured:
    offline outputs carry no time and no price, and a partial sum would look like a real one.

    Attributes:
        traffic_share: Rows in the slice / all rows.
        symptom_share: Symptomatic rows in the slice / symptomatic rows in the frame; None if the
            frame has no symptomatic row.
        audio_s: Audio seconds of the slice's rows.
        cost: Money paid for the slice's rows.
        wall_s: Processing time of the slice's rows.
        audio_share: audio_s / the frame's audio seconds.
        cost_share: cost / the frame's cost.
        wall_share: wall_s / the frame's processing time.
        symptom_audio_s: Audio seconds of the slice's symptomatic rows.
        symptom_cost: Money paid for the slice's symptomatic rows (what the symptom costs here).
        symptom_wall_s: Processing time of the slice's symptomatic rows.
    """

    traffic_share: float
    symptom_share: float | None
    audio_s: float | None
    cost: float | None
    wall_s: float | None
    audio_share: float | None
    cost_share: float | None
    wall_share: float | None
    symptom_audio_s: float | None
    symptom_cost: float | None
    symptom_wall_s: float | None


def _total(values: NDArray[np.float64]) -> float | None:
    """Sum measured values only when every selected row is measured.

    Args:
        values: The measurements for the rows to sum.

    Returns:
        The complete total, zero for no rows, or None if any value is missing.
    """
    if np.isnan(values).any():
        return None
    return float(values.sum())


def _measure_impact(
    frame: Frame,
    mask: NDArray[np.bool_],
    symptom_mask: NDArray[np.bool_],
    name: Literal["audio_s", "cost", "wall_s"],
) -> tuple[float | None, float | None, float | None]:
    """Calculate the slice total, frame share and symptomatic total for one measure.

    Args:
        frame: The observations whose measurements are used.
        mask: Validated slice membership.
        symptom_mask: Selected symptomatic rows.
        name: The measure to summarize.

    Returns:
        The slice total, its share of the frame total, and the symptom total.
        An empty slice has a zero share even when the frame total is unavailable or zero.
    """
    values = frame.measure(name)
    total = _total(values[mask])
    symptom_total = _total(values[symptom_mask])
    if not mask.any():
        return total, 0.0, symptom_total
    frame_total = _total(values)
    share = (
        None if total is None or frame_total is None or frame_total == 0 else total / frame_total
    )
    return total, share, symptom_total


def slice_impact(frame: Frame, mask: NDArray[np.bool_]) -> SliceImpact:
    """Calculate the impact of the rows selected by a mask.

    Args:
        frame: Nonempty frame of observations and measurements.
        mask: One-dimensional Boolean membership array aligned with the frame.

    Returns:
        Traffic and symptom shares and complete measured totals and shares.

    Raises:
        ValueError: If the mask is not a Boolean vector of the frame's length.
    """
    mask = check_mask(mask, len(frame))
    symptom_mask = mask & frame.symptomatic
    symptoms = int(np.count_nonzero(frame.symptomatic))
    symptom_share = int(np.count_nonzero(symptom_mask)) / symptoms if symptoms else None
    audio_s, audio_share, symptom_audio_s = _measure_impact(frame, mask, symptom_mask, "audio_s")
    cost, cost_share, symptom_cost = _measure_impact(frame, mask, symptom_mask, "cost")
    wall_s, wall_share, symptom_wall_s = _measure_impact(frame, mask, symptom_mask, "wall_s")
    return SliceImpact(
        traffic_share=int(np.count_nonzero(mask)) / len(frame),
        symptom_share=symptom_share,
        audio_s=audio_s,
        cost=cost,
        wall_s=wall_s,
        audio_share=audio_share,
        cost_share=cost_share,
        wall_share=wall_share,
        symptom_audio_s=symptom_audio_s,
        symptom_cost=symptom_cost,
        symptom_wall_s=symptom_wall_s,
    )
