"""Tests for the traffic, symptom and measured impact of a slice."""

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from paribus.engine.impact import SliceImpact, slice_impact
from paribus.engine.slices import Frame, Observation


def _frame() -> Frame:
    """Build a measured frame with two symptoms and an unanswered row.

    Returns:
        Four observations with complete measurements.
    """
    return Frame(
        [
            Observation("a", "1", {}, True, audio_s=10.0, cost=1.0, wall_s=2.0),
            Observation("b", "2", {}, False, audio_s=20.0, cost=2.0, wall_s=4.0),
            Observation("c", "3", {}, None, audio_s=30.0, cost=3.0, wall_s=6.0),
            Observation("d", "4", {}, True, audio_s=40.0, cost=4.0, wall_s=8.0),
        ],
        [],
    )


def test_measured_impact_includes_unanswered_traffic() -> None:
    """Count unanswered rows in traffic and totals, but not symptom impact."""
    impact = slice_impact(_frame(), np.array([True, True, True, False]))
    assert impact == SliceImpact(
        traffic_share=0.75,
        symptom_share=0.5,
        audio_s=60.0,
        cost=6.0,
        wall_s=12.0,
        audio_share=0.6,
        cost_share=0.6,
        wall_share=0.6,
        symptom_audio_s=10.0,
        symptom_cost=1.0,
        symptom_wall_s=2.0,
    )
    with pytest.raises(FrozenInstanceError):
        impact.traffic_share = 0.0  # type: ignore[misc]


def test_missing_measures_inside_and_outside_slice() -> None:
    """Missing selected rows invalidate totals; missing outside rows only invalidate shares."""
    frame = Frame(
        [
            Observation("a", "1", {}, True, audio_s=None, cost=2.0, wall_s=3.0),
            Observation("b", "2", {}, False, audio_s=4.0, cost=5.0, wall_s=None),
        ],
        [],
    )
    impact = slice_impact(frame, np.array([True, False]))
    assert impact.audio_s is None
    assert impact.audio_share is None
    assert impact.symptom_audio_s is None
    assert impact.cost == 2.0
    assert impact.cost_share == pytest.approx(2 / 7)
    assert impact.symptom_cost == 2.0
    assert impact.wall_s == 3.0
    assert impact.wall_share is None
    assert impact.symptom_wall_s == 3.0


def test_missing_nonsymptomatic_measure_does_not_invalidate_symptom_total() -> None:
    """Symptom totals require measurements only for selected symptomatic rows."""
    frame = Frame(
        [
            Observation("a", "1", {}, True, audio_s=10.0, cost=1.0, wall_s=2.0),
            Observation("b", "2", {}, None, audio_s=None, cost=None, wall_s=None),
        ],
        [],
    )
    impact = slice_impact(frame, np.array([True, True]))
    assert (impact.audio_s, impact.cost, impact.wall_s) == (None, None, None)
    assert (impact.symptom_audio_s, impact.symptom_cost, impact.symptom_wall_s) == (10.0, 1.0, 2.0)


def test_empty_slice() -> None:
    """An empty slice has zero totals and shares when the frame has symptoms."""
    impact = slice_impact(_frame(), np.zeros(4, dtype=bool))
    assert impact == SliceImpact(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_empty_slice_with_missing_or_zero_frame_measures() -> None:
    """Empty slices have zero measure shares even with missing or zero frame totals."""
    frame = Frame([Observation("a", "1", {}, True, audio_s=None, cost=0.0, wall_s=0.0)], [])
    impact = slice_impact(frame, np.array([False]))
    assert (impact.audio_share, impact.cost_share, impact.wall_share) == (0.0, 0.0, 0.0)
    assert (impact.audio_s, impact.cost, impact.wall_s) == (0.0, 0.0, 0.0)


def test_no_symptoms_and_zero_frame_totals() -> None:
    """No symptoms and zero measure denominators yield undefined shares."""
    frame = Frame([Observation("a", "1", {}, False, audio_s=0.0, cost=0.0, wall_s=0.0)], [])
    for selected in (True, False):
        impact = slice_impact(frame, np.array([selected]))
        assert impact.symptom_share is None
        assert (impact.symptom_audio_s, impact.symptom_cost, impact.symptom_wall_s) == (
            0.0,
            0.0,
            0.0,
        )
    impact = slice_impact(frame, np.array([True]))
    assert (impact.audio_share, impact.cost_share, impact.wall_share) == (None, None, None)


@pytest.mark.parametrize("mask", [np.array([1, 0, 0, 0]), np.array([True]), np.ones((4, 1), bool)])
def test_invalid_mask(mask: np.ndarray) -> None:
    """Reject non-boolean, wrong-length and non-vector masks.

    Args:
        mask: Invalid array to validate.
    """
    with pytest.raises(ValueError):
        slice_impact(_frame(), mask)
