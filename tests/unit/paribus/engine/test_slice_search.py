"""Exercise frame assembly and the end-to-end slice search contract."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

import paribus.engine.slice_search as search_module
from paribus.engine.features import FeatureRow, FeatureSpec
from paribus.engine.impact import slice_impact
from paribus.engine.signals import SignalRow
from paribus.engine.slice_search import FrameInputs, RowCost, build_frame, search_slices
from paribus.engine.slices import (
    Constraints,
    Frame,
    Observation,
    Slice,
    SliceStats,
    StatsConfig,
    correct,
    fit_tree,
    overlaps,
    scan_thresholds,
    slice_stats,
)


def _specs() -> list[FeatureSpec]:
    """Return declarations for the two feature packs.

    Returns:
        A numeric and a Boolean feature declaration.
    """
    return [
        FeatureSpec(name="a", kind="float", means="Numeric feature."),
        FeatureSpec(name="b", kind="bool", means="Boolean feature."),
    ]


def _signal(record: str, channel: int | None, flag: bool | None) -> SignalRow:
    """Make an answer for the selected signal.

    Args:
        record: Record identifier.
        channel: Channel identifier, or None for mixed audio.
        flag: Nullable symptom answer.

    Returns:
        A signal row for the requested observation.
    """
    return SignalRow(record, channel, "quality", "error", None, flag)


def _planted_frame(measured: bool = True) -> Frame:
    """Build a reproducible frame with one symptomatic feature quadrant.

    Args:
        measured: Whether to include complete impact measurements.

    Returns:
        Four hundred observations with a planted numeric/Boolean conjunction.
    """
    rng = np.random.default_rng(0)
    a = np.concatenate((rng.uniform(0, 0.49, 200), rng.uniform(0.51, 1, 200)))
    b = np.tile(np.repeat([False, True], 100), 2)
    noise = rng.integers(0, 2, size=400)
    noise_float = rng.uniform(0, 1, size=400)
    order = rng.permutation(400)
    rows = [
        Observation(
            key=f"row-{i}#all",
            group=f"group-{i // 2}",
            features={
                "a": float(a[i]),
                "b": bool(b[i]),
                "noise": bool(noise[i]),
                "noise_float": float(noise_float[i]),
            },
            symptom=bool(a[i] > 0.5 and b[i]),
            audio_s=2.0 if measured else None,
            cost=0.5 if measured else None,
            wall_s=1.0 if measured else None,
        )
        for i in order
    ]
    specs = [
        *_specs(),
        FeatureSpec(name="noise", kind="bool", means="Independent noise."),
        FeatureSpec(name="noise_float", kind="float", means="Independent numeric noise."),
    ]
    return Frame(rows, specs)


def _constraints() -> Constraints:
    """Return small, deterministic search limits for the planted frame.

    Returns:
        Constraints permitting all eligible candidates to be compared.
    """
    return Constraints(min_rows=20, min_symptomatic=5, quantiles=2, max_jaccard=1.0)


def _candidates(frame: Frame, constraints: Constraints) -> list[Slice]:
    """Enumerate distinct proposals in search order.

    Args:
        frame: Observations to search.
        constraints: Candidate-generation settings.

    Returns:
        Tree and scan proposals deduplicated by description.
    """
    candidates = [*fit_tree(frame, constraints), *scan_thresholds(frame, constraints)]
    return list({candidate.describe(): candidate for candidate in candidates}.values())


def _eligible(stats: SliceStats, constraints: Constraints) -> bool:
    """Check whether an automatically proposed slice passes screening.

    Args:
        stats: Bootstrap-free statistics for a proposal.
        constraints: Search size requirements.

    Returns:
        Whether the proposal is large and symptom-enriched.
    """
    return (
        stats.rows >= constraints.min_rows
        and stats.symptomatic_in >= constraints.min_symptomatic
        and stats.rate_in is not None
        and stats.rate_out is not None
        and stats.rate_in > stats.rate_out
    )


def test_build_frame_merges_packs_and_aligns_rows() -> None:
    """Merge pack values, preserve first appearance, and align signals and costs."""
    features = [
        FeatureRow("r2", 1, {"a": 0.2}),
        FeatureRow("r1", None, {"a": 0.8}),
        FeatureRow("r2", 0, {"a": 0.4}),
        FeatureRow("r2", 1, {"b": True}),
        FeatureRow("r1", None, {"b": False}),
        FeatureRow("r2", 0, {"b": True}),
    ]
    signals = [
        _signal("r1", None, True),
        _signal("r2", 1, False),
        SignalRow("r2", 0, "other", "error", None, True),
    ]
    inputs = FrameInputs(
        specs=_specs(),
        signal="quality",
        groups={"r1": "g1", "r2": "g2"},
        costs={"r2#1": RowCost(2.0, 0.5, 1.0), "r1#all": RowCost(5.0, 3.0, 4.0)},
    )
    frame = build_frame(features, signals, inputs)

    assert frame.keys == ["r2#1", "r1#all", "r2#0"]
    np.testing.assert_array_equal(frame.column("a"), [0.2, 0.8, 0.4])
    np.testing.assert_array_equal(frame.column("b"), [True, False, True])
    np.testing.assert_array_equal(frame.group_codes, [0, 1, 0])
    np.testing.assert_array_equal(frame.answered, [True, True, False])
    np.testing.assert_array_equal(frame.symptomatic, [False, True, False])
    np.testing.assert_array_equal(frame.measure("audio_s"), [2.0, 5.0, np.nan])
    np.testing.assert_array_equal(frame.measure("cost"), [0.5, 3.0, np.nan])
    np.testing.assert_array_equal(frame.measure("wall_s"), [1.0, 4.0, np.nan])


def test_build_frame_rejects_empty_features() -> None:
    """Reject an empty list rather than constructing an empty frame."""
    with pytest.raises(ValueError):
        build_frame([], [_signal("r", None, True)], FrameInputs(_specs(), "quality", {}))


def test_build_frame_keeps_explicit_null_flag_unanswered() -> None:
    """Treat a signal's null flag as unknown rather than a negative answer."""
    frame = build_frame(
        [FeatureRow("r", None, {"a": 0.1})],
        [_signal("r", None, None)],
        FrameInputs(_specs(), "quality", {"r": "g"}),
    )
    np.testing.assert_array_equal(frame.answered, [False])
    np.testing.assert_array_equal(frame.symptomatic, [False])


def test_build_frame_rejects_duplicate_feature_on_same_row() -> None:
    """Reject duplicate values across packs even when the values agree."""
    features = [FeatureRow("r", None, {"a": 0.1}), FeatureRow("r", None, {"a": 0.1})]
    with pytest.raises(ValueError):
        build_frame(
            features, [_signal("r", None, True)], FrameInputs(_specs(), "quality", {"r": "g"})
        )


def test_build_frame_rejects_unknown_signal() -> None:
    """Reject a selected signal that appears nowhere in the signal rows."""
    with pytest.raises(ValueError):
        build_frame(
            [FeatureRow("r", None, {"a": 0.1})],
            [_signal("r", None, True)],
            FrameInputs(_specs(), "missing", {"r": "g"}),
        )


def test_build_frame_rejects_missing_group() -> None:
    """Reject a feature record with no resampling group."""
    with pytest.raises(ValueError):
        build_frame(
            [FeatureRow("r", None, {"a": 0.1})],
            [_signal("r", None, True)],
            FrameInputs(_specs(), "quality", {}),
        )


def test_planted_search_corrects_all_eligible_against_all_trials() -> None:
    """Recover the planted mask and correct screened p-values over every proposal."""
    frame = _planted_frame()
    constraints = _constraints()
    candidates = _candidates(frame, constraints)
    screened = [
        (rule, slice_stats(frame, rule.mask(frame), StatsConfig(bootstrap=0)))
        for rule in candidates
    ]
    eligible = [(rule, stats) for rule, stats in screened if _eligible(stats, constraints)]
    expected = correct([stats for _, stats in eligible], tried=len(candidates))
    q_by_rule = {
        rule.describe(): stats.q_value for (rule, _), stats in zip(eligible, expected, strict=True)
    }

    result = search_slices(frame, constraints=constraints, config=StatsConfig(bootstrap=0))

    assert result.n_rows == len(frame)
    assert result.n_tried == len(candidates)
    assert len(eligible) < len(candidates)
    assert {item.slice.describe() for item in result.slices} == set(q_by_rule)
    assert result.slices[0].source == "tree"
    np.testing.assert_array_equal(result.slices[0].slice.mask(frame), frame.symptomatic)
    tree_names = {rule.describe() for rule in fit_tree(frame, constraints)}
    for item in result.slices:
        assert item.source == ("tree" if item.slice.describe() in tree_names else "scan")
        assert item.stats.q_value == pytest.approx(q_by_rule[item.slice.describe()])
    ranking = [
        (item.stats.q_value, -float(item.stats.rate_in or 0), item.slice.describe())
        for item in result.slices
    ]
    assert ranking == sorted(ranking)


def test_hypotheses_bypass_screening_and_take_precedence() -> None:
    """Keep small or depleted hypotheses once, ahead of identical scanned rules."""
    frame = _planted_frame()
    constraints = replace(_constraints(), max_slices=1, max_jaccard=0.0)
    depleted = Slice.parse("b == false")
    tiny = Slice.parse("a > 0.999999")
    duplicate_scan = Slice.parse("b == true")
    hypotheses = [depleted, tiny, duplicate_scan, depleted]
    result = search_slices(frame, hypotheses, constraints, StatsConfig(bootstrap=0))

    hypothesis_results = [item for item in result.slices if item.source == "hypothesis"]
    assert {item.slice.describe() for item in hypothesis_results} == {
        depleted.describe(),
        tiny.describe(),
        duplicate_scan.describe(),
    }
    assert len(hypothesis_results) == 3
    assert (
        next(item for item in hypothesis_results if item.slice == tiny).stats.rows
        < constraints.min_rows
    )
    assert next(item for item in hypothesis_results if item.slice == depleted).stats.rate_in == 0
    assert next(item for item in hypothesis_results if item.slice == tiny).stats.q_value == 1.0
    assert sum(item.source != "hypothesis" for item in result.slices) <= 1
    expected_names = {rule.describe() for rule in [*hypotheses, *_candidates(frame, constraints)]}
    assert result.n_tried == len(expected_names)


def test_max_slices_limits_only_automatic_results() -> None:
    """Retain multiple hypotheses in addition to the automatic slice limit."""
    frame = _planted_frame()
    constraints = replace(_constraints(), max_slices=1)
    hypotheses = [Slice.parse("a < 0"), Slice.parse("a > 2")]
    result = search_slices(frame, hypotheses, constraints, StatsConfig(bootstrap=0))
    assert sum(item.source == "hypothesis" for item in result.slices) == 2
    assert sum(item.source != "hypothesis" for item in result.slices) == 1
    assert len(result.slices) == 3


def test_hypotheses_participate_in_multiple_testing_correction() -> None:
    """Include screened-out hypotheses in correction while counting all proposals."""
    frame = _planted_frame()
    constraints = _constraints()
    hypothesis = Slice.parse("b == false")
    rules = [hypothesis, *_candidates(frame, constraints)]
    distinct = list({rule.describe(): rule for rule in rules}.values())
    screened = [
        (rule, slice_stats(frame, rule.mask(frame), StatsConfig(bootstrap=0))) for rule in distinct
    ]
    eligible = [
        (rule, stats)
        for rule, stats in screened
        if rule == hypothesis or _eligible(stats, constraints)
    ]
    adjusted = correct([stats for _, stats in eligible], tried=len(distinct))
    expected = {
        rule.describe(): stats.q_value for (rule, _), stats in zip(eligible, adjusted, strict=True)
    }

    result = search_slices(frame, [hypothesis], constraints, StatsConfig(bootstrap=0))
    assert result.n_tried == len(distinct)
    assert {item.slice.describe() for item in result.slices} == set(expected)
    for item in result.slices:
        assert item.stats.q_value == pytest.approx(expected[item.slice.describe()])


def test_distinctness_compares_against_hypotheses_and_kept_candidates() -> None:
    """Filter near-duplicates and align all overlap matrices to result order."""
    frame = _planted_frame()
    constraints = replace(_constraints(), max_jaccard=0.8)
    hypothesis = Slice.parse("a > 0.5 and b == true")
    result = search_slices(frame, [hypothesis], constraints, StatsConfig(bootstrap=0))
    masks = [item.slice.mask(frame) for item in result.slices]
    expected = overlaps(masks, frame.symptomatic)
    np.testing.assert_array_equal(result.overlaps.jaccard, expected.jaccard)
    np.testing.assert_array_equal(result.overlaps.containment, expected.containment)
    np.testing.assert_array_equal(result.overlaps.shared_symptom, expected.shared_symptom)
    for index, item in enumerate(result.slices):
        if item.source != "hypothesis":
            assert all(
                result.overlaps.jaccard[index, other] <= 0.8
                for other in range(len(masks))
                if other != index
            )
    tree = fit_tree(frame, constraints)
    assert any(np.array_equal(rule.mask(frame), hypothesis.mask(frame)) for rule in tree)
    assert all(
        item.slice.describe() not in {rule.describe() for rule in tree}
        for item in result.slices
        if item.source != "hypothesis"
    )


def test_jaccard_equal_to_limit_is_retained() -> None:
    """Keep a candidate whose overlap with a hypothesis equals the limit."""
    frame = _planted_frame()
    constraints = replace(_constraints(), max_jaccard=0.5)
    hypothesis = Slice.parse("a > 0.5 and b == true")
    result = search_slices(frame, [hypothesis], constraints, StatsConfig(bootstrap=0))
    boolean_rule = Slice.parse("b == true")
    found = next(item for item in result.slices if item.slice == boolean_rule)
    assert found.source == "scan"
    hypothesis_index = next(i for i, item in enumerate(result.slices) if item.slice == hypothesis)
    candidate_index = result.slices.index(found)
    assert result.overlaps.jaccard[hypothesis_index, candidate_index] == 0.5


def test_overlapping_hypotheses_all_remain_overlap_references() -> None:
    """Reject a candidate overlapping a hypothesis that itself overlaps another hypothesis."""
    rows = [Observation(str(i), str(i), {"a": float(i)}, 1 <= i < 9) for i in range(10)]
    frame = Frame(rows, [FeatureSpec(name="a", kind="float", means="Row index.")])
    constraints = Constraints(
        min_rows=1, min_symptomatic=0, max_depth=1, quantiles=10, max_jaccard=0.7
    )
    hypotheses = [Slice.parse("a < 9"), Slice.parse("a >= 1")]
    candidates = scan_thresholds(frame, constraints)
    candidate = next(
        rule for rule in candidates if np.array_equal(rule.mask(frame), np.arange(10) >= 2)
    )
    result = search_slices(frame, hypotheses, constraints, StatsConfig(bootstrap=0))
    assert _eligible(
        slice_stats(frame, candidate.mask(frame), StatsConfig(bootstrap=0)), constraints
    )
    assert [item.slice for item in result.slices if item.source == "hypothesis"] == hypotheses
    assert all(item.slice != candidate for item in result.slices)
    matrix = overlaps([rule.mask(frame) for rule in [*hypotheses, candidate]], frame.symptomatic)
    assert matrix.jaccard[0, 1] > constraints.max_jaccard
    assert matrix.jaccard[0, 2] == constraints.max_jaccard
    assert matrix.jaccard[1, 2] > constraints.max_jaccard


@pytest.mark.parametrize("symptom", [False, True])
def test_uniform_symptoms_produce_no_automatic_slices(symptom: bool) -> None:
    """Return no automatic findings when every symptom answer is the same.

    Args:
        symptom: Uniform answer assigned to all observations.
    """
    rows = [Observation(str(i), str(i), {"b": bool(i % 2)}, symptom) for i in range(80)]
    frame = Frame(rows, [FeatureSpec(name="b", kind="bool", means="A flag.")])
    result = search_slices(frame, constraints=_constraints(), config=StatsConfig(bootstrap=0))
    assert result.slices == []
    assert result.overlaps.jaccard.shape == (0, 0)
    assert result.n_rows == 80


@pytest.mark.parametrize("measured", [True, False])
def test_result_impact_uses_the_selected_masks(measured: bool) -> None:
    """Report complete measured impacts or explicitly missing measurements.

    Args:
        measured: Whether the frame has complete impact measurements.
    """
    frame = _planted_frame(measured)
    result = search_slices(frame, constraints=_constraints(), config=StatsConfig(bootstrap=0))
    assert result.slices
    for item in result.slices:
        assert item.impact == slice_impact(frame, item.slice.mask(frame))
        if measured:
            assert item.impact.audio_s == pytest.approx(item.stats.rows * 2.0)
            assert item.impact.cost == pytest.approx(item.stats.rows * 0.5)
            assert item.impact.wall_s == pytest.approx(item.stats.rows * 1.0)
            complement = slice_impact(frame, ~item.slice.mask(frame))
            assert item.impact.traffic_share + complement.traffic_share == pytest.approx(1.0)
            for name in ("audio_share", "cost_share", "wall_share", "symptom_share"):
                inside = getattr(item.impact, name)
                outside = getattr(complement, name)
                assert inside is not None and outside is not None
                assert inside + outside == pytest.approx(1.0)
        else:
            assert item.impact.audio_s is None
            assert item.impact.cost is None
            assert item.impact.wall_s is None
            assert item.impact.audio_share is None
            assert item.impact.cost_share is None
            assert item.impact.wall_share is None


def test_repeated_searches_are_identical_field_by_field() -> None:
    """Repeat seeded bootstrapping and compare each result and overlap field."""
    frame = _planted_frame()
    config = StatsConfig(bootstrap=40, seed=7)
    first = search_slices(frame, constraints=_constraints(), config=config)
    second = search_slices(frame, constraints=_constraints(), config=config)
    assert first.n_tried == second.n_tried
    assert first.n_rows == second.n_rows
    assert len(first.slices) == len(second.slices) > 0
    for left, right in zip(first.slices, second.slices, strict=True):
        assert left.slice == right.slice
        assert left.source == right.source
        assert left.stats == right.stats
        assert left.impact == right.impact
    np.testing.assert_array_equal(first.overlaps.jaccard, second.overlaps.jaccard)
    np.testing.assert_array_equal(first.overlaps.containment, second.overlaps.containment)
    np.testing.assert_array_equal(first.overlaps.shared_symptom, second.overlaps.shared_symptom)


def test_bootstrap_runs_only_after_screening(monkeypatch: pytest.MonkeyPatch) -> None:
    """Screen every distinct candidate without bootstrapping, then bootstrap kept slices.

    Args:
        monkeypatch: Pytest fixture used to observe statistics calls.
    """
    frame = _planted_frame()
    calls: list[int] = []

    def spy(frame: Frame, mask: NDArray[np.bool_], config: StatsConfig) -> SliceStats:
        """Record bootstrap settings while preserving the real computation.

        Args:
            frame: Observations being evaluated.
            mask: Slice membership.
            config: Bootstrap configuration.

        Returns:
            Statistics from the underlying implementation.
        """
        calls.append(config.bootstrap)
        return slice_stats(frame, mask, config)

    monkeypatch.setattr(search_module, "slice_stats", spy)
    result = search_slices(frame, constraints=_constraints(), config=StatsConfig(bootstrap=17))
    assert calls.count(0) == result.n_tried
    assert calls.count(17) == len(result.slices)
    assert calls == [0] * result.n_tried + [17] * len(result.slices)
