"""Tests for paribus.engine.features.runner: config, unique names, rows merged per channel."""

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from paribus.components import tagger as tagger_module
from paribus.components import vad as vad_module
from paribus.components.tagger import TaggerConfig, register_tagger
from paribus.components.vad import Span, VadConfig, register_vad
from paribus.engine import features as features_module
from paribus.engine.audio import AudioData
from paribus.engine.features import (
    Components,
    FeatureRow,
    FeatureSpec,
    PackConfig,
    RecordContext,
    register_pack,
)
from paribus.engine.features.runner import (
    FeatureRunner,
    FeaturesConfig,
    load_features_config,
    merge_rows,
)
from paribus.engine.types import SampleRecord
from paribus.store.feature_cache import FeatureCache

# Writes a file at the path with one silent track per entry, of that many channels.
type TrackWriter = Callable[[Path, list[int]], Path]

# Every VAD run, so a test can count them.
_VAD_RUNS: list[str] = []


class _CountingVadConfig(VadConfig):
    """Settings of a fake VAD that counts its runs."""

    type: Literal["counting"] = "counting"


class _CountingVad:
    """A fake VAD: no speech anywhere; notes each run."""

    def __init__(self, config: _CountingVadConfig) -> None:
        """Nothing to load."""

    def speech(self, audio: AudioData) -> list[list[Span]]:
        """Return no speech on every channel and note the run."""
        _VAD_RUNS.append("vad")
        return [[] for _ in audio.samples]


class _NoTaggerConfig(TaggerConfig):
    """Settings of a tagger nobody builds."""

    type: Literal["none"] = "none"


class _SpeechCountConfig(PackConfig):
    """Settings of a fake pack that reports the span count under a configurable name."""

    type: Literal["spans"] = "spans"
    feature: str = "spans"
    mixed: bool = False


class _SpeechCountPack:
    """A fake pack: the VAD span count per channel, or one mixed row."""

    def __init__(self, config: _SpeechCountConfig) -> None:
        """Keep the config."""
        self.config = config

    @property
    def name(self) -> str:
        """Return the configured feature name, so two packs have two names."""
        return self.config.feature

    @property
    def specs(self) -> Sequence[FeatureSpec]:
        """Declare the one feature."""
        return [FeatureSpec(name=self.config.feature, kind="int", means="VAD spans.")]

    def compute(self, context: RecordContext) -> list[FeatureRow]:
        """Return the span count of every channel, or of all channels on one mixed row."""
        speech = context.speech()
        if self.config.mixed:
            total = sum(len(spans) for spans in speech)
            return [FeatureRow(context.record.id, None, {self.config.feature: total})]
        return [
            FeatureRow(context.record.id, channel, {self.config.feature: len(spans)})
            for channel, spans in enumerate(speech)
        ]


class _PairConfig(PackConfig):
    """Settings of a fake pack with two features."""

    type: Literal["pair"] = "pair"


class _PairPack:
    """A fake pack of two features, `low` and `high`, on every channel."""

    def __init__(self, config: _PairConfig) -> None:
        """Keep the config."""
        self.config = config

    @property
    def name(self) -> str:
        """Return the pack's label."""
        return self.config.label

    @property
    def specs(self) -> Sequence[FeatureSpec]:
        """Declare the two features."""
        return [
            FeatureSpec(name="low", kind="int", means="Always 1."),
            FeatureSpec(name="high", kind="int", means="Always 2."),
        ]

    def compute(self, context: RecordContext) -> list[FeatureRow]:
        """Return both values for every channel."""
        return [
            FeatureRow(context.record.id, channel, {"low": 1, "high": 2})
            for channel, _ in enumerate(context.speech())
        ]


@pytest.fixture(autouse=True)
def _fakes() -> Iterator[None]:
    """Register the fake VAD, tagger and pack for one test."""
    _VAD_RUNS.clear()
    with (
        vad_module.VADS.restored(),
        tagger_module.TAGGERS.restored(),
        features_module.PACKS.restored(),
    ):
        register_vad("counting", _CountingVadConfig, _CountingVad)
        register_tagger("none", _NoTaggerConfig, lambda config: pytest.fail("tagger built"))
        register_pack("spans", _SpeechCountConfig, _SpeechCountPack)
        register_pack("pair", _PairConfig, _PairPack)
        yield


def _config(*packs: dict[str, object]) -> FeaturesConfig:
    """Return a config with the fake components and the given packs."""
    return FeaturesConfig(vad={"type": "counting"}, tagger={"type": "none"}, packs=list(packs))


def test_a_config_is_read_from_yaml_and_needs_a_pack(tmp_path: Path) -> None:
    """The file is validated; a config with no pack is refused."""
    path = tmp_path / "f.yaml"
    path.write_text("vad: {type: counting}\ntagger: {type: none}\npacks: [{type: spans}]\n")
    assert load_features_config(path).packs == [{"type": "spans"}]
    with pytest.raises(ValidationError, match="packs"):
        FeaturesConfig(vad={}, tagger={}, packs=[])


def test_two_packs_cannot_declare_one_feature() -> None:
    """A feature name names one value: a second pack declaring it is refused, both named."""
    config = _config({"type": "spans"}, {"type": "spans"})
    components = Components(config.vad, config.tagger)
    with pytest.raises(ValueError, match="'spans' is declared by both 'spans' and 'spans'"):
        FeatureRunner.from_config(config, components)


def test_packs_share_one_context_and_rows_merge_per_channel(
    tmp_path: Path, write_tracks: TrackWriter
) -> None:
    """Two packs run the VAD once; their rows about one channel become one row."""
    path = write_tracks(tmp_path / "a.mkv", [2])
    config = _config(
        {"type": "spans"},
        {"type": "spans", "feature": "spans_too"},
        {"type": "spans", "feature": "spans_all", "mixed": True},
    )
    runner = FeatureRunner.from_config(config, Components(config.vad, config.tagger))
    with FeatureCache(tmp_path / "cache.sqlite") as cache:
        rows = runner.compute(SampleRecord(id="a", audio=path), cache)

    assert [spec.name for spec in runner.specs] == ["spans", "spans_too", "spans_all"]
    assert _VAD_RUNS == ["vad"]
    assert [(row.channel, dict(row.values)) for row in rows] == [
        (0, {"spans": 0, "spans_too": 0}),
        (1, {"spans": 0, "spans_too": 0}),
        (None, {"spans_all": 0}),
    ]


def test_merge_rows_orders_by_record_then_channel_mixed_last() -> None:
    """Rows come back sorted, the mixed row of a record after its channels."""
    rows = merge_rows(
        [
            FeatureRow("b", 0, {"x": 1}),
            FeatureRow("a", None, {"y": 2}),
            FeatureRow("a", 1, {"x": 3}),
            FeatureRow("a", 1, {"z": 4}),
        ]
    )
    assert [(row.record_id, row.channel, dict(row.values)) for row in rows] == [
        ("a", 1, {"x": 3, "z": 4}),
        ("a", None, {"y": 2}),
        ("b", 0, {"x": 1}),
    ]


def test_keep_computes_only_the_listed_features_of_a_named_pack(
    tmp_path: Path, write_tracks: TrackWriter
) -> None:
    """The other features of that pack are out of specs and rows; other packs are untouched."""
    path = write_tracks(tmp_path / "a.mkv", [1])
    config = FeaturesConfig(
        vad={"type": "counting"},
        tagger={"type": "none"},
        packs=[{"type": "pair"}, {"type": "spans"}],
        keep={"pair": ["high"]},
    )
    runner = FeatureRunner.from_config(config, Components(config.vad, config.tagger))
    with FeatureCache(tmp_path / "cache.sqlite") as cache:
        (row,) = runner.compute(SampleRecord(id="a", audio=path), cache)

    assert [spec.name for spec in runner.specs] == ["high", "spans"]
    assert dict(row.values) == {"high": 2, "spans": 0}


@pytest.mark.parametrize(
    ("keep", "message"),
    [({"nope": ["low"]}, "pack 'nope'"), ({"pair": ["middle"]}, "no feature 'middle'")],
)
def test_keep_naming_something_that_does_not_exist_is_an_error(
    keep: dict[str, list[str]], message: str
) -> None:
    """A typo in the short list must not silently keep or drop the wrong features."""
    config = FeaturesConfig(
        vad={"type": "counting"}, tagger={"type": "none"}, packs=[{"type": "pair"}], keep=keep
    )

    with pytest.raises(ValueError, match=message):
        FeatureRunner.from_config(config, Components(config.vad, config.tagger))
