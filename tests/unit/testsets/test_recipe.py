"""Tests for testsets.recipe: what a valid recipe looks like and which mistakes fail."""

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from testsets.recipe import (
    Bleed,
    Codec,
    Generate,
    Insert,
    Mix,
    Operation,
    Pad,
    Resample,
    load_observed,
    load_recipe,
    register_op,
)

_SPEECH = {"source": {"type": "folder", "root": "speech", "license": "CC-BY-4.0"}, "take": 5}
_BACKGROUNDS = {"music": {"source": {"type": "folder", "root": "music", "license": "CC-BY-3.0"}}}
_ENGLISH = {"source": {"type": "folder", "root": "en", "license": "CC-BY-4.0"}, "duration": [1, 6]}


def _recipe(tmp_path: Path, **overrides: Any) -> Path:
    """Write a small valid recipe, with top-level keys replaced by `overrides`."""
    recipe = {
        "name": "t0",
        "seed": 13,
        "speech": [_SPEECH],
        "backgrounds": _BACKGROUNDS,
        "conditions": [{"name": "clean"}],
        **overrides,
    }
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    return path


def _conditions(tmp_path: Path, *conditions: dict[str, Any]) -> Path:
    """A recipe with only the given conditions."""
    return _recipe(tmp_path, conditions=list(conditions))


def test_operations_parse_from_their_yaml_form(tmp_path: Path) -> None:
    """One-key mappings and bare shorthand values both become typed operations."""
    path = _conditions(
        tmp_path,
        {
            "name": "phone",
            "ops": [
                {"mix": {"background": "music", "snr_db": [0, 10]}},
                {"pad": {"before": 2, "fill": "floor"}},
                {"resample": 8000},
                {"codec": "pcm_mulaw"},
            ],
        },
    )

    (condition,) = load_recipe(path).conditions

    assert condition.ops == [
        Mix(background="music", snr_db=(0, 10)),
        Pad(before=2, fill="floor"),
        Resample(rate=8000),
        Codec(name="pcm_mulaw"),
    ]


def test_a_no_speech_condition_starts_with_generate(tmp_path: Path) -> None:
    """Clips without speech are generated from a fill, `count` of them."""
    path = _conditions(
        tmp_path,
        {"name": "only_music", "speech": "none", "count": 8, "ops": [{"generate": "music"}]},
    )

    with pytest.raises(ValidationError, match="seconds"):
        load_recipe(path)

    path = _conditions(
        tmp_path,
        {
            "name": "only_music",
            "speech": "none",
            "count": 8,
            "ops": [{"generate": {"fill": "music", "seconds": [5, 15]}}],
        },
    )
    (condition,) = load_recipe(path).conditions
    assert condition.ops == [Generate(fill="music", seconds=(5, 15))]


@pytest.mark.parametrize(
    ("condition", "message"),
    [
        ({"name": "x", "ops": [{"generate": {"fill": "zero", "seconds": 5}}]}, "only for"),
        ({"name": "x", "speech": "none", "count": 2, "ops": []}, "start with generate"),
        (
            {"name": "x", "speech": "none", "ops": [{"generate": {"fill": "zero", "seconds": 1}}]},
            "needs count",
        ),
        (
            {"name": "x", "ops": [{"mix": {"background": "rain", "snr_db": 0}}]},
            "unknown background 'rain'",
        ),
        ({"name": "x", "ops": [{"pad": {"fill": "rain"}}]}, "unknown background 'rain'"),
        ({"name": "x", "ops": [{"mix": {"background": "music", "snr": 0}}]}, "snr_db"),
        ({"name": "x", "ops": [{"reverb": {}}]}, "unknown operation 'reverb'"),
        ({"name": "x", "ops": [{"mix": {}, "pad": {}}]}, "one key"),
        ({"name": "x", "ops": [{"pad": 3}]}, "needs a mapping"),
        ({"name": "x", "ops": [{"gain": {"db": [3, -3]}}]}, "low end 3"),
        ({"name": "x", "ops": [{"codec": {"name": "pcm_mulaw", "bitrate": 8000}}]}, "opus only"),
        ({"name": "x y"}, "pattern"),
        ({"name": "x", "ops": [{"split": {"seconds": [1, 5], "overlap": 1}}]}, "overlap below"),
        (
            {"name": "x", "ops": [{"insert": {"pool": "french", "at": "start"}}]},
            "unknown insert pool 'french'",
        ),
        ({"name": "x", "ops": [{"insert": {"pool": "english", "at": "after"}}]}, "start"),
        ({"name": "x", "languages": []}, "at least 1"),
        (
            {
                "name": "x",
                "speech": "none",
                "count": 2,
                "languages": ["fr"],
                "ops": [{"generate": {"fill": "zero", "seconds": 1}}],
            },
            "needs speech: all",
        ),
    ],
)
def test_condition_mistakes_fail(tmp_path: Path, condition: dict[str, Any], message: str) -> None:
    """Each mistake fails at load time with a message that names it."""
    with pytest.raises(ValidationError, match=message):
        load_recipe(_recipe(tmp_path, inserts={"english": _ENGLISH}, conditions=[condition]))


def test_an_insert_condition_parses_with_its_pool_and_languages(tmp_path: Path) -> None:
    """English put into the middle of French and Spanish phrases, from the `english` pool."""
    condition = {
        "name": "switch_en_middle",
        "languages": ["fr", "es"],
        "ops": [{"insert": {"pool": "english", "at": "middle"}}],
    }

    recipe = load_recipe(_recipe(tmp_path, inserts={"english": _ENGLISH}, conditions=[condition]))

    (parsed,) = recipe.conditions
    assert parsed.languages == ["fr", "es"]
    assert parsed.ops == [Insert(pool="english", at="middle")]
    assert recipe.inserts["english"].duration == (1, 6)


def test_insert_pool_duration_must_be_ordered(tmp_path: Path) -> None:
    """The insert pool's duration filter is checked like the speech one."""
    english = {**_ENGLISH, "duration": [6, 1]}

    with pytest.raises(ValidationError, match="duration"):
        load_recipe(_recipe(tmp_path, inserts={"english": english}))


def test_condition_names_must_be_unique(tmp_path: Path) -> None:
    """Two conditions with one name would write to the same folder."""
    path = _conditions(tmp_path, {"name": "clean"}, {"name": "clean"})

    with pytest.raises(ValidationError, match="repeat: clean"):
        load_recipe(path)


def test_background_cannot_shadow_a_built_in_fill(tmp_path: Path) -> None:
    """A background called `zero` would make `fill: zero` ambiguous."""
    path = _recipe(tmp_path, backgrounds={"zero": _BACKGROUNDS["music"]})

    with pytest.raises(ValidationError, match="reserved"):
        load_recipe(path)


def test_background_license_filter_needs_both_settings(tmp_path: Path) -> None:
    """An allow-list without the column to check it against would filter nothing."""
    backgrounds = {"music": {**_BACKGROUNDS["music"], "licenses": ["CC-BY-3.0"]}}

    with pytest.raises(ValidationError, match="go together"):
        load_recipe(_recipe(tmp_path, backgrounds=backgrounds))


def test_background_max_seconds_must_be_positive(tmp_path: Path) -> None:
    """A window of 0 s would leave every background clip empty."""
    backgrounds = {"music": {**_BACKGROUNDS["music"], "max_seconds": 0}}

    with pytest.raises(ValidationError, match="max_seconds"):
        load_recipe(_recipe(tmp_path, backgrounds=backgrounds))


def test_source_configs_are_validated_like_build_source(tmp_path: Path) -> None:
    """A typo inside a source config fails when the recipe is loaded, not mid-build."""
    speech = {**_SPEECH, "source": {**_SPEECH["source"], "rooot": "x"}}

    with pytest.raises(ValidationError, match="rooot"):
        load_recipe(_recipe(tmp_path, speech=[speech]))


def test_duration_filter_must_be_ordered(tmp_path: Path) -> None:
    """A duration filter of [20, 3] would keep nothing."""
    with pytest.raises(ValidationError, match="duration"):
        load_recipe(_recipe(tmp_path, speech=[{**_SPEECH, "duration": [20, 3]}]))


def test_concat_settings_are_validated(tmp_path: Path) -> None:
    """A concat block with a reversed length range fails at load time."""
    speech = {**_SPEECH, "concat": {"seconds": [300, 30]}}

    with pytest.raises(ValidationError, match="low end 300"):
        load_recipe(_recipe(tmp_path, speech=[speech]))


def test_an_operation_name_cannot_be_registered_twice() -> None:
    """A plugin cannot silently replace a built-in operation or another plugin's."""
    with pytest.raises(ValueError, match="'mix' is already registered"):

        @register_op("mix")
        class _Mine(Operation):
            """Another `mix`."""


def test_plugins_next_to_the_recipe_register_their_operations(tmp_path: Path) -> None:
    """A module beside the recipe is imported first, so its operation can be used."""
    (tmp_path / "recipe_test_plugin.py").write_text(
        "from testsets import Operation, register_op\n"
        "\n"
        "@register_op('test_plugin_op')\n"
        "class Nothing(Operation):\n"
        "    level: float = 0.0\n",
        encoding="utf-8",
    )
    path = _recipe(
        tmp_path,
        plugins=["recipe_test_plugin"],
        conditions=[{"name": "x", "ops": [{"test_plugin_op": {"level": 2}}]}],
    )

    recipe = load_recipe(path)

    assert recipe.plugins == ["recipe_test_plugin"]
    assert type(recipe.conditions[0].ops[0]).__name__ == "Nothing"


def test_a_missing_plugin_names_itself(tmp_path: Path) -> None:
    """A typo in `plugins` says which module and where it was looked for."""
    path = _recipe(tmp_path, plugins=["no_such_plugin_here"])

    with pytest.raises(ImportError, match="'no_such_plugin_here' not found"):
        load_recipe(path)


def test_an_error_inside_a_plugin_is_not_hidden(tmp_path: Path) -> None:
    """A plugin that exists but imports something missing reports the real cause."""
    (tmp_path / "recipe_broken_plugin.py").write_text("import no_such_dependency\n")
    path = _recipe(tmp_path, plugins=["recipe_broken_plugin"])

    with pytest.raises(ModuleNotFoundError, match="no_such_dependency"):
        load_recipe(path)


def test_bleed_must_stay_below_the_channel_level() -> None:
    """A leak at 0 dB or louder is a mix, not bleed."""
    assert Bleed(db=(-30.0, -15.0)).db == (-30.0, -15.0)
    with pytest.raises(ValueError, match="below 0"):
        Bleed(db=(-10.0, 0.0))


def test_population_needs_a_share_on_every_speech_condition(tmp_path: Path) -> None:
    """A population recipe with a speech condition left without a share fails at load."""
    conditions = [{"name": "clean", "share": 1.0}, {"name": "quiet", "ops": [{"gain": -20}]}]

    with pytest.raises(ValidationError, match="needs a share on every speech condition"):
        load_recipe(_recipe(tmp_path, design="population", conditions=conditions))


def test_population_shares_add_up_to_one(tmp_path: Path) -> None:
    """Shares of 0.5 and 0.4 leave a tenth of the phrases nowhere, so the recipe fails."""
    conditions = [{"name": "clean", "share": 0.5}, {"name": "quiet", "share": 0.4}]

    with pytest.raises(ValidationError, match=r"add up to 0\.9, not 1"):
        load_recipe(_recipe(tmp_path, design="population", conditions=conditions))


def test_share_is_only_for_a_population(tmp_path: Path) -> None:
    """A share in a paired recipe would be silently ignored, so it is an error."""
    with pytest.raises(ValidationError, match="only for design: population"):
        load_recipe(_recipe(tmp_path, conditions=[{"name": "clean", "share": 1.0}]))


def test_a_condition_without_speech_takes_count_not_share(tmp_path: Path) -> None:
    """Clips made from nothing are counted, not a share of the phrases."""
    silence = {
        "name": "silence",
        "speech": "none",
        "count": 2,
        "share": 0.1,
        "ops": [{"generate": {"fill": "zero", "seconds": 1}}],
    }

    with pytest.raises(ValidationError, match="share divides phrases"):
        load_recipe(_recipe(tmp_path, design="population", conditions=[silence]))


def test_duplicates_cannot_split_or_make_clips(tmp_path: Path) -> None:
    """A copy is one clip of its original: `generate` or `split` in duplicates fails."""
    duplicates = {"share": 0.1, "ops": [{"split": {"seconds": 1}}]}

    with pytest.raises(ValidationError, match="not make or split"):
        load_recipe(_recipe(tmp_path, duplicates=duplicates))


def test_duplicates_backgrounds_must_exist(tmp_path: Path) -> None:
    """A duplicate mixed with an unknown background fails at load, like a condition."""
    duplicates = {"share": 0.1, "ops": [{"mix": {"background": "babble", "snr_db": 10}}]}

    with pytest.raises(ValidationError, match="duplicates uses unknown background 'babble'"):
        load_recipe(_recipe(tmp_path, duplicates=duplicates))


def _observed(tmp_path: Path, **overrides: Any) -> Path:
    """Write a small valid observed recipe, with top-level keys replaced by `overrides`."""
    recipe: dict[str, Any] = {
        "name": "prod",
        "design": "observed",
        "records": [{"source": {"type": "folder", "root": "prod", "license": "private"}}],
    }
    recipe.update(overrides)
    path = tmp_path / "observed.yaml"
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    return path


def test_an_observed_recipe_parses_with_link_as_the_default(tmp_path: Path) -> None:
    """Real recordings are large and private, so they stay where they are unless asked."""
    recipe = load_observed(_observed(tmp_path))
    assert recipe.audio == "link"
    assert recipe.records[0].limit is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"design": "paired"},
        {"records": []},
        {"audio": "move"},
        {"conditions": []},
        {"records": [{"source": {"type": "folder", "root": "x", "license": "p"}, "limit": 0}]},
    ],
    ids=["wrong-design", "no-records", "bad-audio", "unknown-key", "zero-limit"],
)
def test_observed_recipe_mistakes_fail(tmp_path: Path, overrides: dict[str, Any]) -> None:
    """A typo or a nonsense value fails instead of building a different set."""
    with pytest.raises(ValidationError):
        load_observed(_observed(tmp_path, **overrides))
