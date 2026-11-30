"""Tests for paribus.settings.app: each layer overrides the one before, bad input fails."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from paribus.settings.app import AppSettings, load_settings

REPO_CONFIG = Path(__file__).parents[4] / "config"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the PARIBUS_* variables a developer or CI may have set."""
    for name in ("PARIBUS_ENV", "PARIBUS_CONFIG_DIR", "PARIBUS_CACHE_DIR"):
        monkeypatch.delenv(name, raising=False)


def _write(folder: Path, name: str, text: str) -> None:
    """Write one YAML layer into `folder`."""
    (folder / name).write_text(text, encoding="utf-8")


def test_defaults_when_no_files_exist(tmp_path: Path) -> None:
    """Without config files and variables, the code defaults apply."""
    settings = load_settings(tmp_path)

    assert settings.env == "dev"
    assert settings.cache_dir == Path.home() / ".cache" / "paribus"


def test_each_layer_overrides_the_one_before(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """base.yaml < <env>.yaml < PARIBUS_* variable."""
    _write(tmp_path, "base.yaml", "cache_dir: /from/base\n")
    assert load_settings(tmp_path).cache_dir == Path("/from/base")

    _write(tmp_path, "ci.yaml", "cache_dir: /from/ci\n")
    monkeypatch.setenv("PARIBUS_ENV", "ci")
    settings = load_settings(tmp_path)
    assert (settings.env, settings.cache_dir) == ("ci", Path("/from/ci"))

    monkeypatch.setenv("PARIBUS_CACHE_DIR", "/from/variable")
    assert load_settings(tmp_path).cache_dir == Path("/from/variable")


def test_only_the_chosen_envs_file_is_read(tmp_path: Path) -> None:
    """live.yaml does not apply in dev."""
    _write(tmp_path, "live.yaml", "cache_dir: /from/live\n")

    assert load_settings(tmp_path).cache_dir != Path("/from/live")


def test_config_dir_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """$PARIBUS_CONFIG_DIR is used when no folder is passed."""
    _write(tmp_path, "base.yaml", "cache_dir: /from/variable/dir\n")
    monkeypatch.setenv("PARIBUS_CONFIG_DIR", str(tmp_path))

    assert load_settings().cache_dir == Path("/from/variable/dir")


def test_home_is_expanded(tmp_path: Path) -> None:
    """`~` in a YAML path means the user's home."""
    _write(tmp_path, "base.yaml", "cache_dir: ~/somewhere\n")

    assert load_settings(tmp_path).cache_dir == Path.home() / "somewhere"


def test_an_empty_file_is_an_empty_layer(tmp_path: Path) -> None:
    """A file with only comments changes nothing."""
    _write(tmp_path, "base.yaml", "# nothing yet\n")

    assert load_settings(tmp_path) == AppSettings()


def test_an_unknown_key_is_an_error(tmp_path: Path) -> None:
    """A typo in YAML fails instead of being ignored."""
    _write(tmp_path, "base.yaml", "cache_dri: /typo\n")

    with pytest.raises(ValidationError, match="cache_dri"):
        load_settings(tmp_path)


def test_an_unknown_env_is_an_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """PARIBUS_ENV=prod is refused before any file is read."""
    monkeypatch.setenv("PARIBUS_ENV", "prod")

    with pytest.raises(ValueError, match="PARIBUS_ENV must be one of dev, ci, live"):
        load_settings(tmp_path)


@pytest.mark.parametrize(
    ("text", "message"),
    [("- a list\n", "must be a mapping"), ("env: live\n", "chosen by \\$PARIBUS_ENV")],
)
def test_a_malformed_layer_is_an_error(tmp_path: Path, text: str, message: str) -> None:
    """A layer must be a mapping and must not choose the environment itself."""
    _write(tmp_path, "base.yaml", text)

    with pytest.raises(ValueError, match=message):
        load_settings(tmp_path)


@pytest.mark.parametrize("env", ["dev", "ci", "live"])
def test_the_repositorys_config_files_load(monkeypatch: pytest.MonkeyPatch, env: str) -> None:
    """The committed config/ files are valid in every environment."""
    monkeypatch.setenv("PARIBUS_ENV", env)

    assert load_settings(REPO_CONFIG).env == env
