"""Tests for importing plugins: found next to the config, missing, broken inside."""

import re
import sys
from pathlib import Path

import pytest

from paribus.engine.plugins import PLUGIN_MODULE, import_plugins


def _plugin(folder: Path, name: str, body: str) -> None:
    """Write a plugin module `name` with `body` into `folder`."""
    (folder / f"{name}.py").write_text(body, encoding="utf-8")


def test_plugin_next_to_config_is_imported(tmp_path: Path) -> None:
    """A module in the config's folder imports, and its side effects happen."""
    _plugin(tmp_path, "t4c_plugin_found", "LOADED = True\n")
    try:
        import_plugins(["t4c_plugin_found"], tmp_path)
        assert sys.modules["t4c_plugin_found"].LOADED
    finally:
        sys.modules.pop("t4c_plugin_found", None)


def test_folder_leaves_sys_path(tmp_path: Path) -> None:
    """The folder is on sys.path only while plugins import, even when one fails."""
    with pytest.raises(ImportError):
        import_plugins(["t4c_no_such_plugin"], tmp_path)
    assert str(tmp_path) not in sys.path


def test_missing_plugin_names_the_folder(tmp_path: Path) -> None:
    """A plugin that is nowhere says where it was looked for."""
    with pytest.raises(ImportError, match=r"plugin 't4c_no_such_plugin' not found"):
        import_plugins(["t4c_no_such_plugin"], tmp_path)


def test_missing_import_inside_plugin_is_raised_as_is(tmp_path: Path) -> None:
    """A plugin that exists but imports a missing library reports that library."""
    _plugin(tmp_path, "t4c_plugin_broken", "import t4c_missing_dependency\n")
    with pytest.raises(ModuleNotFoundError) as raised:
        import_plugins(["t4c_plugin_broken"], tmp_path)
    assert raised.value.name == "t4c_missing_dependency"


@pytest.mark.parametrize(("name", "valid"), [("my_asr", True), ("pkg.mod", True), ("1x", False)])
def test_module_pattern(name: str, valid: bool) -> None:
    """Dotted module names match; names Python could not import do not."""
    assert bool(re.match(PLUGIN_MODULE, name)) is valid
