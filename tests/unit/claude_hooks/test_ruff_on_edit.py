"""Tests for .claude/hooks/ruff_on_edit.py, the PostToolUse ruff hook."""

import importlib.util
import io
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).parents[3] / ".claude" / "hooks" / "ruff_on_edit.py"


def _load() -> ModuleType:
    """Import the hook script, which lives outside any package.

    Returns:
        The loaded module.
    """
    spec = importlib.util.spec_from_file_location("ruff_on_edit", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hook = _load()


class FakeRuff:
    """Stands in for running ruff: records commands, fails the ones asked to."""

    def __init__(self, fail_on: str | None = None) -> None:
        """Set which ruff subcommand fails.

        Args:
            fail_on: "format" or "check" to fail that step, None to pass both.
        """
        self.fail_on = fail_on
        self.calls: list[list[str]] = []

    def __call__(self, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
        """Record the command and answer as ruff would.

        Args:
            args: The command line.

        Returns:
            A finished process, exit 1 with a report for the failing step.
        """
        self.calls.append(list(args))
        failed = self.fail_on is not None and self.fail_on in args
        return subprocess.CompletedProcess(args, int(failed), "E501 line too long" * failed, "")


def test_clean_file_runs_fix_format_check(tmp_path: Path) -> None:
    """A clean Python file is fixed, formatted and checked, and nothing is reported."""
    path = tmp_path / "a.py"
    path.write_text("x = 1\n")
    ruff = FakeRuff()
    assert hook.lint(path, ruff) is None
    assert [call[4] for call in ruff.calls] == ["check", "format", "check"]
    assert "--exit-zero" in ruff.calls[0]


def test_leftover_problems_are_reported(tmp_path: Path) -> None:
    """What `ruff check --fix` cannot fix comes back as the report."""
    path = tmp_path / "a.py"
    path.write_text("x = 1\n")
    assert hook.lint(path, FakeRuff(fail_on="check")) == "E501 line too long"


def test_format_failure_stops_before_final_check(tmp_path: Path) -> None:
    """A file ruff cannot parse is reported by the format pass, without a final check."""
    path = tmp_path / "a.py"
    path.write_text("def (:\n")
    ruff = FakeRuff(fail_on="format")
    assert hook.lint(path, ruff) is not None
    assert len(ruff.calls) == 2


@pytest.mark.parametrize("name", ["notes.md", "missing.py"])
def test_other_files_are_skipped(tmp_path: Path, name: str) -> None:
    """Non-Python files and files that do not exist are left alone."""
    (tmp_path / "notes.md").write_text("# hi\n")
    ruff = FakeRuff()
    assert hook.lint(tmp_path / name, ruff) is None
    assert ruff.calls == []


def test_main_without_file_path_exits_0(monkeypatch: pytest.MonkeyPatch) -> None:
    """An event with no file path does nothing."""
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"tool_input": {}})))
    assert hook.main() == 0
