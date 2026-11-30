"""Tests for .claude/hooks/bash_guard.py, the PreToolUse guard for Bash commands."""

import importlib.util
import io
import json
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).parents[3] / ".claude" / "hooks" / "bash_guard.py"


def _load() -> ModuleType:
    """Import the hook script, which lives outside any package.

    Returns:
        The loaded module.
    """
    spec = importlib.util.spec_from_file_location("bash_guard", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


guard = _load()


@pytest.mark.parametrize(
    "command",
    [
        "git push origin main",
        "git push origin HEAD:main",
        "git push --force origin feat/x",
        "git push -f origin feat/x",
        "git commit --no-verify -m wip",
        "git commit -m 'fix'",
        "git add . && git commit -m x",
        "pip install numpy",
        "pip3 install -r req.txt",
        "rm -rf ~",
        "rm -rf ~/.cache/paribus/",
        "rm -r -f $HOME",
        "rm --recursive /",
        "cd /tmp; rm -Rf '~/.cache/paribus'",
        "security find-generic-password -s anthropic-agent-lab -w",
    ],
)
def test_blocks(command: str) -> None:
    """Commands that break a rule get a reason."""
    assert guard.check(command) is not None


@pytest.mark.parametrize(
    "command",
    [
        "git push -u origin chore/claude-code-setup",
        "git push origin fix/main-loop",
        "git push --force-with-lease origin feat/x",
        "uv run git commit -m 'docs: x'",
        "git log --oneline main",
        "uv add numpy",
        "uv pip list",
        "rm -rf ~/.cache/paribus/bench/old-run",
        "rm -rf build",
        "rm ~/notes.txt",
        "make test",
    ],
)
def test_allows(command: str) -> None:
    """Ordinary commands pass."""
    assert guard.check(command) is None


def test_main_blocks_with_exit_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A blocked command exits 2 and explains itself on stderr."""
    event = {"tool_name": "Bash", "tool_input": {"command": "pip install x"}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
    assert guard.main() == 2
    assert "uv add" in capsys.readouterr().err


def test_main_allows_with_exit_0(monkeypatch: pytest.MonkeyPatch) -> None:
    """An allowed command exits 0."""
    event = {"tool_name": "Bash", "tool_input": {"command": "make lint"}}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
    assert guard.main() == 0
