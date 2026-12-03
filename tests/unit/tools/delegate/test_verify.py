"""Tests for `tools.delegate.verify`: exit codes, timeouts, stop-on-failure and the output tail."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.delegate.verify import (
    TAIL_LINES,
    render_results,
    run_command,
    run_commands,
)


def test_pass_fail_and_missing_binary(tmp_path: Path) -> None:
    """Exit codes are reported as they are; an unknown binary is 127, not an exception."""
    assert run_command("true", tmp_path, 10).passed
    failed = run_command("false", tmp_path, 10)
    assert failed.exit_code == 1 and not failed.passed
    gone = run_command("no-such-binary-xyz --flag", tmp_path, 10)
    assert gone.exit_code == 127 and "cannot run" in gone.tail
    assert run_command("echo 'unterminated", tmp_path, 10).exit_code == 127


def test_timeout_kills_the_command(tmp_path: Path) -> None:
    """A command over the limit is a failure with no exit code."""
    result = run_command("sleep 5", tmp_path, 1)
    assert result.timed_out and result.exit_code is None and not result.passed


def test_no_shell_and_runs_in_cwd(tmp_path: Path) -> None:
    """Shell syntax is not interpreted, and the command runs in the given folder."""
    (tmp_path / "marker.txt").write_text("x")
    assert "marker.txt" in run_command("ls", tmp_path, 10).tail
    literal = run_command("echo a && echo b", tmp_path, 10)
    assert literal.tail == "a && echo b"


def test_tail_keeps_the_last_lines_of_both_streams(tmp_path: Path) -> None:
    """Long output is cut to the end, where the failure summary is."""
    lines = TAIL_LINES + 10
    result = run_command(f'python3 -c "[print(i) for i in range({lines})]"', tmp_path, 10)
    assert result.tail.splitlines() == [str(i) for i in range(10, lines)]
    err = run_command("python3 -c \"import sys; sys.stderr.write('boom')\"", tmp_path, 10)
    assert err.tail == "boom"


def test_secrets_are_not_passed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the base keys reach a command, never an API key from the environment."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    result = run_command(
        "python3 -c \"import os; print(os.environ.get('ANTHROPIC_API_KEY'))\"", tmp_path, 10
    )
    assert result.tail == "None"


def test_stop_on_failure_and_render(tmp_path: Path) -> None:
    """Setup stops at the first failure, acceptance runs everything; the log lists both."""
    commands = ["true", "false", "true"]
    assert len(run_commands(commands, tmp_path, 10, stop_on_failure=True)) == 2
    everything = run_commands(commands, tmp_path, 10)
    assert [r.passed for r in everything] == [True, False, True]
    text = render_results(everything)
    assert "$ false\nexit: 1" in text
