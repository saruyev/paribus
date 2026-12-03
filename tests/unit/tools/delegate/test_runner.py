"""Tests for `tools.delegate.runner`: the chain, the hand-off note and the guards' veto."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from tests.unit.tools.delegate.conftest import scripted
from tools.delegate.backends import Invocation, Outcome
from tools.delegate.limits import load_limits
from tools.delegate.report import Attempt, render
from tools.delegate.runner import RunConfig, execute, prompt_for, run_chain
from tools.delegate.spec import Spec

OK_JSON = 'echo \'{"ok": true, "answer": "done"}\''
QUOTA = "echo 'HTTP 429 rate limit' >&2; exit 1"


def _config(tmp_path: Path, timeout_s: int = 30) -> RunConfig:
    """A config storing runs under `tmp_path`."""
    return RunConfig(root=tmp_path / "runs", timeout_s=timeout_s, limits=load_limits())


def test_quota_hands_over_partial_work(repo: Path, spec: Spec, tmp_path: Path) -> None:
    """The first backend dies on quota after writing; the second sees its file and finishes."""
    first = scripted("a", f"echo partial > out.txt; {QUOTA}")
    second = scripted("b", f'test -f out.txt && echo "$1" | grep -q Continuation && {OK_JSON}')
    report = run_chain(spec, repo, [first, second], _config(tmp_path))
    assert [a.outcome for a in report.attempts] == [Outcome.QUOTA, Outcome.OK]
    assert report.finished_by == "b"
    assert report.patch is not None
    assert "partial" in report.patch.read_text()


def test_first_success_stops_the_chain(repo: Path, spec: Spec, tmp_path: Path) -> None:
    """Once a backend is OK the later ones are never run."""
    ok = scripted("a", f"echo hi > out.txt; {OK_JSON}")
    never = scripted("b", "exit 1")
    report = run_chain(spec, repo, [ok, never], _config(tmp_path))
    assert [a.backend for a in report.attempts] == ["a"]
    assert (report.worktree.parent / "report.md").exists()


def test_violation_stops_the_chain_and_turns_report_red(
    repo: Path, spec: Spec, tmp_path: Path
) -> None:
    """A write outside allowed_paths ends the run even though the agent said it was done."""
    bad = scripted("a", f"echo x > keep.txt; {OK_JSON}")
    later = scripted("b", OK_JSON)
    report = run_chain(spec, repo, [bad, later], _config(tmp_path))
    assert len(report.attempts) == 1
    assert report.finished_by is None
    assert "RED" in render(report)


def test_timeout_and_missing_binary(tmp_path: Path) -> None:
    """A slow process is killed; an unknown binary is reported, not raised."""
    slow = scripted("a", "sleep 5")
    assert execute(slow, slow.build("p", tmp_path), 1).timed_out
    missing = scripted("m", "true")
    gone = execute(missing, Invocation(("no-such-binary-xyz",), tmp_path), 5)
    assert gone.exit_code == 127


def test_prompt_for_adds_note_only_after_failures(spec: Spec, tmp_path: Path) -> None:
    """The first prompt is the spec; later ones name who failed and why."""
    assert prompt_for(spec, []).startswith(spec.body)
    assert "Continuation" not in prompt_for(spec, [])
    failed = Attempt("a", Outcome.QUOTA, 1.0, None, "", tmp_path / "a.log")
    text = prompt_for(spec, [failed])
    assert text.startswith(spec.body)
    assert "a: quota" in text


def test_prompt_lists_acceptance_commands_the_body_lacks(spec: Spec) -> None:
    """The agent never sees the front matter, so missing commands are appended, quoted ones not."""
    assert "# Acceptance commands" in prompt_for(spec, [])
    assert "    true" in prompt_for(spec, [])
    quoted = replace(spec, body=spec.body + "\nRun `true` at the end.\n")
    assert "# Acceptance commands" not in prompt_for(quoted, [])


def test_acceptance_is_run_by_the_runner_after_success(
    repo: Path, spec: Spec, tmp_path: Path
) -> None:
    """A finished backend triggers the real acceptance run; results reach log and report."""
    ok = scripted("a", f"echo hi > out.txt; {OK_JSON}")
    spec = replace(spec, acceptance=("true", "false"))
    report = run_chain(spec, repo, [ok], _config(tmp_path))
    assert [r.passed for r in report.acceptance] == [True, False]
    assert report.finished_by == "a"
    folder = report.worktree.parent
    assert "$ false\nexit: 1" in (folder / "acceptance.log").read_text()
    assert "| `false` | exit 1 |" in (folder / "report.md").read_text()


def test_acceptance_is_not_run_when_nothing_finished_or_a_rule_broke(
    repo: Path, spec: Spec, tmp_path: Path
) -> None:
    """No finished backend, or a violation, leaves the acceptance list empty (not 'passed')."""
    failed = run_chain(spec, repo, [scripted("a", "exit 1")], _config(tmp_path / "x"))
    assert failed.acceptance == []
    bad = scripted("b", f"echo x > keep.txt; {OK_JSON}")
    broken = run_chain(spec, repo, [bad], _config(tmp_path / "y"))
    assert broken.acceptance == []


def test_setup_runs_first_and_a_failure_stops_the_run(
    repo: Path, spec: Spec, tmp_path: Path
) -> None:
    """Setup output exists before the backend starts; a failing setup means no attempts."""
    sees_setup = scripted("a", f"test -f out.txt && echo hi > out.txt; {OK_JSON}")
    good = replace(spec, setup=("touch out.txt",))
    report = run_chain(good, repo, [sees_setup], _config(tmp_path / "x"))
    assert report.finished_by == "a"
    bad = replace(spec, setup=("false", "touch out.txt"))
    report = run_chain(bad, repo, [sees_setup], _config(tmp_path / "y"))
    assert report.attempts == [] and report.setup_failed
    assert len(report.setup) == 1
    assert "setup failed" in render(report)
