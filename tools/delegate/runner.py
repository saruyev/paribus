"""Run a spec through the chain of backends in one shared worktree.

The first backend that finishes ends the run. A backend that dies on quota, auth or a timeout
leaves its partial work in the worktree and the next one is told to continue from it. The
guards run after every attempt, and a broken rule stops the chain so nobody builds on tainted
work.
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from tools.delegate import guards
from tools.delegate.backends import Backend, Completed, Invocation, Outcome, build_env, classify
from tools.delegate.guards import Snapshot
from tools.delegate.limits import Limits, load_limits
from tools.delegate.report import Attempt, RunReport, render
from tools.delegate.spec import Spec
from tools.delegate.verify import render_results, run_commands

DEFAULT_ROOT = Path.home() / ".cache" / "paribus" / "delegate"
ACCEPTANCE_NOTE = """\

# Acceptance commands (from the spec's front matter)

Run these from the repository root and make them pass before you stop:

{commands}
"""
CONTINUE_NOTE = """\

# Continuation

An earlier agent already worked on this task in this working tree and stopped early
({reasons}). Run `git status` and `git diff` first, keep what is correct, and finish the rest.
Do not start over and do not revert files you did not write.
"""


@dataclass(frozen=True)
class RunConfig:
    """Settings of one run.

    Attributes:
        root: Folder holding one subfolder per task (worktree, logs, patch, report).
        timeout_s: Wall-clock limit per attempt; most CLIs have no timeout of their own.
        verify_timeout_s: Limit for each setup and acceptance command.
        limits: Quota and auth wording.
        rev: Commit-ish the worktree starts from, HEAD by default.
    """

    root: Path = DEFAULT_ROOT
    timeout_s: int = 1800
    verify_timeout_s: int = 1800
    limits: Limits = field(default_factory=load_limits)
    rev: str = "HEAD"


def execute(backend: Backend, inv: Invocation, timeout_s: int) -> Completed:
    """Run an invocation with a filtered environment and a time limit.

    Args:
        backend: Backend whose environment keys are allowed.
        inv: What to run.
        timeout_s: Seconds before the process is killed.

    Returns:
        The captured result; a missing binary is reported as exit code 127.
    """
    try:
        done = subprocess.run(
            inv.argv,
            cwd=inv.cwd,
            env=build_env(backend),
            input=inv.stdin,
            stdin=None if inv.stdin is not None else subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return Completed(None, _text(exc.stdout), _text(exc.stderr), timed_out=True)
    except FileNotFoundError as exc:
        return Completed(127, "", f"binary not found: {exc.filename}")
    return Completed(done.returncode, done.stdout, done.stderr)


def _text(value: str | bytes | None) -> str:
    """Normalise partial output captured on a timeout to text."""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value or ""


def prompt_for(spec: Spec, earlier: list[Attempt]) -> str:
    """Build the prompt for the next attempt.

    The agent only gets the body, never the front matter, so the acceptance commands that the
    body does not already quote are appended, as they will be run after the agent stops.

    Args:
        spec: The task.
        earlier: Attempts that already failed.

    Returns:
        The spec body, the missing acceptance commands, and a continuation note when someone
        already worked on it.
    """
    prompt = spec.body
    missing = [c for c in spec.acceptance if c not in spec.body]
    if missing:
        prompt += ACCEPTANCE_NOTE.format(commands="\n".join(f"    {c}" for c in missing))
    if earlier:
        reasons = ", ".join(f"{a.backend}: {a.outcome}" for a in earlier)
        prompt += CONTINUE_NOTE.format(reasons=reasons)
    return prompt


def _save_log(folder: Path, backend: Backend, prompt: str, done: Completed) -> Path:
    """Write the raw output of an attempt, without the (long) prompt, and return the path."""
    log = folder / f"{backend.name}.log"
    text = f"exit_code: {done.exit_code}\ntimed_out: {done.timed_out}\n"
    text += f"--- stdout ---\n{done.stdout}\n--- stderr ---\n{done.stderr}\n"
    log.write_text(text.replace(prompt, "<prompt>"), encoding="utf-8")
    return log


def _attempt(prompt: str, backend: Backend, worktree: Path, ctx: tuple[RunConfig, Path]) -> Attempt:
    """Run one backend with `prompt` against the worktree and record the result."""
    config, folder = ctx
    inv = backend.build(prompt, worktree)
    started = time.monotonic()
    done = execute(backend, inv, config.timeout_s)
    seconds = time.monotonic() - started
    outcome, parsed = classify(backend, done, config.limits)
    log = _save_log(folder, backend, prompt, done)
    return Attempt(backend.name, outcome, seconds, parsed.cost_usd, parsed.answer, log)


def _run_backends(
    spec: Spec, backends: list[Backend], report: RunReport, ctx: tuple[RunConfig, Path, Snapshot]
) -> None:
    """Try the backends in order, filling the report, until one finishes or a rule breaks."""
    config, folder, snap = ctx
    for backend in backends:
        prompt = prompt_for(spec, report.attempts)
        attempt = _attempt(prompt, backend, report.worktree, (config, folder))
        report.attempts.append(attempt)
        report.violations = guards.check(report.worktree, snap, spec)
        if attempt.outcome is Outcome.OK or report.violations:
            break


def _verify(spec: Spec, report: RunReport, config: RunConfig, folder: Path) -> None:
    """Run the acceptance commands once, after a backend finished without breaking a rule."""
    if report.finished_by is None:
        return
    report.acceptance = run_commands(spec.acceptance, report.worktree, config.verify_timeout_s)
    (folder / "acceptance.log").write_text(render_results(report.acceptance), encoding="utf-8")


def run_chain(spec: Spec, repo: Path, backends: list[Backend], config: RunConfig) -> RunReport:
    """Run the spec until a backend finishes, one is stopped by a rule, or all are exhausted.

    The spec's setup commands run first and stop the run when one fails. After a backend
    finished, the runner runs the acceptance commands itself and records the real results.

    Args:
        spec: The task.
        repo: Repository to branch the worktree from.
        backends: Backends in the order to try.
        config: Time limit, limits file and output folder.

    Returns:
        The report; it is also written to `<root>/<task_id>/report.md`.
    """
    folder = config.root / spec.task_id
    folder.mkdir(parents=True, exist_ok=False)
    worktree = folder / "worktree"
    snap = guards.create_worktree(repo, worktree, config.rev)
    report = RunReport(spec.task_id, worktree)
    report.setup = run_commands(spec.setup, worktree, config.verify_timeout_s, stop_on_failure=True)
    if report.setup:
        (folder / "setup.log").write_text(render_results(report.setup), encoding="utf-8")
    if not report.setup_failed:
        _run_backends(spec, backends, report, (config, folder, snap))
    patch = folder / "changes.patch"
    report.patch = patch if guards.write_patch(worktree, patch) else None
    _verify(spec, report, config, folder)
    (folder / "report.md").write_text(render(report), encoding="utf-8")
    return report
