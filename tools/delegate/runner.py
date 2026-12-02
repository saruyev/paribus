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
from tools.delegate.limits import Limits, load_limits
from tools.delegate.report import Attempt, RunReport, render
from tools.delegate.spec import Spec

DEFAULT_ROOT = Path.home() / ".cache" / "paribus" / "delegate"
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
        limits: Quota and auth wording.
    """

    root: Path = DEFAULT_ROOT
    timeout_s: int = 1800
    limits: Limits = field(default_factory=load_limits)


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

    Args:
        spec: The task.
        earlier: Attempts that already failed.

    Returns:
        The spec body, with a continuation note when someone already worked on it.
    """
    if not earlier:
        return spec.body
    reasons = ", ".join(f"{a.backend}: {a.outcome}" for a in earlier)
    return spec.body + CONTINUE_NOTE.format(reasons=reasons)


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


def run_chain(spec: Spec, repo: Path, backends: list[Backend], config: RunConfig) -> RunReport:
    """Run the spec until a backend finishes, one is stopped by a rule, or all are exhausted.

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
    snap = guards.create_worktree(repo, worktree)
    report = RunReport(spec.task_id, worktree)
    for backend in backends:
        prompt = prompt_for(spec, report.attempts)
        attempt = _attempt(prompt, backend, worktree, (config, folder))
        report.attempts.append(attempt)
        report.violations = guards.check(worktree, snap, spec)
        if attempt.outcome is Outcome.OK or report.violations:
            break
    patch = folder / "changes.patch"
    report.patch = patch if guards.write_patch(worktree, patch) else None
    (folder / "report.md").write_text(render(report), encoding="utf-8")
    return report
