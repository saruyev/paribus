"""Turn the attempts of a delegated run into a short Markdown report for the reviewing thread."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from tools.delegate.backends import Outcome
from tools.delegate.guards import Violation
from tools.delegate.verify import CommandResult


@dataclass(frozen=True)
class Attempt:
    """One backend's try.

    Attributes:
        backend: Backend name.
        outcome: How it ended.
        seconds: Wall time.
        cost_usd: Cost if the CLI reports one.
        answer: The agent's final message, possibly empty.
        log: Where the raw stdout and stderr were saved.
    """

    backend: str
    outcome: Outcome
    seconds: float
    cost_usd: float | None
    answer: str
    log: Path


@dataclass
class RunReport:
    """The whole run.

    Attributes:
        task_id: The spec's id.
        worktree: The worktree the agents worked in.
        attempts: Attempts in order.
        violations: Rules broken by the end of the run.
        patch: Patch file, or None when nothing changed.
        setup: Results of the spec's setup commands; empty when it has none.
        acceptance: Results of the acceptance commands the runner ran after a backend finished;
            empty when no backend finished, so "not run" and "passed" are never confused.
    """

    task_id: str
    worktree: Path
    attempts: list[Attempt] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)
    patch: Path | None = None
    setup: list[CommandResult] = field(default_factory=list)
    acceptance: list[CommandResult] = field(default_factory=list)

    @property
    def setup_failed(self) -> bool:
        """Whether a setup command failed, so no backend was started."""
        return any(not r.passed for r in self.setup)

    @property
    def finished_by(self) -> str | None:
        """Name of the backend that finished the task, if any did, and no rule was broken."""
        done = [a.backend for a in self.attempts if a.outcome is Outcome.OK]
        return done[-1] if done and not self.violations else None


def render(report: RunReport) -> str:
    """Render the report as Markdown.

    Args:
        report: A finished run.

    Returns:
        Markdown text: verdict, attempts table, violations, and where the patch is.
    """
    if report.setup_failed:
        verdict = "setup failed: no backend was started"
    elif report.violations:
        verdict = "RED: rules were broken, do not apply the patch"
    elif report.finished_by:
        verdict = f"finished by {report.finished_by}"
    else:
        verdict = "no backend finished: the Claude thread writes the rest"
    lines = [f"# Delegated run `{report.task_id}`", "", f"Verdict: **{verdict}**", ""]
    lines += ["| backend | outcome | seconds | cost $ | log |", "|---|---|---|---|---|"]
    for a in report.attempts:
        cost = "" if a.cost_usd is None else f"{a.cost_usd:.3f}"
        lines.append(f"| {a.backend} | {a.outcome} | {a.seconds:.0f} | {cost} | {a.log} |")
    lines += [f"- {v.kind}: {v.detail}" for v in report.violations]
    lines += _command_table("Setup", report.setup)
    lines += _command_table("Acceptance (run by the runner)", report.acceptance)
    lines += ["", f"Worktree: `{report.worktree}`"]
    lines.append(f"Patch: `{report.patch}`" if report.patch else "Patch: none (no changes)")
    return "\n".join(lines) + "\n"


def _command_table(title: str, results: list[CommandResult]) -> list[str]:
    """Render command results as a small table, or nothing when no command ran."""
    if not results:
        return []
    lines = ["", f"{title}:", "", "| command | result |", "|---|---|"]
    for r in results:
        result = "timeout" if r.timed_out else ("ok" if r.passed else f"exit {r.exit_code}")
        lines.append(f"| `{r.command}` | {result} |")
    return lines
