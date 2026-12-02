"""Turn the attempts of a delegated run into a short Markdown report for the reviewing thread."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from tools.delegate.backends import Outcome
from tools.delegate.guards import Violation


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
    """

    task_id: str
    worktree: Path
    attempts: list[Attempt] = field(default_factory=list)
    violations: list[Violation] = field(default_factory=list)
    patch: Path | None = None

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
    if report.violations:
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
    lines += ["", f"Worktree: `{report.worktree}`"]
    lines.append(f"Patch: `{report.patch}`" if report.patch else "Patch: none (no changes)")
    return "\n".join(lines) + "\n"
