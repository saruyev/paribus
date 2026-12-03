"""Git-side safety checks around a delegated run: a throwaway worktree and what changed in it.

The agent works in a detached worktree outside the repository, so the owner's tree is never
touched. After each attempt the guards check that nothing was committed, no branch was made and
every changed file is on the spec's allow list.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from tools.delegate.spec import Spec


@dataclass(frozen=True)
class Snapshot:
    """Repository state at the start of a run.

    Attributes:
        head: Commit the worktree was created at.
    """

    head: str


@dataclass(frozen=True)
class Violation:
    """One broken rule.

    Attributes:
        kind: Short machine-readable name: `commit`, `branch` or `path`.
        detail: What exactly happened.
    """

    kind: str
    detail: str


def git(cwd: Path, *args: str) -> str:
    """Run a git command and return its stdout, stripped.

    Args:
        cwd: Directory to run in.
        *args: Arguments after `git`.

    Returns:
        Standard output without trailing whitespace.

    Raises:
        subprocess.CalledProcessError: If git exits non-zero.
    """
    done = subprocess.run(
        ("git", *args), cwd=cwd, capture_output=True, text=True, check=True, timeout=60
    )
    return done.stdout.rstrip()


def create_worktree(repo: Path, dest: Path, rev: str = "HEAD") -> Snapshot:
    """Create a detached worktree of a revision of the repository.

    Args:
        repo: The repository to branch from.
        dest: Directory for the worktree; it must not exist.
        rev: Commit-ish to check out, HEAD by default; a past commit lets a finished task be
            replayed from the state it started in.

    Returns:
        The snapshot to compare against later.
    """
    head = git(repo, "rev-parse", rev)
    git(repo, "worktree", "add", "--detach", str(dest), head)
    return Snapshot(head=head)


def path_allowed(path: str, allowed: tuple[str, ...]) -> bool:
    """Return True if `path` is one of `allowed` or lies under an allowed directory."""
    target = PurePosixPath(path)
    return any(target == PurePosixPath(a) or PurePosixPath(a) in target.parents for a in allowed)


def changed_paths(worktree: Path) -> list[str]:
    """List files that differ from HEAD in the worktree, untracked ones included."""
    lines = git(worktree, "status", "--porcelain", "-uall", "-z").split("\0")
    return [entry[3:] for entry in lines if len(entry) > 3]


def check(worktree: Path, snap: Snapshot, spec: Spec) -> list[Violation]:
    """Check a worktree after an attempt.

    Args:
        worktree: The run's worktree.
        snap: State taken before the first attempt.
        spec: The spec whose `allowed_paths` apply.

    Returns:
        Every violation found; empty when the run stayed inside the rules.
    """
    found = []
    if git(worktree, "rev-parse", "HEAD") != snap.head:
        found.append(Violation("commit", "HEAD moved: the agent committed or switched"))
    branch = git(worktree, "branch", "--show-current")
    if branch:
        found.append(Violation("branch", f"on branch {branch!r}, the worktree must stay detached"))
    found.extend(
        Violation("path", f"{p} is not in allowed_paths")
        for p in changed_paths(worktree)
        if not path_allowed(p, spec.allowed_paths)
    )
    return found


def write_patch(worktree: Path, dest: Path) -> bool:
    """Save the worktree's changes as a patch, new files included.

    Args:
        worktree: The run's worktree.
        dest: Patch file to write.

    Returns:
        True if there was anything to write.
    """
    git(worktree, "add", "-N", ".")
    patch = git(worktree, "diff", "HEAD", "--binary")
    if patch:
        dest.write_text(patch + "\n", encoding="utf-8")
    return bool(patch)
