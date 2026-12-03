"""Tests for `tools.delegate.guards` against a real throwaway git repository."""

from __future__ import annotations

import subprocess
from pathlib import Path

from tests.unit.tools.delegate.conftest import GIT_ID
from tools.delegate import guards
from tools.delegate.spec import Spec


def test_path_allowed() -> None:
    """A path is allowed when equal to an entry or under an allowed directory."""
    assert guards.path_allowed("a/b.py", ("a/",))
    assert guards.path_allowed("a/b.py", ("a/b.py",))
    assert not guards.path_allowed("ab/c.py", ("a",))
    assert not guards.path_allowed("x.py", ("a",))


def test_clean_run_has_no_violations_and_patch_has_new_files(
    repo: Path, spec: Spec, tmp_path: Path
) -> None:
    """A new allowed file passes the guards and lands in the patch."""
    tree = tmp_path / "wt"
    snap = guards.create_worktree(repo, tree)
    (tree / "out.txt").write_text("hi\n")
    assert guards.check(tree, snap, spec) == []
    patch = tmp_path / "p.patch"
    assert guards.write_patch(tree, patch)
    assert "out.txt" in patch.read_text()


def test_no_changes_means_no_patch(repo: Path, spec: Spec, tmp_path: Path) -> None:
    """An untouched worktree writes no patch."""
    tree = tmp_path / "wt"
    guards.create_worktree(repo, tree)
    assert not guards.write_patch(tree, tmp_path / "p.patch")


def test_commit_and_foreign_path_are_violations(repo: Path, spec: Spec, tmp_path: Path) -> None:
    """Committing and touching a file outside allowed_paths are both reported."""
    tree = tmp_path / "wt"
    snap = guards.create_worktree(repo, tree)
    (tree / "other.txt").write_text("x\n")
    subprocess.run(("git", "add", "."), cwd=tree, check=True)
    subprocess.run(("git", *GIT_ID, "commit", "-q", "-m", "x"), cwd=tree, check=True)
    (tree / "keep.txt").write_text("changed\n")
    kinds = {v.kind for v in guards.check(tree, snap, spec)}
    assert kinds == {"commit", "path"}


def test_branch_is_a_violation(repo: Path, spec: Spec, tmp_path: Path) -> None:
    """Switching the detached worktree onto a branch is reported."""
    tree = tmp_path / "wt"
    snap = guards.create_worktree(repo, tree)
    subprocess.run(("git", "checkout", "-q", "-b", "sneaky"), cwd=tree, check=True)
    assert [v.kind for v in guards.check(tree, snap, spec)] == ["branch"]


def test_create_worktree_from_past_revision(repo: Path, tmp_path: Path) -> None:
    """`rev` starts the worktree from an older commit, and the snapshot records it."""
    first = guards.git(repo, "rev-parse", "HEAD")
    (repo / "later.txt").write_text("later\n")
    guards.git(repo, "add", ".")
    guards.git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-m", "2")
    tree = tmp_path / "old"
    snap = guards.create_worktree(repo, tree, first)
    assert snap.head == first
    assert not (tree / "later.txt").exists()
