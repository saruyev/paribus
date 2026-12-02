"""Shared fixtures: a throwaway git repository and scripted fake backends."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from tools.delegate.backends import Backend, Completed, Invocation, Parsed
from tools.delegate.spec import Spec

GIT_ID = ("-c", "user.name=t", "-c", "user.email=t@example.com")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A git repository with one committed file, `keep.txt`."""
    root = tmp_path / "repo"
    root.mkdir()
    for args in (("init", "-q"), ("add", "."), (*GIT_ID, "commit", "-q", "-m", "init")):
        (root / "keep.txt").write_text("keep\n")
        subprocess.run(("git", *args), cwd=root, check=True)
    return root


@pytest.fixture
def spec(tmp_path: Path) -> Spec:
    """A spec allowing changes to `out.txt` only."""
    return Spec("t-1", ("out.txt",), ("true",), "# Goal\n\nwrite out.txt\n", tmp_path / "s.md")


def _parse(done: Completed) -> Parsed:
    """Read the tiny JSON envelope the fake scripts print."""
    data = json.loads(done.stdout or "{}")
    return Parsed(ok=data.get("ok", False), answer=data.get("answer", ""), error=done.stderr)


def scripted(name: str, script: str) -> Backend:
    """A backend that runs `script` with sh in the worktree; the prompt is `$1`."""
    return Backend(
        name,
        lambda prompt, workdir: Invocation(("sh", "-c", script, "sh", prompt), workdir),
        _parse,
    )
