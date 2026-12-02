"""Tests for `tools.delegate.limits`: the shipped seed file and per-backend additions."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.delegate.limits import load_limits


def test_seed_file_loads_and_matches() -> None:
    """The shipped limits.toml compiles and recognises typical wording."""
    limits = load_limits()
    assert limits.is_quota("codex", "Error: You hit the rate limit")
    assert limits.is_quota("agy", "RESOURCE_EXHAUSTED: 429")
    assert limits.is_auth("junie", "Authentication required")
    assert not limits.is_quota("junie", "syntax error in file")


def test_per_backend_patterns(tmp_path: Path) -> None:
    """A `[backend.x]` table applies to that backend only."""
    path = tmp_path / "limits.toml"
    path.write_text('quota = []\nauth = []\n[backend.codex]\nquota = ["weekly cap"]\n')
    limits = load_limits(path)
    assert limits.is_quota("codex", "Weekly cap reached")
    assert not limits.is_quota("agy", "Weekly cap reached")


def test_bad_pattern_list(tmp_path: Path) -> None:
    """A pattern that is not a list of strings is rejected."""
    path = tmp_path / "limits.toml"
    path.write_text('quota = "oops"\n')
    with pytest.raises(ValueError, match="list of strings"):
        load_limits(path)
