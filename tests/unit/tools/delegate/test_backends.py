"""Tests for `tools.delegate.backends`: registry, environment filter and run classification."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.delegate import builtin  # noqa: F401  (registers the built-in backends)
from tools.delegate.backends import (
    BACKENDS,
    DEFAULT_ORDER,
    Backend,
    Completed,
    Invocation,
    Outcome,
    Parsed,
    build_env,
    chain,
    classify,
    register,
)
from tools.delegate.limits import load_limits


def _fake(ok: bool, answer: str = "done", error: str = "") -> Backend:
    """A backend whose parse always returns the given reading."""
    return Backend(
        "fake",
        lambda prompt, workdir: Invocation((prompt,), workdir),
        lambda done: Parsed(ok=ok, answer=answer, error=error),
        env_keys=("FAKE_KEY",),
    )


def test_builtins_registered_in_order() -> None:
    """The four CLIs are registered and the default chain follows the agreed order."""
    assert [b.name for b in chain()] == list(DEFAULT_ORDER)


def test_duplicate_registration_rejected() -> None:
    """Registering an existing name fails instead of silently replacing a backend."""
    with pytest.raises(ValueError, match="already registered"):
        register(BACKENDS["junie"])


def test_build_env_passes_only_allowed_keys() -> None:
    """Secrets outside the backend's own keys never reach the subprocess."""
    environ = {"PATH": "/bin", "FAKE_KEY": "k", "ANTHROPIC_API_KEY": "secret", "HOME": "/h"}
    assert build_env(_fake(True), environ) == {"PATH": "/bin", "FAKE_KEY": "k", "HOME": "/h"}


def test_success() -> None:
    """Exit 0, ok parse and an answer is OK."""
    outcome, _ = classify(_fake(True), Completed(0, "", ""), load_limits())
    assert outcome is Outcome.OK


def test_noise_on_stderr_does_not_spoil_success() -> None:
    """A healthy run that printed 'unauthorized' on stderr (an MCP server) stays OK."""
    done = Completed(0, "", "rmcp: 401 unauthorized")
    assert classify(_fake(True), done, load_limits())[0] is Outcome.OK


@pytest.mark.parametrize(
    ("done", "backend", "expected"),
    [
        (Completed(None, "", "", timed_out=True), _fake(False), Outcome.TIMEOUT),
        (Completed(1, "", "429 rate limit"), _fake(False), Outcome.QUOTA),
        (Completed(0, "", ""), _fake(False, "", "RESOURCE_EXHAUSTED"), Outcome.QUOTA),
        (Completed(1, "", "Authentication required"), _fake(False), Outcome.AUTH),
        (Completed(1, "", "boom"), _fake(False), Outcome.FAILED),
        (Completed(0, "", ""), _fake(True, answer="  "), Outcome.FAILED),
    ],
)
def test_failures(done: Completed, backend: Backend, expected: Outcome) -> None:
    """Each failure kind maps to its outcome; an empty answer is a failure, not success."""
    assert classify(backend, done, load_limits())[0] is expected


def test_invocation_cwd_is_the_worktree(tmp_path: Path) -> None:
    """Every built-in runs inside the given worktree."""
    for backend in chain():
        assert backend.build("do it", tmp_path).cwd == tmp_path
