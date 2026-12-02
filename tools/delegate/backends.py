"""What a coding-CLI backend is: how to call it, how to read its answer, how to judge the run.

Backends are plugins in the architecture's sense (§5.2): a `Backend` is registered by name and the
runner walks them in order. The built-in four register themselves in `builtin.py` the same way a
user's would.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from tools.delegate.limits import Limits

BASE_ENV_KEYS = ("PATH", "HOME", "TERM", "LANG", "LC_ALL", "TMPDIR")


class Outcome(StrEnum):
    """How one backend's attempt ended; everything but `OK` hands the task to the next backend."""

    OK = "ok"
    QUOTA = "quota"
    AUTH = "auth"
    TIMEOUT = "timeout"
    FAILED = "failed"


@dataclass(frozen=True)
class Invocation:
    """A ready-to-run subprocess call.

    Attributes:
        argv: Program and arguments.
        cwd: Directory the process starts in (the shared worktree).
        stdin: Text piped to the process, or None for a closed stdin.
    """

    argv: tuple[str, ...]
    cwd: Path
    stdin: str | None = None


@dataclass(frozen=True)
class Completed:
    """What came back from running an `Invocation`.

    Attributes:
        exit_code: Process exit code, None if it was killed on timeout.
        stdout: Captured standard output.
        stderr: Captured standard error.
        timed_out: Whether the runner killed it for exceeding the time limit.
    """

    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False


@dataclass(frozen=True)
class Parsed:
    """A backend's own reading of its output.

    Attributes:
        ok: The CLI itself reports success (not just exit code 0).
        answer: Final message of the agent, empty if none.
        error: Error text from the structured output, empty if none.
        cost_usd: Cost of the run when the CLI reports one.
    """

    ok: bool
    answer: str = ""
    error: str = ""
    cost_usd: float | None = None


@dataclass(frozen=True)
class Backend:
    """One external coding CLI.

    Attributes:
        name: Registry key, also used in log file names.
        build: `(prompt, workdir) -> Invocation`.
        parse: Reads the structured output of a finished run.
        env_keys: Extra environment variables the CLI may see (its own credentials); the
            rest of the environment is not passed on.
    """

    name: str
    build: Callable[[str, Path], Invocation]
    parse: Callable[[Completed], Parsed]
    env_keys: tuple[str, ...] = ()


BACKENDS: dict[str, Backend] = {}
DEFAULT_ORDER = ("junie", "codex", "agy", "copilot")


def register(backend: Backend) -> None:
    """Add a backend to the registry.

    Args:
        backend: The backend to register.

    Raises:
        ValueError: If the name is taken.
    """
    if backend.name in BACKENDS:
        raise ValueError(f"backend {backend.name!r} is already registered")
    BACKENDS[backend.name] = backend


def chain(names: tuple[str, ...] | None = None) -> list[Backend]:
    """Return backends in the order to try them.

    Args:
        names: Names to use, in order; the default order when None.

    Returns:
        The registered backends.

    Raises:
        KeyError: If a name is not registered.
    """
    return [BACKENDS[name] for name in names or DEFAULT_ORDER]


def build_env(backend: Backend, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Pick the environment a backend's process may see.

    Args:
        backend: Backend whose `env_keys` are allowed.
        environ: Source environment, the process environment by default.

    Returns:
        Only the base keys and the backend's own keys that are set.
    """
    source = os.environ if environ is None else environ
    allowed = BASE_ENV_KEYS + backend.env_keys
    return {key: source[key] for key in allowed if key in source}


def classify(backend: Backend, done: Completed, limits: Limits) -> tuple[Outcome, Parsed]:
    """Judge a finished run.

    Success wins over noise: stderr is only searched for quota or auth wording when the run did
    not succeed, because healthy runs print harmless errors (an unreachable MCP server, say).

    Args:
        backend: The backend that ran.
        done: Its captured result.
        limits: Quota and auth wording.

    Returns:
        The outcome and the backend's parse of its output.
    """
    parsed = backend.parse(done)
    if done.timed_out:
        return Outcome.TIMEOUT, parsed
    if done.exit_code == 0 and parsed.ok and parsed.answer.strip():
        return Outcome.OK, parsed
    text = f"{done.stderr}\n{parsed.error}"
    if limits.is_quota(backend.name, text):
        return Outcome.QUOTA, parsed
    if limits.is_auth(backend.name, text):
        return Outcome.AUTH, parsed
    return Outcome.FAILED, parsed
