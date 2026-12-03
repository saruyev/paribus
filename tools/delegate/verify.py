"""Run the commands of a spec in the worktree: its setup before the agents, its acceptance after.

The agent's own claim that "all checks passed" is not evidence, and a CLI that cannot see the
front matter never ran the acceptance commands as written. The runner runs them itself, with
no shell and an environment cut down to what a build needs, and keeps the output tail so the
reviewing thread sees the real result.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tools.delegate.backends import BASE_ENV_KEYS

# Keys a command may see beyond the base ones: uv needs its cache folder; nothing else.
_ENV_KEYS = (*BASE_ENV_KEYS, "UV_CACHE_DIR")
TAIL_LINES = 40


@dataclass(frozen=True)
class CommandResult:
    """The outcome of one command.

    Attributes:
        command: The command line as written in the spec.
        exit_code: Its exit code; None if it timed out, 127 if the binary was not found.
        timed_out: Whether it was killed by the time limit.
        tail: The last lines of stdout and stderr together.
    """

    command: str
    exit_code: int | None
    timed_out: bool
    tail: str

    @property
    def passed(self) -> bool:
        """Whether the command exited with code 0 inside the time limit."""
        return self.exit_code == 0 and not self.timed_out


def _tail(stdout: str | bytes | None, stderr: str | bytes | None) -> str:
    """Return the last `TAIL_LINES` lines of the two streams joined, as text."""
    parts = [
        x.decode("utf-8", "replace") if isinstance(x, bytes) else x or "" for x in (stdout, stderr)
    ]
    return "\n".join("\n".join(parts).strip().splitlines()[-TAIL_LINES:])


def run_command(command: str, cwd: Path, timeout_s: int) -> CommandResult:
    """Run one command line in `cwd` without a shell.

    Args:
        command: A command line, split with `shlex`.
        cwd: Directory to run in.
        timeout_s: Seconds before the process is killed.

    Returns:
        The result; a missing binary or an unparsable line is a failure, not an exception.
    """
    env = {key: os.environ[key] for key in _ENV_KEYS if key in os.environ}
    try:
        argv = shlex.split(command)
        done = subprocess.run(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return CommandResult(command, None, True, _tail(exc.stdout, exc.stderr))
    except (FileNotFoundError, ValueError) as exc:
        return CommandResult(command, 127, False, f"cannot run: {exc}")
    return CommandResult(command, done.returncode, False, _tail(done.stdout, done.stderr))


def run_commands(
    commands: Sequence[str], cwd: Path, timeout_s: int, stop_on_failure: bool = False
) -> list[CommandResult]:
    """Run command lines in order.

    Args:
        commands: Command lines.
        cwd: Directory to run in.
        timeout_s: Time limit for each command.
        stop_on_failure: Stop after the first failure (setup: nothing is built on a broken
            environment); acceptance runs everything so the report shows every red check.

    Returns:
        One result per command that ran.
    """
    results: list[CommandResult] = []
    for command in commands:
        results.append(run_command(command, cwd, timeout_s))
        if stop_on_failure and not results[-1].passed:
            break
    return results


def render_results(results: Sequence[CommandResult]) -> str:
    """Render results as plain text for `acceptance.log`: each command, its code and its tail."""
    blocks = []
    for r in results:
        code = "timeout" if r.timed_out else r.exit_code
        blocks.append(f"$ {r.command}\nexit: {code}\n{r.tail}\n")
    return "\n".join(blocks)
