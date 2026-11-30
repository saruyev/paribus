"""PostToolUse hook for Edit and Write: formats and lints every Python file Claude touches.

Claude Code sends the tool call as JSON on stdin. For a `.py` file the hook runs
`ruff check --fix`, `ruff format` and `ruff check` again, through the project's venv.
What ruff cannot fix
goes to stderr with exit code 2, which Claude Code shows to the model so it fixes the file
in the next step. Other files, and clean ones, exit 0 silently.

Standard library only; ruff itself comes from the venv (`uv run --no-sync`, so an edit
never triggers a sync).
"""

import json
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

Runner = Callable[[Sequence[str]], subprocess.CompletedProcess[str]]


def _run(args: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run a command and capture its output as text.

    Args:
        args: The command and its arguments.

    Returns:
        The finished process.
    """
    return subprocess.run(args, capture_output=True, text=True, check=False)


def _ruff(*args: str) -> list[str]:
    """Build a ruff command line that runs from the project's venv.

    Args:
        *args: ruff's subcommand and arguments.

    Returns:
        The full command; `--force-exclude` keeps excluded files excluded when named.
    """
    return ["uv", "run", "--no-sync", "ruff", *args, "--force-exclude"]


def lint(path: Path, run: Runner = _run) -> str | None:
    """Apply ruff's safe fixes to a Python file, format it, and report what is left.

    Three passes: fixes first, because a fix can leave formatting behind (removing an
    unused import leaves a blank line); then format, which also settles what only the
    formatter fixes (two statements on one line); then a final check, whose leftovers
    are the report. A file ruff cannot parse is reported by the format pass.

    Args:
        path: The file Claude just edited or wrote.
        run: Runs a command; replaced in tests.

    Returns:
        ruff's report when problems remain, None when the file is clean or not Python.
    """
    if path.suffix != ".py" or not path.is_file():
        return None
    run(_ruff("check", "--fix", "--exit-zero", str(path)))
    for command in (_ruff("format", str(path)), _ruff("check", str(path))):
        result = run(command)
        if result.returncode != 0:
            return (result.stdout + result.stderr).strip()
    return None


def main() -> int:
    """Read the hook event from stdin and lint the edited file.

    Returns:
        2 when ruff left problems (report on stderr), 0 otherwise.
    """
    event = json.load(sys.stdin)
    file_path = event.get("tool_input", {}).get("file_path", "")
    report = lint(Path(file_path)) if file_path else None
    if report is None:
        return 0
    print(f"ruff found problems in {file_path}:\n{report}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
