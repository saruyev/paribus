"""PreToolUse hook for Bash: blocks commands that break the repo's rules.

Claude Code sends the tool call as JSON on stdin. A blocked command exits with code 2 and
the reason on stderr, which Claude Code shows to the model instead of running the command.
Anything else exits 0 and runs as usual.

This is a guard against slips, not a sandbox: a determined command can get around a regex.
Standard library only, so it runs with any python3 before the venv exists.
"""

import json
import re
import shlex
import sys
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    """One thing the guard refuses.

    Attributes:
        matches: Whether a single command segment (no `;`, `&&`, `|`) breaks the rule.
        reason: What to tell the model instead, with the allowed alternative.
    """

    matches: Callable[[str], bool]
    reason: str


def _regex(pattern: str) -> Callable[[str], bool]:
    """Build a matcher that searches a segment for a regular expression.

    Args:
        pattern: The regular expression.

    Returns:
        A function that is true when the pattern occurs in the segment.
    """
    compiled = re.compile(pattern)
    return lambda segment: compiled.search(segment) is not None


# Paths whose recursive removal costs hours (built test sets, models) or the whole machine.
_PROTECTED = frozenset({"/", "~", "$HOME", "${HOME}", "~/.cache/paribus", "$HOME/.cache/paribus"})


def _removes_protected(segment: str) -> bool:
    """Whether a segment is a recursive `rm` of a protected path.

    Args:
        segment: One command, without shell operators.

    Returns:
        True for `rm -r`/`-rf`/`-R`/`--recursive` with a target in the protected set.
    """
    try:
        words = shlex.split(segment, posix=False)
    except ValueError:
        words = segment.split()
    if "rm" not in words:
        return False
    args = words[words.index("rm") + 1 :]
    recursive = any(
        a == "--recursive" or (a.startswith("-") and not a.startswith("--") and "r" in a.lower())
        for a in args
    )
    targets = {a.strip("'\"").rstrip("/") or "/" for a in args if not a.startswith("-")}
    return recursive and not targets.isdisjoint(_PROTECTED)


RULES: tuple[Rule, ...] = (
    Rule(
        _regex(r"\bgit\s+push\b.*[\s:](main|master)(\s|$)"),
        "Never push to main: push your <type>/<what> branch and open a PR.",
    ),
    Rule(
        _regex(r"\bgit\s+push\b.*\s(--force(?!-with-lease)\b|-f\b)"),
        "No force push. Merge the remote branch in, or use --force-with-lease on your own branch.",
    ),
    Rule(
        _regex(r"\bgit\s+(commit|push)\b.*--no-verify\b"),
        "Don't skip the pre-commit hooks: fix what they report.",
    ),
    Rule(
        _regex(r"(?<!uv run )\bgit\s+commit\b"),
        "Commit with `uv run git commit`: the pre-commit hooks live in the venv.",
    ),
    Rule(
        _regex(r"\bpip3?\s+install\b"),
        "uv only: `uv add <pkg>` for a dependency, `uv sync` to install the lock.",
    ),
    Rule(
        _removes_protected,
        "Refusing a recursive rm of /, ~ or ~/.cache/paribus (test sets and models live there).",
    ),
    Rule(
        _regex(r"\bsecurity\s+find-(generic|internet)-password\b|anthropic-agent-lab"),
        "The API key stays in the keychain: never read, print or copy it.",
    ),
)


def check(command: str) -> str | None:
    """Find the first rule a shell command breaks.

    Args:
        command: The full command line Claude wants to run.

    Returns:
        The rule's reason, or None when the command is allowed.
    """
    for segment in re.split(r"&&|\|\||[;|\n]", command):
        for rule in RULES:
            if rule.matches(segment.strip()):
                return rule.reason
    return None


def main() -> int:
    """Read the hook event from stdin and decide.

    Returns:
        2 to block the command (reason on stderr), 0 to let it run.
    """
    event = json.load(sys.stdin)
    reason = check(event.get("tool_input", {}).get("command", ""))
    if reason is None:
        return 0
    print(f"Blocked by .claude/hooks/bash_guard.py: {reason}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
