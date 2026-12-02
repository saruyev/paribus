"""The four built-in backends: Junie, Codex, agy and Copilot.

Flags come from each CLI's `--help` as recorded on the owner's Mac (recon of 2026-12-02), and the
output shapes from one trivial headless run each. Parsers are tolerant: a field that is missing
makes the run "not ok", never a crash. Rewrite the fixtures in the tests after the first real runs.
"""

from __future__ import annotations

import json
from pathlib import Path

from tools.delegate.backends import Backend, Completed, Invocation, Parsed, register

JUNIE_MAX_STEPS = "60"
COPILOT_DENIED = (
    "shell(git commit)",
    "shell(git push)",
    "shell(git checkout)",
    "shell(git switch)",
    "shell(git reset)",
    "shell(git rebase)",
)


def _json_object(text: str) -> dict[str, object] | None:
    """Parse `text` as one JSON object, or return None."""
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _json_lines(text: str) -> list[dict[str, object]]:
    """Parse every line of `text` that is a JSON object, skipping the rest."""
    events = []
    for line in text.splitlines():
        event = _json_object(line.strip())
        if event is not None:
            events.append(event)
    return events


def _str(value: object) -> str:
    """Return `value` if it is a string, else an empty string."""
    return value if isinstance(value, str) else ""


def _junie_build(prompt: str, workdir: Path) -> Invocation:
    """Junie takes the prompt as a positional argument and the project dir as `--project`."""
    argv = (
        "junie",
        "--project",
        str(workdir),
        "--output-format",
        "json",
        "--max-steps",
        JUNIE_MAX_STEPS,
        "--skip-update-check",
        prompt,
    )
    return Invocation(argv=argv, cwd=workdir)


def _junie_parse(done: Completed) -> Parsed:
    """Read Junie's single JSON object: `result`, and the cost summed over `llmUsage`."""
    data = _json_object(done.stdout)
    if data is None:
        return Parsed(ok=False, error="stdout is not a JSON object")
    usage = data.get("llmUsage")
    costs = [u.get("cost") for u in usage if isinstance(u, dict)] if isinstance(usage, list) else []
    cost = sum(c for c in costs if isinstance(c, int | float))
    return Parsed(ok="result" in data, answer=_str(data.get("result")), cost_usd=cost or None)


def _codex_build(prompt: str, workdir: Path) -> Invocation:
    """Codex reads the prompt from stdin (`-`) and may write only inside the workspace."""
    argv = ("codex", "exec", "-s", "workspace-write", "-C", str(workdir), "--json", "-")
    return Invocation(argv=argv, cwd=workdir, stdin=prompt)


def _codex_parse(done: Completed) -> Parsed:
    """Read Codex's JSONL: the last `agent_message` item, failure on `turn.failed` or `error`."""
    answer, error, completed = "", "", False
    for event in _json_lines(done.stdout):
        kind = event.get("type")
        item = event.get("item")
        if kind == "item.completed" and isinstance(item, dict):
            if item.get("type") == "agent_message":
                answer = _str(item.get("text"))
        elif kind == "turn.completed":
            completed = True
        elif kind in ("turn.failed", "error"):
            error = json.dumps(event)
    return Parsed(ok=completed and not error, answer=answer, error=error)


def _agy_build(prompt: str, workdir: Path) -> Invocation:
    """Agy has no cwd flag, so it runs in the worktree; stdin is closed to avoid its hang."""
    argv = (
        "agy",
        "--mode",
        "accept-edits",
        "--sandbox",
        "--output-format",
        "json",
        "-p",
        prompt,
    )
    return Invocation(argv=argv, cwd=workdir)


def _agy_parse(done: Completed) -> Parsed:
    """Read agy's JSON envelope: `status` must be SUCCESS, the answer is `response`."""
    data = _json_object(done.stdout)
    if data is None:
        return Parsed(ok=False, error="stdout is not a JSON object")
    ok = data.get("status") == "SUCCESS"
    return Parsed(ok=ok, answer=_str(data.get("response")), error=_str(data.get("error")))


def _copilot_build(prompt: str, workdir: Path) -> Invocation:
    """Copilot may write and run shell in the worktree, but never move git history."""
    argv = (
        "copilot",
        "-p",
        prompt,
        "-C",
        str(workdir),
        "--no-ask-user",
        "--output-format",
        "json",
        "--allow-tool=write",
        "--allow-tool=shell",
        *(f"--deny-tool={rule}" for rule in COPILOT_DENIED),
    )
    return Invocation(argv=argv, cwd=workdir)


def _copilot_parse(done: Completed) -> Parsed:
    """Read Copilot's JSONL: the last `assistant.message`, success from the final `result`."""
    answer, result = "", None
    for event in _json_lines(done.stdout):
        data = event.get("data")
        if event.get("type") == "assistant.message":
            body = data if isinstance(data, dict) else event
            answer = _str(body.get("content"))
        elif event.get("type") == "result":
            result = event
    ok = result is not None and result.get("exitCode") == 0
    return Parsed(ok=ok, answer=answer, error="" if ok else json.dumps(result or {}))


register(Backend("junie", _junie_build, _junie_parse, env_keys=("JUNIE_API_KEY",)))
register(Backend("codex", _codex_build, _codex_parse, env_keys=("CODEX_API_KEY",)))
register(Backend("agy", _agy_build, _agy_parse))
register(Backend("copilot", _copilot_build, _copilot_parse, env_keys=("COPILOT_GITHUB_TOKEN",)))
