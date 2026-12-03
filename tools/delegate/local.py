"""Local-model backends: Claude Code and opencode driven by an Ollama model.

They cost nothing per run, so they are never in the default chain: pick them with `--only`
(`ollama-glm`, `opencode-glm`, ...). Both harnesses run the same prompt against the same
worktree as the paid CLIs and are held to the same guards. Flags come from the Ollama and
opencode docs (2026-12-03) and have not been run yet: the parsers are tolerant and the first
smoke run decides what to fix.
"""

from __future__ import annotations

import json
from pathlib import Path

from tools.delegate.backends import Backend, Completed, Invocation, Parsed, register
from tools.delegate.builtin import _json_lines, _json_object, _str

# Registry suffix -> Ollama model tag. Add a line to benchmark another model.
MODELS = {
    "glm": "glm-4.7-flash",
    "qwen3-coder": "qwen3-coder:30b",
    "gpt-oss": "gpt-oss:20b",
}
GIT_WRITES = ("commit", "push", "checkout", "switch", "reset", "rebase")
CLAUDE_TOOLS = "Bash Edit Write Read Glob Grep"
OPENCODE_CONTEXT = 65536
OPENCODE_OUTPUT = 8192


def _claude_build(model: str, prompt: str, workdir: Path) -> Invocation:
    """Claude Code on an Ollama model: edits allowed, shell allowed, git history untouchable."""
    denied = " ".join(f"Bash(git {verb}:*)" for verb in GIT_WRITES)
    argv = (
        "ollama", "launch", "claude", "--model", model, "--yes", "--",
        "-p", prompt,
        "--output-format", "json",
        "--permission-mode", "acceptEdits",
        "--allowedTools", CLAUDE_TOOLS,
        "--disallowedTools", denied,
    )  # fmt: skip
    return Invocation(argv=argv, cwd=workdir)


def _claude_parse(done: Completed) -> Parsed:
    """Read Claude Code's JSON result: `is_error`, `result` and `total_cost_usd` (0 locally)."""
    data = _json_object(done.stdout)
    if data is None:
        return Parsed(ok=False, error="stdout is not a JSON object")
    ok = data.get("type") == "result" and data.get("is_error") is False
    return Parsed(ok=ok, answer=_str(data.get("result")), error="" if ok else json.dumps(data))


def opencode_config(model: str) -> str:
    """Return the inline opencode config for a run: Ollama context size and git deny rules.

    Args:
        model: Ollama model tag.

    Returns:
        JSON text for `OPENCODE_CONFIG_CONTENT`; nothing is written into the worktree, which
        the guards would flag.
    """
    rules = [
        {"action": "shell", "resource": f"git {verb} *", "effect": "deny"} for verb in GIT_WRITES
    ]
    limit = {"context": OPENCODE_CONTEXT, "output": OPENCODE_OUTPUT}
    config = {
        "$schema": "https://opencode.ai/config.json",
        "providers": {"ollama": {"models": {model: {"limit": limit}}}},
        "permissions": rules,
    }
    return json.dumps(config)


def _opencode_build(model: str, prompt: str, workdir: Path) -> Invocation:
    """Build opencode on an Ollama model; `env` injects config, as the runner filters env."""
    argv = (
        "env", f"OPENCODE_CONFIG_CONTENT={opencode_config(model)}",
        "opencode", "run", "--model", f"ollama/{model}", "--format", "json", "--auto", prompt,
    )  # fmt: skip
    return Invocation(argv=argv, cwd=workdir)


def _event_text(event: dict[str, object]) -> str:
    """Pull assistant text out of an opencode event, whichever of its shapes carries it."""
    part = event.get("part")
    body = part if isinstance(part, dict) else event
    return _str(body.get("text"))


def _opencode_parse(done: Completed) -> Parsed:
    """Read opencode's JSONL tolerantly: last text event is the answer, `error` events fail."""
    events = _json_lines(done.stdout)
    errors = [json.dumps(e) for e in events if e.get("type") == "error"]
    texts = [t for e in events if e.get("type") == "text" and (t := _event_text(e))]
    return Parsed(
        ok=bool(events) and not errors, answer=texts[-1] if texts else "", error="\n".join(errors)
    )


def register_models(models: dict[str, str]) -> None:
    """Register both harnesses for every model.

    Args:
        models: Registry suffix to Ollama tag.
    """
    for suffix, tag in models.items():
        register(
            Backend(
                f"ollama-{suffix}",
                lambda p, w, tag=tag: _claude_build(tag, p, w),  # type: ignore[misc]
                _claude_parse,
            )
        )
        register(
            Backend(
                f"opencode-{suffix}",
                lambda p, w, tag=tag: _opencode_build(tag, p, w),  # type: ignore[misc]
                _opencode_parse,
            )
        )


register_models(MODELS)
