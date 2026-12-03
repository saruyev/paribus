"""Local-model backends: Claude Code and opencode driven by an Ollama model.

They cost nothing per run, so they are never in the default chain: pick them with `--only`
(`opencode-qwen3-coder`, ...). Both harnesses run the same prompt against the same
worktree as the paid CLIs and are held to the same guards. Flags come from the Ollama and
opencode docs (2026-12-03) and have not been run yet: the parsers are tolerant and the first
smoke run decides what to fix.
"""

from __future__ import annotations

import json
from pathlib import Path

from tools.delegate.backends import Backend, Completed, Invocation, Parsed, register
from tools.delegate.builtin import _json_lines, _json_object, _str

# Registry suffix -> Ollama model tag. Add a line to benchmark another model. glm-4.7-flash and
# devstral-small-2 do not load on the Mac's Ollama 0.40.19, so they are not here.
MODELS = {
    "qwen3-coder": "qwen3-coder:30b",
    "gpt-oss": "gpt-oss:20b",
    "qwen3": "qwen3.8:27b",
}
GIT_WRITES = ("commit", "push", "checkout", "switch", "reset", "rebase")
CLAUDE_TOOLS = "Bash Edit Write Read Glob Grep"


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


def _opencode_build(model: str, prompt: str, workdir: Path) -> Invocation:
    """Build opencode on an Ollama model.

    opencode v2.4.3 finds the local Ollama by itself and ignores `OPENCODE_CONFIG_CONTENT`
    (checked on the Mac), so there is no config and no deny rules: `--auto` approves everything
    and the runner's guards (HEAD unmoved, no branch, allowed paths) are the safety net. The
    context length is the Ollama server's `OLLAMA_CONTEXT_LENGTH`.
    """
    argv = ("opencode", "run", "--model", f"ollama/{model}", "--format", "json", "--auto", prompt)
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
