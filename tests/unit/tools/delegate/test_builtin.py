"""Tests for `tools.delegate.builtin`: command lines and output parsing of the four CLIs.

Fixtures are shaped after the recon of 2026-12-02 (one trivial run each); replace them with real
captured output after the first real runs.
"""

from __future__ import annotations

import json
from pathlib import Path

from tools.delegate.backends import BACKENDS, Completed


def _done(stdout: str) -> Completed:
    """A successful run with the given stdout."""
    return Completed(0, stdout, "")


def test_junie_parse_sums_cost() -> None:
    """Junie's answer is `result`; cost is summed over the models it used."""
    out = json.dumps({"result": "ok", "llmUsage": [{"cost": 0.01}, {"cost": 0.02}]})
    parsed = BACKENDS["junie"].parse(_done(out))
    assert (parsed.ok, parsed.answer) == (True, "ok")
    assert parsed.cost_usd == 0.03


def test_junie_parse_garbage() -> None:
    """Non-JSON stdout is a failed run, not an exception."""
    assert not BACKENDS["junie"].parse(_done("Traceback...")).ok


def test_codex_parse_last_agent_message() -> None:
    """Codex's answer is the last agent_message; turn.completed marks success."""
    events = [
        {"type": "thread.started"},
        {"type": "item.completed", "item": {"type": "agent_message", "text": "ok"}},
        {"type": "turn.completed", "usage": {}},
    ]
    parsed = BACKENDS["codex"].parse(_done("\n".join(json.dumps(e) for e in events)))
    assert (parsed.ok, parsed.answer) == (True, "ok")


def test_codex_parse_failed_turn() -> None:
    """A turn.failed event makes the run not ok and is kept as the error text."""
    out = json.dumps({"type": "turn.failed", "error": {"message": "usage limit"}})
    parsed = BACKENDS["codex"].parse(_done(out))
    assert not parsed.ok
    assert "usage limit" in parsed.error


def test_agy_parse_status() -> None:
    """Agy is ok only with status SUCCESS."""
    good = json.dumps({"status": "SUCCESS", "response": "ok"})
    bad = json.dumps({"status": "ERROR", "response": "", "error": "429"})
    assert BACKENDS["agy"].parse(_done(good)).ok
    parsed = BACKENDS["agy"].parse(_done(bad))
    assert not parsed.ok
    assert parsed.error == "429"


def test_copilot_parse_result_event() -> None:
    """Copilot's answer comes from assistant.message, success from the final result event."""
    events = [
        {"type": "session.mcp_server_status_changed"},
        {"type": "assistant.message", "data": {"content": "ok"}},
        {"type": "result", "exitCode": 0, "usage": {"premiumRequests": 1}},
    ]
    parsed = BACKENDS["copilot"].parse(_done("\n".join(json.dumps(e) for e in events)))
    assert (parsed.ok, parsed.answer) == (True, "ok")


def test_commands_never_allow_git_history_moves(tmp_path: Path) -> None:
    """Copilot denies git commit and friends; codex stays inside workspace-write."""
    copilot = BACKENDS["copilot"].build("p", tmp_path).argv
    assert "--deny-tool=shell(git commit)" in copilot
    codex = BACKENDS["codex"].build("p", tmp_path)
    assert "workspace-write" in codex.argv
    assert codex.stdin == "p"
