"""Tests for `tools.delegate.local`: command lines and tolerant parsing of the local backends."""

from __future__ import annotations

import json
from pathlib import Path

from tools.delegate import local  # noqa: F401  (registers the backends)
from tools.delegate.backends import BACKENDS, DEFAULT_ORDER, Completed


def _done(stdout: str) -> Completed:
    """A successful run with the given stdout."""
    return Completed(0, stdout, "")


def test_registered_for_every_model() -> None:
    """Each model is available in both harnesses, and none is in the default chain."""
    for suffix in ("glm", "qwen3-coder", "gpt-oss"):
        assert f"ollama-{suffix}" in BACKENDS
        assert f"opencode-{suffix}" in BACKENDS
    assert not any(name.startswith(("ollama", "opencode")) for name in DEFAULT_ORDER)


def test_claude_build_passes_model_and_denies_git_writes(tmp_path: Path) -> None:
    """The model goes before `--`, the prompt after it, and git history is denied."""
    inv = BACKENDS["ollama-glm"].build("do it", tmp_path)
    split = inv.argv.index("--")
    assert inv.argv[split - 3 : split] == ("--model", "glm-4.7-flash", "--yes")
    assert inv.argv[split + 1 : split + 3] == ("-p", "do it")
    assert "Bash(git commit:*) Bash(git push:*)" in inv.argv[-1]
    assert inv.cwd == tmp_path


def test_claude_parse() -> None:
    """A result object with `is_error` false is success; an error result is not."""
    parse = BACKENDS["ollama-glm"].parse
    good = json.dumps({"type": "result", "is_error": False, "result": "done"})
    assert parse(_done(good)).answer == "done"
    assert parse(_done(good)).ok
    bad = json.dumps({"type": "result", "is_error": True, "result": "boom"})
    assert not parse(_done(bad)).ok
    assert not parse(_done("not json")).ok


def test_opencode_build_carries_config_in_env(tmp_path: Path) -> None:
    """Config travels as an inline env var, with the context limit and git deny rules."""
    inv = BACKENDS["opencode-gpt-oss"].build("do it", tmp_path)
    assert inv.argv[0] == "env"
    config = json.loads(inv.argv[1].removeprefix("OPENCODE_CONFIG_CONTENT="))
    assert config["providers"]["ollama"]["models"]["gpt-oss:20b"]["limit"]["context"] == 65536
    assert {"action": "shell", "resource": "git push *", "effect": "deny"} in config["permissions"]
    assert inv.argv[-1] == "do it"
    assert "ollama/gpt-oss:20b" in inv.argv


def test_opencode_parse() -> None:
    """The last text event is the answer; an error event or silence is a failed run."""
    parse = BACKENDS["opencode-glm"].parse
    events = [{"type": "text", "part": {"text": "a"}}, {"type": "text", "text": "final"}]
    parsed = parse(_done("\n".join(json.dumps(e) for e in events)))
    assert (parsed.ok, parsed.answer) == (True, "final")
    assert not parse(_done(json.dumps({"type": "error"}))).ok
    assert not parse(_done("")).ok
