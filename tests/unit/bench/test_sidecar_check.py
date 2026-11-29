"""Tests for the sidecar protocol check, on fake sidecars that get one thing wrong each."""

import sys

import pytest

from bench.sidecar_check import main

# A sidecar whose one flaw is named by argv[1]: none, accepting unknown settings,
# not echoing the language, or speaking protocol 2.
_FAKE = r"""
import json, struct, sys
flaw = sys.argv[1]
def read(n):
    data = sys.stdin.buffer.read(n)
    return data if len(data) == n else None
def send(answer):
    payload = json.dumps(answer).encode()
    sys.stdout.buffer.write(struct.pack("<I", len(payload)) + payload)
    sys.stdout.buffer.flush()
while (header := read(4)) is not None:
    message = json.loads(read(struct.unpack("<I", header)[0]))
    op = message["op"]
    if op == "hello":
        send({"ok": True, "protocol": 2 if flaw == "protocol" else 1, "sample_rate": 16000,
              "workers": 1, "languages": ["en"], "forces_language": True,
              "engine": {"name": "fake", "version": "0", "commit": "x"}, "binding": None,
              "ctx_params": {}})
    elif op == "run":
        read(4 * message["n_samples"])
        params = dict(message["params"])
        if "paribus_no_such_setting" in params and flaw != "typos":
            send({"ok": False, "id": message["id"], "error": "unknown setting"})
            continue
        if flaw == "echo":
            params.pop("language", None)
        send({"ok": True, "id": message["id"], "engine_ms": 1.0, "params": params,
              "segments": [{"t0": 0.0, "t1": 1.0, "text": " beep"}]})
    else:
        send({"ok": True})
        break
"""


def _check(flaw: str) -> int:
    """The check's exit code on the fake with `flaw`."""
    return main(["--timeout", "10", "--", sys.executable, "-c", _FAKE, flaw])


def test_a_sidecar_that_follows_the_protocol_passes(capsys: pytest.CaptureFixture[str]) -> None:
    """Four PASS lines and exit code 0."""
    assert _check("none") == 0
    assert capsys.readouterr().out.count("PASS") == 4


@pytest.mark.parametrize(
    ("flaw", "reason"),
    [
        ("protocol", "protocol=2"),
        ("echo", "do not echo"),
        ("typos", "unknown setting was accepted"),
    ],
)
def test_each_flaw_fails_with_its_reason(
    flaw: str, reason: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The failing step says what is wrong; the exit code is 1."""
    assert _check(flaw) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and reason in out


def test_without_a_command_it_says_what_to_give(capsys: pytest.CaptureFixture[str]) -> None:
    """No command after -- is a usage error."""
    with pytest.raises(SystemExit):
        main(["--"])
    assert "after --" in capsys.readouterr().err
