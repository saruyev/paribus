"""Check that a sidecar speaks the sidecar protocol, before it goes into a grid.

Usage: `python -m bench.sidecar_check [--language-param NAME] [--timeout S] -- COMMAND...`

It starts COMMAND and walks through the protocol (docs/sidecar-protocol.md):

1. `hello`: the answer has every field paribus needs, at protocol version 1;
2. `run` on one second of a test tone, with the language forced if the sidecar can be
   told it: the answer has its timing, segments and applied settings, and the settings
   echo the forced language;
3. `run` with a setting no engine has: refused, and the sidecar still answers `hello`;
4. `shutdown`: answered, and the process exits with code 0.

Each step prints PASS or FAIL with the reason; the exit code is 0 only if all pass.
The sidecar's stderr is kept in a log file whose path is printed at the end.
"""

import argparse
import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from paribus.engine.features.sidecar_asr import PROTOCOL, SidecarProcess


class _Answer(BaseModel):
    """What every answer has; the rest of the protocol's fields are checked by subclasses."""

    model_config = ConfigDict(extra="allow")

    ok: bool


class _Engine(BaseModel):
    """`hello.engine`: what does the work."""

    model_config = ConfigDict(extra="allow")

    name: str
    version: str
    commit: str


class _Binding(BaseModel):
    """`hello.binding`: what wraps the engine, when something does."""

    model_config = ConfigDict(extra="allow")

    name: str
    version: str


class _Hello(_Answer):
    """A `hello` answer."""

    protocol: int
    sample_rate: int = Field(gt=0)
    workers: int = Field(ge=1)
    languages: list[str]
    forces_language: bool
    engine: _Engine
    binding: _Binding | None
    ctx_params: dict[str, Any]


class _Segment(BaseModel):
    """One segment of a `run` answer."""

    model_config = ConfigDict(extra="allow")

    t0: float = Field(ge=0)
    t1: float = Field(ge=0)
    text: str


class _Run(_Answer):
    """A successful `run` answer."""

    id: int
    engine_ms: float = Field(ge=0)
    params: dict[str, Any]
    segments: list[_Segment]


class _Refusal(_Answer):
    """A refused request: not ok, and why."""

    error: str = Field(min_length=1)


# One step of the walk: given the sidecar and what earlier steps found, return "" if it
# passed or the reason it failed.
type _Step = Callable[[SidecarProcess, dict[str, Any]], str]


def _parse[M: BaseModel](model: type[M], answer: dict[str, Any]) -> M | str:
    """The answer as `model`, or a one-line reason it is not one."""
    try:
        return model.model_validate(answer)
    except ValidationError as error:
        first = error.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "answer"
        return f"{where}: {first['msg']} (got {answer})"


def _hello(sidecar: SidecarProcess, found: dict[str, Any], timeout_s: float) -> str:
    """Step 1: a complete hello at our protocol version; keeps it for the later steps."""
    hello = _parse(_Hello, sidecar.request({"op": "hello", "protocol": PROTOCOL}, None, timeout_s))
    if isinstance(hello, str):
        return hello
    if not hello.ok or hello.protocol != PROTOCOL:
        return f"wanted ok and protocol {PROTOCOL}, got ok={hello.ok} protocol={hello.protocol}"
    found["hello"] = hello
    return ""


def _run(sidecar: SidecarProcess, found: dict[str, Any], args: argparse.Namespace) -> str:
    """Step 2: one second of a 440 Hz tone, language forced when it can be."""
    hello: _Hello = found["hello"]
    rate = hello.sample_rate
    tone = (0.1 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)).astype(np.float32)
    params: dict[str, Any] = {}
    if hello.forces_language and hello.languages:
        language = "en" if "en" in hello.languages else hello.languages[0]
        params[args.language_param] = language
    request = {"op": "run", "id": 1, "n_samples": rate, "params": params}
    answer = _parse(_Run, sidecar.request(request, tone, args.timeout))
    if isinstance(answer, str):
        return answer
    if not answer.ok or answer.id != 1:
        return f"wanted ok and id 1, got ok={answer.ok} id={answer.id}"
    missing = {key: value for key, value in params.items() if answer.params.get(key) != value}
    if missing:
        return f"the applied params do not echo {missing}: {answer.params}"
    return ""


def _refusal(sidecar: SidecarProcess, found: dict[str, Any], timeout_s: float) -> str:
    """Step 3: an unknown setting is refused, and the sidecar lives on."""
    rate = found["hello"].sample_rate
    request = {"op": "run", "id": 2, "n_samples": rate, "params": {"paribus_no_such_setting": 1}}
    answer = sidecar.request(request, np.zeros(rate, np.float32), timeout_s)
    if answer.get("ok"):
        return "an unknown setting was accepted: a typo in a grid would go unnoticed"
    refusal = _parse(_Refusal, answer)
    if isinstance(refusal, str):
        return refusal
    again = sidecar.request({"op": "hello", "protocol": PROTOCOL}, None, timeout_s)
    return "" if again.get("ok") else f"hello after the refusal failed: {again}"


def _shutdown(sidecar: SidecarProcess, timeout_s: float) -> str:
    """Step 4: shutdown is answered and the process exits cleanly."""
    answer = sidecar.request({"op": "shutdown"}, None, timeout_s)
    code = sidecar.close()
    if not answer.get("ok"):
        return f"shutdown was not ok: {answer}"
    return "" if code == 0 else f"exited with code {code}, wanted 0"


def check(command: Sequence[str], args: argparse.Namespace, log: Path) -> bool:
    """Walk the sidecar through the protocol, print each step, return whether all passed."""
    sidecar = SidecarProcess(command, log)
    found: dict[str, Any] = {}
    steps: list[tuple[str, Callable[[], str]]] = [
        ("hello", lambda: _hello(sidecar, found, args.timeout)),
        ("run", lambda: _run(sidecar, found, args)),
        ("unknown setting refused", lambda: _refusal(sidecar, found, args.timeout)),
        ("shutdown", lambda: _shutdown(sidecar, args.timeout)),
    ]
    passed = True
    for name, step in steps:
        try:
            reason = step()
        except (TimeoutError, RuntimeError) as error:
            reason = str(error)
        print(f"{'PASS' if not reason else 'FAIL'}  {name}{': ' + reason if reason else ''}")
        if reason:
            passed = False
            break  # later steps need this one
    sidecar.close()
    return passed


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line, run the check, and return the exit code."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("--language-param", default="language", help="the engine's name for it")
    parser.add_argument("--timeout", type=float, default=300.0, help="seconds per answer")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="the sidecar, after --")
    args = parser.parse_args(argv)
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("give the sidecar's command after --")
    handle, name = tempfile.mkstemp(prefix="paribus-sidecar-check-", suffix=".log")
    os.close(handle)
    log = Path(name)
    passed = check(command, args, log)
    print(f"sidecar log: {log}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
