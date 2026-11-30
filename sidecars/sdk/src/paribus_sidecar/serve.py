"""The request loop of a Python sidecar: you write the engine, this speaks the protocol.

An engine is any object with `hello`, `run` and `close` (see `Engine`). `run_sidecar`
does the rest:

- it takes stdout for frames before your engine loads, so a library that prints (NeMo,
  tqdm, a C extension writing to fd 1) lands in stderr, the run's log, and never
  corrupts a frame;
- it answers `hello` with the protocol version, `shutdown` with ok, and anything it
  does not know with an error;
- a `RequestError` from `run` is refused and the process lives on, as the protocol
  wants for an unknown setting; any other exception is refused too, with its traceback
  in the log;
- exit codes: 0 after `shutdown` or a clean end of input, 1 if the engine fails to load,
  2 if the input is cut inside a request.

`engine_ms` is the engine's to measure, around the engine call only: `Stopwatch` helps.
Preparing for the request (applying settings, as NeMo's `change_decoding_strategy`
does) is not inference and goes in `state_ms`, if you report it.
"""

import os
import sys
import time
import traceback
from array import array
from collections.abc import Callable
from types import TracebackType
from typing import IO, Any, NoReturn, Protocol

from paribus_sidecar.frames import PROTOCOL, read_frame, read_samples, write_frame


class Engine(Protocol):
    """What a sidecar's engine provides; the loop does the protocol around it."""

    def hello(self) -> dict[str, Any]:
        """The `hello` fields this engine answers.

        They are sample_rate, languages, forces_language, engine, binding, model and
        ctx_params. `ok`, `protocol` and `workers` are added by the loop.
        """
        ...

    def run(self, samples: "array[float]", params: dict[str, Any]) -> dict[str, Any]:
        """Transcribe `samples` with the engine's defaults plus `params`.

        Returns the `run` fields: engine_ms, language, params (every setting applied,
        defaults included), segments; state_ms and timings if you have them. `ok` and
        `id` are added by the loop.

        Raises:
            RequestError: For a setting the engine does not have or a bad value.
        """
        ...

    def close(self) -> None:
        """Free the model."""
        ...


class RequestError(Exception):
    """A request the engine refuses, such as an unknown setting; the sidecar lives on."""


class Stopwatch:
    """Milliseconds spent inside a `with` block: `with Stopwatch() as watch: ...`."""

    def __init__(self) -> None:
        """Not started yet."""
        self._start = 0.0
        self.ms = 0.0

    def __enter__(self) -> "Stopwatch":
        """Start timing."""
        self._start = time.perf_counter()
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Stop timing."""
        self.ms = (time.perf_counter() - self._start) * 1000


def claim_stdout() -> IO[bytes]:
    """Keep the real stdout for frames and point fd 1 and `sys.stdout` at stderr.

    Call it before the engine's library is imported: whatever prints after that, from
    Python or from C, goes to the log.
    """
    frames = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return frames


def _hello(engine: Engine, request: dict[str, Any]) -> dict[str, Any]:
    """The answer to `hello`: the protocol's fields, then the engine's."""
    if request.get("protocol") != PROTOCOL:
        return {"ok": False, "error": f"this sidecar speaks protocol {PROTOCOL}"}
    return {"ok": True, "protocol": PROTOCOL, "workers": 1} | engine.hello()


def _run(engine: Engine, request: dict[str, Any], samples: "array[float]") -> dict[str, Any]:
    """The answer to `run`: the engine's result, or why it refused."""
    refused = {"ok": False, "id": request.get("id")}
    try:
        result = engine.run(samples, dict(request.get("params") or {}))
    except RequestError as error:
        return refused | {"error": str(error)}
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        return refused | {"error": f"{type(error).__name__}: {error}"}
    if "engine_ms" not in result:
        return refused | {"error": "the engine reported no engine_ms"}
    return {"ok": True, "id": request.get("id")} | result


def serve(engine: Engine, requests: IO[bytes], answers: IO[bytes]) -> int:
    """Answer requests until `shutdown` or the end of input; return the exit code."""
    while True:
        try:
            request = read_frame(requests)
            if request is None:
                return 0
            op = request.get("op")
            samples = read_samples(requests, int(request["n_samples"])) if op == "run" else None
        except (EOFError, ValueError, KeyError) as error:
            print(f"paribus-sidecar: unreadable request: {error!r}", file=sys.stderr)
            return 2
        if op == "hello":
            write_frame(answers, _hello(engine, request))
        elif samples is not None:
            write_frame(answers, _run(engine, request, samples))
        elif op == "shutdown":
            write_frame(answers, {"ok": True})
            return 0
        else:
            write_frame(answers, {"ok": False, "error": f"unknown op {op!r}"})


def run_sidecar(load: Callable[[], Engine]) -> NoReturn:
    """A sidecar's `main`: claim stdout, load the engine, serve, close, exit.

    `load` imports the engine's library and loads the model; it runs after stdout is
    claimed, so its prints go to the log.
    """
    frames = claim_stdout()
    try:
        engine = load()
    except Exception:
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
    try:
        code = serve(engine, sys.stdin.buffer, frames)
    finally:
        engine.close()
    sys.exit(code)
