"""Write an ASR sidecar for paribus in Python.

A sidecar holds an engine in its own process and answers paribus over stdin/stdout
(docs/sidecar-protocol.md). With this package you write only the engine:

    from paribus_sidecar import RequestError, Stopwatch, run_sidecar

    class MyEngine:
        def hello(self): return {"sample_rate": 16000, "languages": ["en"], ...}
        def run(self, samples, params):
            with Stopwatch() as watch:
                text = model.transcribe(samples)
            return {"engine_ms": watch.ms, "params": params, "segments": [...]}
        def close(self): ...

    run_sidecar(MyEngine)

It has no dependencies, so it goes into any environment, which is the point of a
sidecar: the engine keeps its own.
"""

from paribus_sidecar.frames import PROTOCOL, read_frame, read_samples, write_frame
from paribus_sidecar.serve import (
    Engine,
    RequestError,
    Stopwatch,
    claim_stdout,
    run_sidecar,
    serve,
)

__all__ = [
    "PROTOCOL",
    "Engine",
    "RequestError",
    "Stopwatch",
    "claim_stdout",
    "read_frame",
    "read_samples",
    "run_sidecar",
    "serve",
    "write_frame",
]
