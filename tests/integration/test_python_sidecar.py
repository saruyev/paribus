"""A sidecar written with the SDK, driven by paribus's own `sidecar` type and check.

The engine is fake (it writes how many samples it got), but the process, the frames and
stdout are real: the engine prints to stdout from Python and from C level, and paribus
must still read clean frames.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from bench.sidecar_check import main as check_main
from paribus.engine.audio import AudioData
from paribus.engine.features.asr import build_asr
from paribus.engine.features.sidecar_asr import SidecarProcess

_SDK = Path(__file__).parents[2] / "sidecars" / "sdk" / "src"

_ENGINE = r"""
import os, sys
from paribus_sidecar import RequestError, Stopwatch, run_sidecar

class Echo:
    def __init__(self):
        print("loading, like every library does")   # Python's stdout
        os.write(1, b"and a C library too\n")        # fd 1 itself
        if "--fail" in sys.argv:
            raise RuntimeError("no model")
    def hello(self):
        return {"sample_rate": 8000, "languages": ["en", "es"], "forces_language": True,
                "engine": {"name": "echo", "version": "1", "commit": "none"},
                "binding": None, "model": {"path": "echo"}, "ctx_params": {}}
    def run(self, samples, params):
        unknown = set(params) - {"language"}
        if unknown:
            raise RequestError(f"unknown settings {sorted(unknown)}")
        print("decoding")
        with Stopwatch() as watch:
            text = f"{len(samples)} samples"
        return {"engine_ms": watch.ms, "language": params.get("language", "en"),
                "params": {"language": params.get("language")},
                "segments": [{"t0": 0.0, "t1": len(samples) / 8000, "text": text}]}
    def close(self):
        pass

run_sidecar(Echo)
"""


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The command of the fake engine's sidecar, with the SDK importable."""
    script = tmp_path / "echo_sidecar.py"
    script.write_text(_ENGINE, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(_SDK))
    return [sys.executable, str(script)]


def test_paribus_transcribes_through_an_sdk_sidecar(engine: list[str], tmp_path: Path) -> None:
    """Both channels come back, the language goes through, the prints land in the log."""
    asr = build_asr({"type": "sidecar", "command": engine, "log": str(tmp_path / "log")})
    try:
        audio = AudioData(samples=np.zeros((2, 4000), dtype=np.float32), sample_rate=8000)
        transcripts = asr.transcribe(audio, "es")
    finally:
        asr.close()
    assert [t.text for t in transcripts] == ["4000 samples", "4000 samples"]
    assert {t.language for t in transcripts} == {"es"}
    assert "engine_ms" in transcripts[0].signals
    log = (tmp_path / "log").read_text()
    assert "like every library does" in log and "C library" in log and "decoding" in log


def test_an_sdk_sidecar_passes_the_check(engine: list[str]) -> None:
    """hello, a forced run, a refused setting, shutdown: all PASS."""
    assert check_main(["--timeout", "30", "--", *engine]) == 0


def test_an_engine_that_fails_to_load_exits_with_one(engine: list[str], tmp_path: Path) -> None:
    """`hello` finds the process gone with code 1, and its traceback in the log."""
    sidecar = SidecarProcess([*engine, "--fail"], tmp_path / "log")
    with pytest.raises(RuntimeError, match="exited with code 1"):
        sidecar.request({"op": "hello", "protocol": 1}, None, 30)
    sidecar.close()
    assert "RuntimeError: no model" in (tmp_path / "log").read_text()
