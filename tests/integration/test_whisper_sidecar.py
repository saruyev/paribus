"""The C++ whisper.cpp sidecar speaks the sidecar protocol: built on a stub libwhisper.

Needs a C++20 compiler, CMake and a whisper.cpp checkout (for whisper.h and json.hpp)
in `WHISPER_CPP_DIR`; no model, no GPU and no whisper.cpp build. Skipped otherwise.
"""

import json
import os
import shutil
import struct
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from bench.sidecar_check import main as check_main
from paribus.engine.audio import AudioData
from paribus.engine.features.asr import build_asr

pytestmark = pytest.mark.integration

_SHIM = Path(__file__).resolve().parents[2] / "native" / "whisper_shim"


@pytest.fixture(scope="module")
def sidecar_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`ws-sidecar` built against the stub, once for the module."""
    checkout = os.environ.get("WHISPER_CPP_DIR")
    if not checkout or shutil.which("cmake") is None:
        pytest.skip("needs cmake and WHISPER_CPP_DIR (a whisper.cpp checkout)")
    build = tmp_path_factory.mktemp("ws-stub")
    configure = ["cmake", "-S", str(_SHIM), "-B", str(build), f"-DWHISPER_CPP_DIR={checkout}"]
    subprocess.run([*configure, "-DWS_STUB=ON"], check=True, capture_output=True)
    subprocess.run(["cmake", "--build", str(build)], check=True, capture_output=True)
    return build / "ws-sidecar"


class _Sidecar:
    """The test's own minimal protocol client: frames out, frames in."""

    def __init__(self, binary: Path, *args: str) -> None:
        """Start the sidecar on a dummy model path."""
        self.process = subprocess.Popen(
            [str(binary), "--model", "model.bin", *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

    def send(self, message: dict[str, Any], samples: list[float] | None = None) -> None:
        """Write one frame, and the samples after it for a `run`."""
        assert self.process.stdin is not None
        payload = json.dumps(message).encode()
        raw = struct.pack(f"<{len(samples)}f", *samples) if samples else b""
        self.process.stdin.write(struct.pack("<I", len(payload)) + payload + raw)
        self.process.stdin.flush()

    def receive(self) -> dict[str, Any]:
        """Read one frame."""
        assert self.process.stdout is not None
        (size,) = struct.unpack("<I", self.process.stdout.read(4))
        answer: dict[str, Any] = json.loads(self.process.stdout.read(size))
        return answer

    def close(self) -> int:
        """Shut it down politely and return its exit code."""
        self.send({"op": "shutdown"})
        assert self.receive() == {"ok": True}
        code = self.process.wait(timeout=10)
        for pipe in (self.process.stdin, self.process.stdout):
            if pipe is not None:
                pipe.close()
        return code


@pytest.fixture
def sidecar(sidecar_binary: Path) -> Iterator[_Sidecar]:
    """A running sidecar with three workers, shut down after the test."""
    running = _Sidecar(sidecar_binary, "--workers", "3")
    yield running
    assert running.close() == 0


def test_hello_describes_protocol_audio_and_build(sidecar: _Sidecar) -> None:
    """The handshake says what it speaks, what audio it wants and what it was built from."""
    sidecar.send({"op": "hello", "protocol": 1})
    hello = sidecar.receive()
    assert (hello["ok"], hello["protocol"], hello["sample_rate"]) == (True, 1, 16000)
    assert hello["workers"] == 3 and hello["forces_language"] is True
    assert hello["engine"]["name"] == "whisper.cpp"
    assert hello["engine"]["build_flags"] == ["STUB=ON"]
    assert hello["binding"] is None
    assert hello["ctx_params"]["use_gpu"] is True


def test_parallel_runs_are_all_answered_with_their_settings(sidecar: _Sidecar) -> None:
    """Five runs on three workers come back by id, each echoing what it applied."""
    for request in range(5):
        params = {"language": "zh", "strategy": "beam"}
        message = {"op": "run", "id": request, "n_samples": 1600, "params": params}
        sidecar.send(message, [0.0] * 1600)
    answers = {answer["id"]: answer for answer in (sidecar.receive() for _ in range(5))}

    assert sorted(answers) == [0, 1, 2, 3, 4]
    answer = answers[0]
    assert answer["ok"] and answer["engine_ms"] >= 0 and answer["state_ms"] >= 0
    applied = answer["params"]
    assert (applied["strategy"], applied["beam_search.beam_size"], applied["language"]) == (
        "beam",
        5,
        "zh",
    )
    [segment] = answer["segments"]
    assert (segment["t0"], segment["t1"]) == (0.0, pytest.approx(0.1))
    assert [token["special"] for token in segment["tokens"]] == [True, False]


def test_no_language_means_auto_not_whisper_cpps_english(sidecar: _Sidecar) -> None:
    """The protocol leaves a missing language to the engine; whisper.cpp would say "en"."""
    sidecar.send({"op": "run", "id": 1, "n_samples": 160}, [0.0] * 160)
    assert sidecar.receive()["params"]["language"] == "auto"


def test_half_a_character_in_a_token_is_replaced_not_fatal(sidecar: _Sidecar) -> None:
    """A token holding half of a UTF-8 character still gives valid JSON."""
    sidecar.send({"op": "run", "id": 1, "n_samples": 160}, [0.0] * 160)
    tokens = sidecar.receive()["segments"][0]["tokens"]
    assert tokens[1]["text"] == "�"


def test_bad_requests_are_answered_and_the_sidecar_lives_on(sidecar: _Sidecar) -> None:
    """A typo in a parameter, a wrong type or an unknown op fails that request only."""
    sidecar.send({"op": "run", "id": 1, "n_samples": 1, "params": {"beem": 5}}, [0.0])
    assert sidecar.receive() == {"ok": False, "id": 1, "error": "unknown parameter 'beem'"}
    sidecar.send({"op": "run", "id": 2, "n_samples": 1, "params": {"no_context": 1}}, [0.0])
    assert "wants a boolean" in sidecar.receive()["error"]
    sidecar.send({"op": "dance"})
    assert sidecar.receive() == {"ok": False, "error": "unknown op 'dance'"}
    sidecar.send({"op": "hello", "protocol": 1})
    assert sidecar.receive()["ok"] is True


def test_the_sidecar_asr_type_transcribes_through_it(sidecar_binary: Path, tmp_path: Path) -> None:
    """The `sidecar` type of paribus end to end on the C++ sidecar: hello, run, close."""
    raw = {
        "type": "sidecar",
        "command": [str(sidecar_binary), "--model", "model.bin"],
        "options": {"strategy": "beam"},
        "log": str(tmp_path / "sidecar.log"),
    }
    asr = build_asr(raw)
    audio = AudioData(samples=np.zeros((2, 8000), dtype=np.float32), sample_rate=8000)
    transcripts = asr.transcribe(audio, "zh")
    settings, runtime = asr.settings(), asr.runtime()
    asr.close()

    assert [t.text for t in transcripts] == ["你好", "你好"]  # one per channel
    assert transcripts[0].signals["engine_ms"] >= 0
    assert (settings["strategy"], settings["language"]) == ("beam", "zh")
    assert runtime["engine"] == "whisper.cpp" and runtime["build_flags"] == "STUB=ON"


def test_the_protocol_check_passes_the_cpp_sidecar(sidecar_binary: Path) -> None:
    """The C++ reference passes the same check anyone's sidecar has to pass."""
    assert check_main(["--timeout", "30", "--", str(sidecar_binary), "--model", "m.bin"]) == 0


def test_a_model_that_does_not_load_exits_with_an_error(sidecar_binary: Path) -> None:
    """No model, no sidecar: exit code 1 and the reason on stderr."""
    result = subprocess.run(
        [str(sidecar_binary), "--model", "bad"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 1
    assert "could not load bad" in result.stderr
