"""Tests for the sidecar ASR type, on a fake sidecar written in Python: no engine."""

import io
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

from paribus.engine.audio import AudioData
from paribus.engine.features.asr import build_asr
from paribus.engine.features.sidecar_asr import (
    SidecarAsr,
    SidecarProcess,
    encode_frame,
    read_frame,
)

# A sidecar in a few lines: answers `run` with the sample count it read, `hang` never,
# `die` by exiting, and `shutdown` with ok.
_FAKE = r"""
import json, struct, sys, time
def read(n):
    data = sys.stdin.buffer.read(n)
    return data if len(data) == n else None
while (header := read(4)) is not None:
    message = json.loads(read(struct.unpack("<I", header)[0]))
    op = message["op"]
    if op == "run":
        read(4 * message["n_samples"])
        answer = {"ok": True, "id": message["id"], "n": message["n_samples"]}
    elif op == "hang":
        time.sleep(60)
    elif op == "die":
        sys.exit(3)
    else:
        answer = {"ok": True}
    payload = json.dumps(answer).encode()
    sys.stdout.buffer.write(struct.pack("<I", len(payload)) + payload)
    sys.stdout.buffer.flush()
    if op == "shutdown":
        break
"""


@pytest.fixture
def fake(tmp_path: Path) -> SidecarProcess:
    """The fake sidecar, running."""
    return SidecarProcess([sys.executable, "-c", _FAKE], tmp_path / "sidecar.log")


def test_a_frame_is_length_json_then_little_endian_floats() -> None:
    """The bytes are exactly what the protocol says."""
    frame = encode_frame({"op": "run"}, np.array([1.0, -0.5], dtype=np.float32))
    assert frame == struct.pack("<I", 13) + b'{"op": "run"}' + struct.pack("<2f", 1.0, -0.5)


def test_reading_frames_stops_cleanly_or_says_it_was_cut() -> None:
    """A clean end is None; an end inside a frame is an error."""
    stream = io.BytesIO(struct.pack("<I", 2) + b"{}")
    assert read_frame(stream) == {}
    assert read_frame(stream) is None
    with pytest.raises(EOFError):
        read_frame(io.BytesIO(struct.pack("<I", 10) + b"{}"))
    with pytest.raises(ValueError, match="JSON object"):
        read_frame(io.BytesIO(struct.pack("<I", 2) + b"[]"))


def test_requests_are_answered_and_shutdown_exits_cleanly(fake: SidecarProcess) -> None:
    """A run's samples arrive whole; close() shuts it down with exit code 0."""
    samples = np.zeros(1600, dtype=np.float32)
    answer = fake.request({"op": "run", "id": 1, "n_samples": 1600}, samples, timeout_s=10)
    assert answer == {"ok": True, "id": 1, "n": 1600}
    assert fake.close() == 0
    assert fake.close() == 0  # twice is fine


def test_a_silent_sidecar_times_out_and_is_killed_on_close(fake: SidecarProcess) -> None:
    """No answer in time is a TimeoutError; close() does not wait forever for it."""
    with pytest.raises(TimeoutError):
        fake.request({"op": "hang"}, None, timeout_s=0.2)
    assert fake.close(grace_s=0.5) != 0


def test_a_dead_sidecar_is_reported_with_its_exit_code_and_log(fake: SidecarProcess) -> None:
    """Every request after the crash says it exited and where its log is."""
    for _ in range(2):
        with pytest.raises(RuntimeError, match=r"exited with code 3; its log is .*sidecar\.log"):
            fake.request({"op": "die"}, None, timeout_s=10)
    assert fake.close() == 3


# An engine sidecar: hello in whisper.cpp's codes, and runs answered with one segment
# whose language and settings echo the request.
_ENGINE = r"""
import json, struct, sys
def read(n):
    data = sys.stdin.buffer.read(n)
    return data if len(data) == n else None
def send(answer):
    payload = json.dumps(answer).encode()
    sys.stdout.buffer.write(struct.pack("<I", len(payload)) + payload)
    sys.stdout.buffer.flush()
protocol = int(sys.argv[1])
while (header := read(4)) is not None:
    message = json.loads(read(struct.unpack("<I", header)[0]))
    if message["op"] == "hello":
        send({"ok": True, "protocol": protocol, "sample_rate": 16000, "workers": 1,
              "languages": ["en", "es", "jw", "haw"], "forces_language": True,
              "engine": {"name": "whisper.cpp", "version": "1.9.6", "commit": "abc",
                         "build_flags": ["GGML_CUDA=ON"], "backends": ["CPU", "CUDA0"]},
              "binding": None, "model": {"path": "m.bin"}, "ctx_params": {"use_gpu": True}})
    elif message["op"] == "run":
        n = message["n_samples"]
        read(4 * n)
        params = message["params"]
        if "beem" in params:
            send({"ok": False, "id": message["id"], "error": "unknown parameter 'beem'"})
            continue
        tokens = [{"text": "[_BEG_]", "p": 1.0, "plog": 0.0, "special": True},
                  {"text": " Hola", "p": 0.5, "plog": -0.5, "special": False},
                  {"text": " mundo", "p": 0.9, "plog": -0.1, "special": False}]
        send({"ok": True, "id": message["id"], "engine_ms": 12.5, "state_ms": 3.0,
              "language": params.get("language"), "params": {"no_context": True, **params},
              "segments": [{"t0": 0.0, "t1": n / 16000, "text": " Hola mundo ",
                            "no_speech_prob": 0.05, "tokens": tokens},
                           {"t0": 1.0, "t1": 0.5, "text": "  ", "tokens": []}]})
    else:
        send({"ok": True})
        break
"""


def _engine(tmp_path: Path, protocol: int = 1, **fields: object) -> SidecarAsr:
    """The engine sidecar built through the registry, as a grid would build it."""
    command = [sys.executable, "-c", _ENGINE, str(protocol)]
    raw = {"type": "sidecar", "command": command, "log": str(tmp_path / "log.txt")}
    asr = build_asr(raw | fields)
    assert isinstance(asr, SidecarAsr)
    return asr


def _mono(frames: int, rate: int = 16000) -> AudioData:
    """Silent mono audio."""
    return AudioData(samples=np.zeros((1, frames), dtype=np.float32), sample_rate=rate)


def test_languages_come_from_hello_in_iso_codes(tmp_path: Path) -> None:
    """Engine codes map back through `language_codes`; non-ISO ones are left out."""
    asr = _engine(tmp_path, language_codes={"jv": "jw"})
    assert list(asr.languages) == ["en", "es", "jv"]
    assert asr.forces_language
    asr.close()


def test_a_language_the_sidecar_lacks_fails_at_load(tmp_path: Path) -> None:
    """Asking for French from an engine that says it has none is refused up front."""
    with pytest.raises(ValueError, match="does not know"):
        _engine(tmp_path, languages=["fr"])


def test_another_protocol_version_is_refused(tmp_path: Path) -> None:
    """A sidecar speaking protocol 2 is shut down and named in the error."""
    with pytest.raises(RuntimeError, match="speaks protocol 2"):
        _engine(tmp_path, protocol=2)


def test_a_run_becomes_segments_signals_and_timing(tmp_path: Path) -> None:
    """Text is trimmed, empty segments dropped, avg_logprob over text tokens only."""
    asr = _engine(tmp_path, language_codes={"jv": "jw"})
    [transcript] = asr.transcribe(_mono(8000, rate=8000), "jv")
    asr.close()

    assert transcript.text == "Hola mundo"
    assert transcript.language == "jv"  # the engine said `jw`
    assert transcript.signals == {"engine_ms": 12.5, "state_ms": 3.0}
    [segment] = transcript.segments or []
    assert segment.end == pytest.approx(1.0)  # resampled to 16 kHz: 16000 samples
    assert segment.signals["no_speech_prob"] == pytest.approx(0.05)
    assert segment.signals["avg_logprob"] == pytest.approx(-0.3)


def test_options_and_language_reach_the_engine_and_settings_show_what_it_applied(
    tmp_path: Path,
) -> None:
    """Options go as they are, the language under its engine name; auto sends none."""
    asr = _engine(tmp_path, options={"strategy": "beam"}, language_codes={"jv": "jw"})
    assert asr.settings() == {"ctx.use_gpu": True, "strategy": "beam"}
    asr.transcribe(_mono(160), "jv")
    assert asr.settings() == {
        "ctx.use_gpu": True,
        "strategy": "beam",
        "no_context": True,
        "language": "jw",
    }
    asr.transcribe(_mono(160))
    assert "language" not in asr.settings()
    asr.close()


def test_a_refused_request_raises_with_the_engine_s_reason(tmp_path: Path) -> None:
    """A typo in the options is the engine's error, word for word."""
    asr = _engine(tmp_path, options={"beem": 5})
    with pytest.raises(RuntimeError, match="unknown parameter 'beem'"):
        asr.transcribe(_mono(160))
    asr.close()


def test_runtime_describes_the_build_and_close_is_final(tmp_path: Path) -> None:
    """runtime() flattens hello; after close() nothing works but close() itself."""
    asr = _engine(tmp_path)
    runtime = asr.runtime()
    assert (runtime["engine"], runtime["version"], runtime["commit"]) == (
        "whisper.cpp",
        "1.9.6",
        "abc",
    )
    assert (runtime["build_flags"], runtime["backends"]) == ("GGML_CUDA=ON", "CPU,CUDA0")
    assert runtime["binding"] == "none"
    assert runtime["log"].endswith("log.txt")
    asr.close()
    asr.close()
    with pytest.raises(RuntimeError, match="closed"):
        asr.transcribe(_mono(160))
