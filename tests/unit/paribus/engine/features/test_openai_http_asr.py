"""Tests for the openai-http ASR type, against a fake server on localhost."""

import email
import email.policy
import io
import json
import threading
import wave
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import numpy as np
import pytest

from paribus.engine.audio import AudioData
from paribus.engine.features.asr import build_asr
from paribus.engine.features.openai_http_asr import (
    OpenAiHttpAsr,
    form_fields,
    read_answer,
    wav_bytes,
)


class _Server:
    """A fake transcription server: logs requests, answers with what a test sets."""

    def __init__(self) -> None:
        """No requests yet; a verbose answer in Spanish, a version at `/version`."""
        self.requests: list[dict[str, Any]] = []
        self.answer: dict[str, Any] = {
            "text": " hola mundo ",
            "language": "spanish",
            "segments": [
                {"start": 0.0, "end": 1.0, "text": " hola", "avg_logprob": -0.2},
                {"start": 1.0, "end": None, "text": " mundo", "no_speech_prob": 0.1},
            ],
        }
        self.status = 200
        self.version: dict[str, Any] | None = {"version": "0.11.0"}


@pytest.fixture
def server() -> Iterator[tuple[_Server, str]]:
    """The fake server running, and its API root."""
    state = _Server()

    class Handler(BaseHTTPRequestHandler):
        """Answers `POST /v1/audio/transcriptions` and `GET /version`."""

        def do_GET(self) -> None:
            """The version, or 404 when the test took it away."""
            if self.path != "/version" or state.version is None:
                self._send(404, {"error": "no"})
                return
            self._send(200, state.version)

        def do_POST(self) -> None:
            """Parse the multipart form, log it, answer."""
            body = self.rfile.read(int(self.headers["Content-Length"]))
            head = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode()
            form = email.message_from_bytes(head + body, policy=email.policy.HTTP)
            fields: dict[str, Any] = {}
            for part in form.iter_parts():
                name = part.get_param("name", header="content-disposition")
                payload = part.get_payload(decode=True)
                fields[str(name)] = payload if part.get_filename() else payload.decode()
            auth = self.headers.get("Authorization")
            state.requests.append({"path": self.path, "fields": fields, "auth": auth})
            self._send(state.status, state.answer)

        def _send(self, status: int, body: dict[str, Any]) -> None:
            """One JSON answer."""
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            """Quiet."""

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, args=(0.05,), daemon=True)
    thread.start()
    yield state, f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()
    httpd.server_close()


def _asr(base_url: str, **fields: Any) -> OpenAiHttpAsr:
    """An openai-http model on `base_url`."""
    raw = {"type": "openai-http", "base_url": base_url, "model": "voxtral", "languages": ["es"]}
    asr = build_asr(raw | fields)
    assert isinstance(asr, OpenAiHttpAsr)
    return asr


def _audio(channels: int = 1, rate: int = 8000) -> AudioData:
    """Two seconds of quiet noise."""
    samples = np.full((channels, 2 * rate), 0.25, dtype=np.float32)
    return AudioData(samples=samples, sample_rate=rate)


def test_each_channel_is_one_request_at_its_own_rate(server: tuple[_Server, str]) -> None:
    """Two channels, two requests, each a mono WAV at the audio's own rate."""
    state, url = server
    asr = _asr(url)
    transcripts = asr.transcribe(_audio(channels=2, rate=8000), "es")

    assert len(transcripts) == len(state.requests) == 2
    request = state.requests[0]
    assert request["path"] == "/v1/audio/transcriptions"
    fields = request["fields"]
    assert (fields["model"], fields["response_format"], fields["language"]) == (
        "voxtral",
        "verbose_json",
        "es",
    )
    with wave.open(io.BytesIO(fields["file"])) as sent:
        assert (sent.getnchannels(), sent.getframerate(), sent.getnframes()) == (1, 8000, 16000)
    assert request["auth"] is None


def test_the_answer_keeps_segments_signals_and_the_language(
    server: tuple[_Server, str],
) -> None:
    """Whisper's language name comes back as a code; an open end closes at the clip end."""
    _, url = server
    [transcript] = _asr(url).transcribe(_audio())
    assert (transcript.text, transcript.language) == ("hola mundo", "es")
    segments = transcript.segments or []
    assert [(s.start, s.end, s.text) for s in segments] == [(0.0, 1.0, "hola"), (1.0, 2.0, "mundo")]
    assert [s.signals for s in segments] == [{"avg_logprob": -0.2}, {"no_speech_prob": 0.1}]


def test_told_nothing_no_language_field_is_sent(server: tuple[_Server, str]) -> None:
    """Auto leaves the language to the server: the field is left out, not sent empty."""
    state, url = server
    _asr(url).transcribe(_audio())
    assert "language" not in state.requests[0]["fields"]


def test_options_go_as_form_fields_and_show_in_settings(server: tuple[_Server, str]) -> None:
    """Booleans as `true`/`false`; settings are what every request sends."""
    state, url = server
    asr = _asr(url, options={"temperature": 0.0, "stream": False}, timeout_s=30)
    asr.transcribe(_audio())
    fields = state.requests[0]["fields"]
    assert (fields["temperature"], fields["stream"]) == ("0.0", "false")
    assert asr.settings() == {
        "model": "voxtral",
        "response_format": "verbose_json",
        "temperature": 0.0,
        "stream": False,
        "timeout_s": 30,
        "server_defaults": "unknown",
    }


def test_declared_server_notes_are_reported_as_declared(server: tuple[_Server, str]) -> None:
    """What the config says about the server shows up, marked as notes, unsent."""
    state, url = server
    asr = _asr(url, server_notes={"vad": "silero", "temperature": 0})
    asr.transcribe(_audio())
    settings = asr.settings()
    assert (settings["server_notes.vad"], settings["server_notes.temperature"]) == ("silero", 0)
    assert "vad" not in state.requests[0]["fields"]


def test_the_key_comes_from_the_environment_and_never_into_runtime(
    server: tuple[_Server, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The key goes in the header; runtime() shows the host and server version only."""
    state, url = server
    monkeypatch.setenv("PARIBUS_TEST_KEY", "sk-test")
    asr = _asr(url, api_key_env="PARIBUS_TEST_KEY")
    asr.transcribe(_audio())
    assert state.requests[0]["auth"] == "Bearer sk-test"
    runtime = asr.runtime()
    assert runtime["server"] == "0.11.0"
    assert runtime["host"] == url.split("//")[1].removesuffix("/v1")
    assert "sk-test" not in json.dumps(runtime | asr.settings())


def test_a_missing_key_variable_fails_at_load(server: tuple[_Server, str]) -> None:
    """A key variable that is not set is an error before any request."""
    _, url = server
    with pytest.raises(KeyError):
        _asr(url, api_key_env="PARIBUS_TEST_KEY_NOT_SET")


def test_a_server_without_version_is_unknown(server: tuple[_Server, str]) -> None:
    """The API has no version call, so a 404 there is fine."""
    state, url = server
    state.version = None
    assert _asr(url).runtime()["server"] == "unknown"


def test_a_server_error_is_raised_with_its_answer(server: tuple[_Server, str]) -> None:
    """An error answer is not a transcript: it stops the run with the server's words."""
    state, url = server
    state.status, state.answer = 400, {"error": "language not supported"}
    with pytest.raises(RuntimeError, match=r"400.*language not supported"):
        _asr(url).transcribe(_audio())


def test_a_closed_model_sends_nothing(server: tuple[_Server, str]) -> None:
    """After `close`, requests are refused."""
    state, url = server
    asr = _asr(url)
    asr.close()
    with pytest.raises(RuntimeError, match="closed"):
        asr.transcribe(_audio())
    assert state.requests == []


def test_plain_json_is_the_text_as_one_segment() -> None:
    """No segments: the text spans the whole clip; a code language stays a code."""
    transcript = read_answer({"text": " hi ", "language": "EN"}, 3.0)
    assert transcript.text == "hi"
    assert [(s.start, s.end) for s in transcript.segments or []] == [(0.0, 3.0)]
    assert transcript.language == "en"
    assert read_answer({"text": ""}, 1.0).segments == []


def test_form_fields_repeat_lists_and_drop_none() -> None:
    """Lists become repeated fields, as `timestamp_granularities[]` wants."""
    assert form_fields({"a": ["word", "segment"], "b": None, "c": 1}) == {
        "a": ["word", "segment"],
        "c": "1",
    }


def test_wav_bytes_clip_to_16_bits() -> None:
    """Out-of-range samples are clipped, not wrapped."""
    raw = wav_bytes(np.array([2.0, -2.0, 0.0], dtype=np.float32), 16000)
    with wave.open(io.BytesIO(raw)) as read:
        frames = np.frombuffer(read.readframes(3), dtype="<i2")
    assert frames.tolist() == [32767, -32767, 0]
