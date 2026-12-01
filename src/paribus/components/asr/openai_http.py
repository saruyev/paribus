"""A transcription server with OpenAI's API: the `openai-http` ASR type.

Many servers speak `POST /v1/audio/transcriptions`: vLLM (Voxtral, Whisper and other
models it serves), whisper.cpp's server, speaches, or your own service. This type sends
each channel to one as a WAV file and reads the answer, so the model is measured the way
it is served, server and network included: the time is the round trip, nothing less.

What comes back depends on the server and on `response_format`. `verbose_json` gives
the language and timed segments, with Whisper-style signals (`avg_logprob`,
`no_speech_prob`, `compression_ratio`) where the server has them; plain `json` gives the
text alone. Which server returns which signal is itself something the benchmark shows.

The API key, if the server wants one, is read from the environment variable
`api_key_env` names; it never sits in a config or a result.
"""

import io
import os
import wave
from collections.abc import Mapping, Sequence
from typing import Any, Literal
from urllib.parse import urlsplit

import numpy as np
from pydantic import Field

from paribus.components.asr import AsrConfig, check_language, register_asr
from paribus.components.asr.signals import register_signals
from paribus.components.asr.whisper_common import WHISPER_SEGMENT_SIGNALS, code_for_name
from paribus.engine.audio import AudioData, Samples, per_channel
from paribus.engine.types import TextSegment, Transcript

# The segment fields kept as signals, under the names OpenAI's verbose_json gives them.
_SEGMENT_SIGNALS = tuple(spec.name for spec in WHISPER_SEGMENT_SIGNALS)


class OpenAiHttpConfig(AsrConfig):
    """Settings of a model behind an OpenAI-compatible transcription server.

    Attributes:
        base_url: The API's root, `/v1` included: `http://localhost:8000/v1`.
        model: The model name the server knows the model by.
        api_key_env: Name of the environment variable holding the API key; None sends
            none, as local servers want.
        timeout_s: How long one request may take, in seconds.
        response_format: `verbose_json` (language, segments, signals) or `json` (text).
        options: Further form fields, by the server's names (`temperature`, `prompt`,
            vLLM's own ones), sent as they are.
        server_notes: What you know about the server that the API does not tell: its
            own VAD, decoding defaults, engine version (`{vad: silero, temperature: 0}`).
            Reported as you wrote it, marked as declared, never checked.
    """

    type: Literal["openai-http"] = "openai-http"
    base_url: str
    model: str
    api_key_env: str | None = None
    timeout_s: float = Field(default=600.0, gt=0)
    response_format: Literal["verbose_json", "json"] = "verbose_json"
    server_notes: dict[str, Any] = Field(default_factory=dict)


def wav_bytes(samples: Samples, sample_rate: int) -> bytes:
    """One channel as a 16-bit PCM WAV file, the format every server reads.

    Samples are clipped to [-1, 1]; 16 bits is how test sets are stored, so nothing
    audible is lost.
    """
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm.tobytes())
    return buffer.getvalue()


def form_fields(fields: Mapping[str, Any]) -> dict[str, str | list[str]]:
    """Form values as the API reads them: booleans as `true`/`false`, lists repeated."""

    def text(value: Any) -> str:
        """One value as form text."""
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    return {
        key: [text(item) for item in value] if isinstance(value, list) else text(value)
        for key, value in fields.items()
        if value is not None
    }


def read_answer(body: Mapping[str, Any], duration: float) -> Transcript:
    """The server's answer as a transcript: its segments, or its text as one segment.

    A language comes as a code or, as OpenAI's API gives it, as Whisper's English name.
    """
    segments = [_segment(raw, duration) for raw in body.get("segments") or []]
    text = str(body.get("text", "")).strip()
    if not segments and text:
        segments = [TextSegment(start=0.0, end=duration, text=text)]
    return Transcript(
        text=text,
        segments=[segment for segment in segments if segment.text],
        language=_language(body.get("language")),
    )


def _segment(raw: Mapping[str, Any], duration: float) -> TextSegment:
    """One answer segment, its signals under the server's names."""
    start = float(raw.get("start") or 0.0)
    end = raw.get("end")
    return TextSegment(
        start=start,
        end=max(duration if end is None else float(end), start),
        text=str(raw.get("text", "")).strip(),
        signals={key: float(raw[key]) for key in _SEGMENT_SIGNALS if raw.get(key) is not None},
    )


def _language(value: Any) -> str | None:
    """A language as an ISO 639-1 code, whether the server sent a code or a name."""
    if not value:
        return None
    name = str(value).strip().lower()
    return name if len(name) == 2 and name.isalpha() else code_for_name(name)


class OpenAiHttpAsr:
    """A model behind an OpenAI-compatible server, one channel per request."""

    def __init__(self, config: OpenAiHttpConfig, client: Any, server: str) -> None:
        """Keep an open client; `load_openai_http` builds one from the config.

        Args:
            config: The model's settings.
            client: An `httpx.Client` on `base_url`, the key in its headers if any.
            server: The server's version, as it reports it, or `unknown`.
        """
        self._config = config
        self._client: Any = client
        self._server = server

    @property
    def languages(self) -> Sequence[str]:
        """The configured languages: the served model's, as its authors state them."""
        return self._config.languages

    @property
    def forces_language(self) -> bool:
        """The API takes a `language` field."""
        return True

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """Send every channel at its own rate; the server resamples as it needs."""
        check_language(self, language)
        rate = audio.sample_rate
        return per_channel(audio, rate, lambda samples: self._one(samples, rate, language))

    def runtime(self) -> dict[str, str]:
        """The server's host, its version and the model name; never the key."""
        return {
            "framework": "openai-http",
            "host": urlsplit(self._config.base_url).netloc,
            "server": self._server,
            "model": self._config.model,
        }

    def settings(self) -> dict[str, Any]:
        """The form fields every request sends, `options` included, and the timeout.

        What the server applies on top (its own VAD, decoding defaults) the API does not
        report, so `server_defaults` says it is unknown, and `server_notes.*` carries
        what the config declares about it. Two rows of one weights behind different
        servers are therefore not the same runtime, whatever their fields say.
        """
        notes = {f"server_notes.{key}": value for key, value in self._config.server_notes.items()}
        return (
            self._fields() | {"timeout_s": self._config.timeout_s, "server_defaults": "unknown"}
        ) | notes

    def close(self) -> None:
        """Close the connection."""
        if self._client is not None:
            self._client.close()
        self._client = None

    def _fields(self) -> dict[str, Any]:
        """The form fields of every request, before the language."""
        config = self._config
        return {"model": config.model, "response_format": config.response_format} | dict(
            config.options
        )

    def _one(self, samples: Samples, sample_rate: int, language: str | None) -> Transcript:
        """One channel, one request.

        Raises:
            RuntimeError: If the model was closed, or the server answers with an error.
        """
        if self._client is None:
            raise RuntimeError("this openai-http model was closed")
        response = self._client.post(
            "audio/transcriptions",
            data=form_fields(self._fields() | {"language": language}),
            files={"file": ("audio.wav", wav_bytes(samples, sample_rate), "audio/wav")},
        )
        if response.status_code >= 400:
            raise RuntimeError(f"server answered {response.status_code}: {response.text[:500]}")
        return read_answer(response.json(), samples.shape[0] / sample_rate)


def load_openai_http(config: OpenAiHttpConfig) -> OpenAiHttpAsr:
    """Open a client on the server and ask its version once, here.

    Raises:
        KeyError: If `api_key_env` names a variable that is not set.
    """
    import httpx

    headers = {}
    if config.api_key_env:
        headers["Authorization"] = f"Bearer {os.environ[config.api_key_env]}"
    base = config.base_url.rstrip("/") + "/"
    client = httpx.Client(base_url=base, headers=headers, timeout=config.timeout_s)
    return OpenAiHttpAsr(config, client, server_version(client, base))


def server_version(client: Any, base_url: str) -> str:
    """The version a server reports at `/version` beside its API root, or `unknown`.

    vLLM answers there; the API itself has no such call, so a server may well not answer.
    """
    import httpx

    root = base_url.rstrip("/").removesuffix("/v1")
    try:
        response = client.get(f"{root}/version", timeout=5.0)
        body = response.json() if response.status_code == 200 else {}
    except (httpx.HTTPError, ValueError):  # no answer, or not JSON
        return "unknown"
    return str(body.get("version", "unknown")) if isinstance(body, dict) else "unknown"


register_asr("openai-http", OpenAiHttpConfig, load_openai_http)
# The names are set by the answer format, whatever server sends them; whether a server
# fills them with anything useful is measured, not assumed.
register_signals("openai-http", WHISPER_SEGMENT_SIGNALS)
