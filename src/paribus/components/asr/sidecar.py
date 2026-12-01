"""An engine in another process: the `sidecar` ASR type.

A sidecar holds an ASR engine in memory and answers over stdin/stdout in the sidecar
protocol (docs/sidecar-protocol.md): whisper.cpp through `ws-sidecar`, your own C++
service, or a Rust, Go or C# binding. paribus does not care what it is written in, so
the engine is measured as it is built and run, with nothing of ours in between.

The engine's own settings go through `options` by the engine's own names, and every
answer says what it applied. Each answer also carries `engine_ms`, timed by the sidecar
around the engine call only, which goes into the transcript's signals; the bench times
the whole round trip itself.
"""

import contextlib
import itertools
import json
import os
import queue
import struct
import subprocess
import tempfile
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any, Literal

from pydantic import Field, field_validator

from paribus.components.asr import (
    AsrConfig,
    check_language,
    register_asr,
    transcribe_channels,
)
from paribus.components.asr.signals import SignalSpec, register_signals
from paribus.components.asr.whisper_common import WHISPER_SEGMENT_SIGNALS
from paribus.engine.audio import AudioData, Samples
from paribus.engine.types import TextSegment, Transcript, normalize_language

PROTOCOL = 1

# The frame header: payload length, 4 bytes, little-endian.
_LENGTH = struct.Struct("<I")


def encode_frame(message: dict[str, Any], samples: Samples | None = None) -> bytes:
    """One request as bytes: the length, the JSON, then any samples as float32 LE."""
    payload = json.dumps(message).encode()
    raw = b"" if samples is None else samples.astype("<f4").tobytes()
    return _LENGTH.pack(len(payload)) + payload + raw


def read_frame(stream: IO[bytes]) -> dict[str, Any] | None:
    """The next answer from `stream`, or None at a clean end of the stream.

    Raises:
        EOFError: If the stream ends in the middle of a frame.
        ValueError: If the payload is not a JSON object.
    """
    header = stream.read(_LENGTH.size)
    if not header:
        return None
    if len(header) < _LENGTH.size:
        raise EOFError("the sidecar's output ended inside a frame header")
    (size,) = _LENGTH.unpack(header)
    payload = stream.read(size)
    if len(payload) < size:
        raise EOFError("the sidecar's output ended inside a frame")
    message = json.loads(payload)
    if not isinstance(message, dict):
        raise ValueError(f"a sidecar answer must be a JSON object, got {payload[:80]!r}")
    return message


# What the reader thread puts in its queue: an answer, or why there are no more.
type _Inbox = queue.Queue[dict[str, Any] | BaseException]


class SidecarProcess:
    """A running sidecar: requests go to its stdin, a thread reads its answers.

    The thread is what makes a timeout possible: a read on a pipe cannot be given one.
    Requests are sent one at a time, each answer read before the next request.
    """

    def __init__(self, command: Sequence[str], log: Path) -> None:
        """Start `command`; its stderr, the engine's own logs, goes to `log`.

        Raises:
            OSError: If the command cannot be started.
        """
        self.log = log
        with log.open("wb") as stderr:  # the child keeps its own handle
            self._process = subprocess.Popen(
                list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr
            )
        self._inbox: _Inbox = queue.Queue()
        self._reader = threading.Thread(target=self._read, name="sidecar-reader", daemon=True)
        self._reader.start()

    def request(
        self, message: dict[str, Any], samples: Samples | None, timeout_s: float | None
    ) -> dict[str, Any]:
        """Send one request and return its answer.

        Raises:
            TimeoutError: If no answer comes within `timeout_s`.
            RuntimeError: If the sidecar has exited or sent something unreadable.
        """
        stdin = self._process.stdin
        assert stdin is not None  # opened as a pipe in __init__
        try:
            stdin.write(encode_frame(message, samples))
            stdin.flush()
        except (BrokenPipeError, ValueError) as error:  # ValueError: stdin already closed
            raise self._gone() from error
        try:
            answer = self._inbox.get(timeout=timeout_s)
        except queue.Empty:
            raise TimeoutError(f"no answer from the sidecar in {timeout_s} s") from None
        if isinstance(answer, BaseException):
            self._inbox.put(answer)  # every later request fails the same way
            raise self._gone() from answer
        return answer

    def close(self, grace_s: float = 5.0) -> int | None:
        """Ask the sidecar to shut down, kill it if it lingers; return its exit code.

        Safe to call more than once and on a sidecar that already died.
        """
        if self._process.poll() is None:
            with contextlib.suppress(TimeoutError, RuntimeError):  # it is killed below
                self.request({"op": "shutdown"}, None, grace_s)
        try:
            code = self._process.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            self._process.kill()
            code = self._process.wait()
        for pipe in (self._process.stdin, self._process.stdout):
            if pipe is not None:
                with contextlib.suppress(OSError):  # unsent bytes to a dead process
                    pipe.close()
        self._reader.join(timeout=grace_s)
        return code

    def _read(self) -> None:
        """The reader thread: every answer into the inbox, then why it stopped."""
        stdout = self._process.stdout
        assert stdout is not None  # opened as a pipe in __init__
        try:
            while (answer := read_frame(stdout)) is not None:
                self._inbox.put(answer)
            self._inbox.put(EOFError("the sidecar closed its output"))
        except (OSError, EOFError, ValueError) as error:
            self._inbox.put(error)

    def _gone(self) -> RuntimeError:
        """The error for a sidecar that cannot answer any more, pointing at its log."""
        code = self._process.poll()
        if code is None:  # its output just ended, so it is exiting: wait for the code
            with contextlib.suppress(subprocess.TimeoutExpired):
                code = self._process.wait(timeout=1.0)
        state = "is not answering" if code is None else f"exited with code {code}"
        return RuntimeError(f"the sidecar {state}; its log is {self.log}")


class SidecarConfig(AsrConfig):
    """Settings of an engine in a sidecar process.

    Attributes:
        command: The sidecar's argv, `~` expanded in every part, e.g. `[ws-sidecar,
            --model, ~/models/ggml-large-v3-turbo.bin]`.
        languages: As in every ASR config, but optional: empty takes the languages the
            sidecar's `hello` reports.
        options: The engine's own settings by the engine's own names, sent with every
            request (for whisper.cpp, `whisper_full_params` fields).
        language_param: The engine's name for the language setting.
        language_codes: ISO 639-1 codes the engine spells differently (`{jv: jw}` for
            whisper.cpp); both ways, for requests and for `hello`'s list.
        startup_timeout_s: How long the sidecar may take to load and say hello.
        request_timeout_s: How long one request may take; None waits for ever.
        log: Where the sidecar's stderr goes; None is a new temporary file.

    `threads` is not passed on: what threads mean is the engine's business, so set them
    in `options` (`n_threads` for whisper.cpp).
    """

    type: Literal["sidecar"] = "sidecar"
    languages: list[str] = Field(default_factory=list)
    command: list[str] = Field(min_length=1)
    language_param: str = "language"
    language_codes: dict[str, str] = Field(default_factory=dict)
    startup_timeout_s: float = Field(default=300.0, gt=0)
    request_timeout_s: float | None = Field(default=None, gt=0)
    log: Path | None = None

    @field_validator("language_codes")
    @classmethod
    def _iso_keys(cls, value: dict[str, str]) -> dict[str, str]:
        """Normalize the ISO side, so `JV` and `jv` are one language."""
        return {normalize_language(iso): code for iso, code in value.items()}


class SidecarAsr:
    """An engine in a sidecar process, one channel per request at its own rate."""

    def __init__(
        self, config: SidecarConfig, process: SidecarProcess, hello: dict[str, Any]
    ) -> None:
        """Keep a started sidecar that said hello; `load_sidecar` builds one.

        Raises:
            ValueError: If the config names languages the sidecar does not know.
        """
        self._config = config
        self._process: SidecarProcess | None = process
        self._hello = hello
        self._languages = _languages(config, hello)
        self.sample_rate = int(hello["sample_rate"])
        self._ids = itertools.count(1)
        self._applied: dict[str, Any] = {}  # what the engine reported on the last request

    @property
    def languages(self) -> Sequence[str]:
        """The configured languages, or all the sidecar reports."""
        return self._languages

    @property
    def forces_language(self) -> bool:
        """Whether the sidecar says its engine can be told the language."""
        return bool(self._hello.get("forces_language", False))

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """Transcribe every channel, one request each, the language forced or not."""
        check_language(self, language)
        return transcribe_channels(audio, self.sample_rate, self._one, language)

    def runtime(self) -> dict[str, str]:
        """The engine and binding as the sidecar describes them, and where its log is."""
        return _runtime(self._hello, self._open().log)

    def settings(self) -> dict[str, Any]:
        """The load-time settings, the options, then what the last request applied."""
        context = {f"ctx.{key}": value for key, value in self._hello.get("ctx_params", {}).items()}
        return context | self._config.options | self._applied

    def close(self) -> None:
        """Shut the sidecar down; it frees its model and exits."""
        if self._process is not None:
            self._process.close()
            self._process = None

    def _open(self) -> SidecarProcess:
        """The running sidecar.

        Raises:
            RuntimeError: If it was closed.
        """
        if self._process is None:
            raise RuntimeError("this sidecar was closed")
        return self._process

    def _one(self, samples: Samples, language: str | None) -> Transcript:
        """One channel, one request.

        Raises:
            RuntimeError: If the sidecar refuses the request or answers another one.
        """
        config = self._config
        params = dict(config.options)
        if language is not None:
            params[config.language_param] = config.language_codes.get(language, language)
        request_id = next(self._ids)
        request = {
            "op": "run",
            "id": request_id,
            "n_samples": int(samples.shape[0]),
            "params": params,
        }
        answer = self._open().request(request, samples, config.request_timeout_s)
        if not answer.get("ok"):
            raise RuntimeError(f"the sidecar refused the request: {answer.get('error')}")
        if answer.get("id") != request_id:
            raise RuntimeError(
                f"asked for request {request_id}, got an answer to {answer.get('id')}"
            )
        self._applied = dict(answer.get("params", {}))
        return transcript_from(answer, config.language_codes)


def transcript_from(answer: dict[str, Any], language_codes: dict[str, str]) -> Transcript:
    """A `run` answer as a transcript: its segments with their signals, and the timing.

    The engine's language code is mapped back to ISO 639-1 through `language_codes`;
    a code that has no ISO form (whisper.cpp's `haw`) leaves the language None.

    Segments keep `no_speech_prob` when the engine gives it, and get `avg_logprob`, the
    mean log probability of their text tokens, when it gives tokens. The transcript's
    signals hold `engine_ms` (and `state_ms` when there is one), timed by the sidecar.
    """
    segments = []
    for raw in answer.get("segments", []):
        text = str(raw.get("text", "")).strip()
        if not text:
            continue
        signals: dict[str, float] = {}
        if raw.get("no_speech_prob") is not None:
            signals["no_speech_prob"] = float(raw["no_speech_prob"])
        logprobs = [float(t["plog"]) for t in raw.get("tokens", []) if not t.get("special")]
        if logprobs:
            signals["avg_logprob"] = sum(logprobs) / len(logprobs)
        start = float(raw["t0"])
        segments.append(
            TextSegment(start=start, end=max(float(raw["t1"]), start), text=text, signals=signals)
        )
    timing: dict[str, float] = {
        key: float(answer[key]) for key in ("engine_ms", "state_ms") if key in answer
    }
    to_iso = {code: iso for iso, code in language_codes.items()}
    language = answer.get("language")
    iso = None
    if isinstance(language, str):
        with contextlib.suppress(ValueError):
            iso = normalize_language(to_iso.get(language, language))
    return Transcript(
        text=" ".join(segment.text for segment in segments),
        segments=segments,
        signals=timing,
        language=iso,
    )


def _languages(config: SidecarConfig, hello: dict[str, Any]) -> list[str]:
    """The languages to offer: the config's, checked against the sidecar's, or the sidecar's.

    The sidecar's codes are the engine's: they are mapped back through `language_codes`,
    and the ones that are not ISO 639-1 (whisper.cpp's `haw`, `yue`) are left out.

    Raises:
        ValueError: If the config names a language the sidecar does not know, or neither
            the config nor the sidecar names any.
    """
    to_iso = {code: iso for iso, code in config.language_codes.items()}
    known = []
    for code in hello.get("languages", []):
        with contextlib.suppress(ValueError):
            known.append(normalize_language(to_iso.get(code, code)))
    if not config.languages:
        if not known:
            raise ValueError("the sidecar reports no languages; list them in `languages`")
        return known
    unknown = [code for code in config.languages if code not in known] if known else []
    if unknown:
        raise ValueError(f"the sidecar does not know {unknown}")
    return list(config.languages)


def _runtime(hello: dict[str, Any], log: Path) -> dict[str, str]:
    """`runtime()` from a hello: the engine, its build, the binding, the model, the log."""
    engine = hello.get("engine", {})
    binding = hello.get("binding") or {}
    return {
        "framework": "sidecar",
        "protocol": str(hello.get("protocol")),
        "engine": str(engine.get("name", "unknown")),
        "version": str(engine.get("version", "unknown")),
        "commit": str(engine.get("commit", "unknown")),
        "build_flags": ",".join(engine.get("build_flags", [])),
        "backends": ",".join(engine.get("backends", [])),
        "system_info": str(engine.get("system_info", "")),
        "binding": f"{binding.get('name')} {binding.get('version')}" if binding else "none",
        "model": str(hello.get("model", {}).get("path", "unknown")),
        "workers": str(hello.get("workers", 1)),
        "log": str(log),
    }


def load_sidecar(config: SidecarConfig) -> SidecarAsr:
    """Start the sidecar and wait for its hello, so the model is loaded before timing.

    Raises:
        OSError: If the command cannot be started.
        TimeoutError: If it does not say hello within `startup_timeout_s`.
        RuntimeError: If it dies, refuses hello, or speaks another protocol version.
    """
    log = config.log
    if log is None:
        handle, name = tempfile.mkstemp(prefix="paribus-sidecar-", suffix=".log")
        os.close(handle)
        log = Path(name)
    command = [os.path.expanduser(part) for part in config.command]
    process = SidecarProcess(command, log)
    try:
        hello = process.request(
            {"op": "hello", "protocol": PROTOCOL}, None, config.startup_timeout_s
        )
        if not hello.get("ok"):
            raise RuntimeError(f"the sidecar refused hello: {hello.get('error')}")
        if hello.get("protocol") != PROTOCOL:
            raise RuntimeError(
                f"the sidecar speaks protocol {hello.get('protocol')}, paribus speaks {PROTOCOL}"
            )
        return SidecarAsr(config, process, hello)
    except BaseException:
        process.close()
        raise


register_asr("sidecar", SidecarConfig, load_sidecar)
# The sidecar protocol fixes these names whatever engine runs behind it: `no_speech_prob`
# as the engine gives it, `avg_logprob` computed here from its tokens, and the timing.
register_signals(
    "sidecar",
    [
        *(s for s in WHISPER_SEGMENT_SIGNALS if s.name in {"avg_logprob", "no_speech_prob"}),
        SignalSpec(
            name="engine_ms",
            level="transcript",
            scale="value",
            higher_is="neutral",
            means="milliseconds the sidecar spent in the engine call, audio in memory",
        ),
        SignalSpec(
            name="state_ms",
            level="transcript",
            scale="value",
            higher_is="neutral",
            means="milliseconds spent preparing the engine for this request, not in engine_ms",
        ),
    ],
)
