"""Tests for the SDK's request loop, on an engine that only counts samples."""

import io
from array import array
from typing import Any

import numpy as np

from paribus.engine.features.sidecar_asr import encode_frame
from paribus.engine.features.sidecar_asr import read_frame as read_answer
from paribus_sidecar import RequestError, Stopwatch, serve


class _Counter:
    """Answers with the number of samples; refuses `bad`, crashes on `crash`."""

    def __init__(self, timed: bool = True) -> None:
        """`timed`: whether `run` reports engine_ms."""
        self.timed = timed
        self.closed = False

    def hello(self) -> dict[str, Any]:
        """A minimal hello."""
        return {"sample_rate": 16000, "languages": ["en"], "forces_language": False}

    def run(self, samples: "array[float]", params: dict[str, Any]) -> dict[str, Any]:
        """The sample count as text."""
        if "bad" in params:
            raise RequestError("no setting `bad`")
        if "crash" in params:
            raise ZeroDivisionError("boom")
        with Stopwatch() as watch:
            text = str(len(samples))
        timing = {"engine_ms": watch.ms} if self.timed else {}
        return timing | {"params": params, "segments": [{"t0": 0, "t1": 1, "text": text}]}

    def close(self) -> None:
        """Remember it was closed."""
        self.closed = True


def _serve(engine: _Counter, *requests: dict[str, Any]) -> tuple[int, list[dict[str, Any]]]:
    """Feed `requests` (runs get as many zeros as they ask for); the code and answers."""
    data = b"".join(
        encode_frame(r, np.zeros(r["n_samples"], dtype=np.float32) if "n_samples" in r else None)
        for r in requests
    )
    out = io.BytesIO()
    code = serve(engine, io.BytesIO(data), out)
    out.seek(0)
    answers = []
    while (answer := read_answer(out)) is not None:
        answers.append(answer)
    return code, answers


def test_hello_adds_the_protocol_and_refuses_another_version() -> None:
    """The engine's fields, plus protocol and workers; protocol 2 is refused."""
    code, [hello, other] = _serve(
        _Counter(), {"op": "hello", "protocol": 1}, {"op": "hello", "protocol": 2}
    )
    assert code == 0
    assert hello == {
        "ok": True,
        "protocol": 1,
        "workers": 1,
        "sample_rate": 16000,
        "languages": ["en"],
        "forces_language": False,
    }
    assert other["ok"] is False


def test_a_run_gets_its_samples_and_its_id_back() -> None:
    """The engine sees all the samples; the answer carries the request's id."""
    _, [answer] = _serve(_Counter(), {"op": "run", "id": 7, "n_samples": 5, "params": {}})
    assert (answer["ok"], answer["id"], answer["segments"][0]["text"]) == (True, 7, "5")


def test_refused_and_crashed_runs_leave_the_sidecar_answering() -> None:
    """A RequestError and a crash are both refused; the next run still works."""
    _, answers = _serve(
        _Counter(),
        {"op": "run", "id": 1, "n_samples": 1, "params": {"bad": 1}},
        {"op": "run", "id": 2, "n_samples": 1, "params": {"crash": 1}},
        {"op": "run", "id": 3, "n_samples": 1, "params": {}},
    )
    assert [a["ok"] for a in answers] == [False, False, True]
    assert answers[0]["error"] == "no setting `bad`"
    assert answers[1]["error"] == "ZeroDivisionError: boom"


def test_a_run_without_engine_ms_is_refused() -> None:
    """Timing is not optional: without it the bench would time our wrapper."""
    _, [answer] = _serve(_Counter(timed=False), {"op": "run", "id": 1, "n_samples": 1})
    assert answer == {"ok": False, "id": 1, "error": "the engine reported no engine_ms"}


def test_shutdown_ends_the_loop_and_unknown_ops_do_not() -> None:
    """An unknown op is an error answer; shutdown answers ok and stops reading."""
    code, answers = _serve(
        _Counter(), {"op": "dance"}, {"op": "shutdown"}, {"op": "hello", "protocol": 1}
    )
    assert code == 0
    assert answers == [{"ok": False, "error": "unknown op 'dance'"}, {"ok": True}]


def test_input_cut_inside_a_run_exits_with_two() -> None:
    """Samples that never come are fatal: the stream is out of step."""
    frame = encode_frame({"op": "run", "id": 1, "n_samples": 10})
    assert serve(_Counter(), io.BytesIO(frame + b"\x00" * 8), io.BytesIO()) == 2
