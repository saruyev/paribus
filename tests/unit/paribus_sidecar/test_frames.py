"""Tests for the SDK's wire format, against paribus's own side of it."""

import io

import numpy as np
import pytest

from paribus.engine.features.sidecar_asr import encode_frame
from paribus.engine.features.sidecar_asr import read_frame as read_answer
from paribus_sidecar.frames import read_frame, read_samples, write_frame


def test_a_request_from_paribus_is_read_with_its_samples() -> None:
    """What paribus encodes, the SDK decodes: the JSON, then the floats."""
    samples = np.array([0.25, -1.0, 0.5], dtype=np.float32)
    stream = io.BytesIO(encode_frame({"op": "run", "n_samples": 3}, samples))
    assert read_frame(stream) == {"op": "run", "n_samples": 3}
    assert list(read_samples(stream, 3)) == [0.25, -1.0, 0.5]
    assert read_frame(stream) is None


def test_an_answer_from_the_sdk_is_read_by_paribus() -> None:
    """What the SDK writes, paribus reads."""
    stream = io.BytesIO()
    write_frame(stream, {"ok": True, "text": "¿qué?"})
    stream.seek(0)
    assert read_answer(stream) == {"ok": True, "text": "¿qué?"}


def test_input_cut_inside_a_frame_or_its_samples_is_an_error() -> None:
    """A clean end is None; an end in the middle is EOFError."""
    whole = encode_frame({"op": "run", "n_samples": 2}, np.zeros(2, dtype=np.float32))
    with pytest.raises(EOFError):
        read_frame(io.BytesIO(whole[:6]))
    stream = io.BytesIO(whole[:-1])
    read_frame(stream)
    with pytest.raises(EOFError, match="after 1"):
        read_samples(stream, 2)


def test_a_payload_that_is_not_an_object_is_refused() -> None:
    """A JSON list is not a request."""
    with pytest.raises(ValueError, match="JSON object"):
        read_frame(io.BytesIO(b"\x02\x00\x00\x00[]"))
