"""The sidecar protocol's wire format (docs/sidecar-protocol.md), from the sidecar's side.

Every message is a 4-byte little-endian length and that many bytes of JSON; a `run`
request is followed by its samples, float32 little-endian.
"""

import json
import struct
import sys
from array import array
from typing import IO, Any

PROTOCOL = 1

# The frame header: payload length, 4 bytes, little-endian.
_LENGTH = struct.Struct("<I")


def _read_exact(stream: IO[bytes], size: int) -> bytes:
    """Exactly `size` bytes; fewer only if the stream ends first."""
    chunks = []
    while size > 0 and (chunk := stream.read(size)):
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def read_frame(stream: IO[bytes]) -> dict[str, Any] | None:
    """The next request, or None when paribus closed the stream between requests.

    Raises:
        EOFError: If the stream ends inside a frame.
        ValueError: If the payload is not a JSON object.
    """
    header = _read_exact(stream, _LENGTH.size)
    if not header:
        return None
    if len(header) < _LENGTH.size:
        raise EOFError("the input ended inside a frame header")
    (size,) = _LENGTH.unpack(header)
    payload = _read_exact(stream, size)
    if len(payload) < size:
        raise EOFError("the input ended inside a frame")
    message = json.loads(payload)
    if not isinstance(message, dict):
        raise ValueError(f"a request must be a JSON object, got {payload[:80]!r}")
    return message


def read_samples(stream: IO[bytes], count: int) -> "array[float]":
    """The `count` float32 samples that follow a `run` request.

    `array` keeps this package free of dependencies; `numpy.frombuffer(samples,
    dtype=numpy.float32)` views it without a copy.

    Raises:
        EOFError: If the stream ends before all of them came.
    """
    raw = _read_exact(stream, 4 * count)
    if len(raw) < 4 * count:
        raise EOFError(f"expected {count} samples, the input ended after {len(raw) // 4}")
    samples = array("f", raw)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def write_frame(stream: IO[bytes], message: dict[str, Any]) -> None:
    """Send one answer and flush it, so paribus never waits on a buffer."""
    payload = json.dumps(message).encode()
    stream.write(_LENGTH.pack(len(payload)) + payload)
    stream.flush()
