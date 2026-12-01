"""Fixtures shared by the engine tests: small media files written per test."""

from collections.abc import Callable
from pathlib import Path

import av
import numpy as np
import pytest

# Writes a file at the path with one silent PCM track per entry, of that many channels.
type TrackWriter = Callable[[Path, list[int]], Path]

_RATE = 16000


@pytest.fixture
def write_tracks() -> TrackWriter:
    """Return a function that writes a Matroska file with the given audio tracks.

    Each track is a tenth of a second of silence in PCM, mono or stereo: enough for a
    header to list it and a decoder to read it, with no codec delay to account for.
    """

    def write(path: Path, channels: list[int]) -> Path:
        """Write `path` with one track per entry of `channels`, of that many channels."""
        layouts = ["mono" if count == 1 else "stereo" for count in channels]
        with av.open(str(path), "w") as out:
            # Every stream is declared before the first packet: the header is written then.
            streams = [out.add_stream("pcm_s16le", rate=_RATE, layout=lay) for lay in layouts]
            for stream, layout, count in zip(streams, layouts, channels, strict=True):
                silence = np.zeros((count, _RATE // 10), dtype=np.float32)
                frame = av.AudioFrame.from_ndarray(silence, format="fltp", layout=layout)
                frame.sample_rate = _RATE
                for packet in [*stream.encode(frame), *stream.encode(None)]:
                    out.mux(packet)
        return path

    return write
