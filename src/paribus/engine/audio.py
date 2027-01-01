"""Audio loading: decode a record's track, pick its channel, resample in memory.

Files are never modified: the user's pipeline keeps getting the original, and every
consumer (VAD, tagger, ASR adapter) asks for the sample rate it needs. Decoding goes
through PyAV, whose wheels bundle ffmpeg, so wav, flac, mp3, ogg, opus, m4a, webm, mkv
and mp4 all take one path with no system dependency. Resampling uses soxr, which is
fast, high quality and deterministic.

A file can hold several audio tracks (one per participant, as meeting and browser
recorders write); a record reads one of them (`SampleRecord.track`), and a file with
several tracks is never read as if it had one. A track can also have holes: a muted
participant or lost packets leave stretches with no audio at all. The decoded samples
are the frames back to back, exactly what a pipeline decoding the file gets, and its
`timeline` says where each stretch sits in the file, so no silence is invented and no
time is lost.
"""

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import av
import numpy as np
import numpy.typing as npt
import soxr

from paribus.engine.types import SampleRecord

type Samples = npt.NDArray[np.float32]

# Files are hashed in blocks of this size, so a long recording is never read into memory.
_HASH_BLOCK = 1 << 20


@dataclass(frozen=True)
class TrackInfo:
    """One audio track of a file, as its container header describes it.

    Attributes:
        index: The track's number among the file's audio streams, as `SampleRecord.track`
            names it.
        channels: Channels in the track.
        sample_rate: The track's own rate.
        codec: The codec's short name (`opus`, `aac`, `pcm_s16le`).
    """

    index: int
    channels: int
    sample_rate: int
    codec: str


@dataclass(frozen=True)
class Piece:
    """A stretch of decoded audio that is continuous in the file.

    Attributes:
        local_start: Where the stretch starts in the decoded samples, in seconds.
        file_start: Where it starts in the file, in seconds on the file's own clock (the
            decoded frames' timestamps), which every track of the file shares.
        duration: Its length in seconds.
    """

    local_start: float
    file_start: float
    duration: float


@dataclass(frozen=True)
class AudioData:
    """Decoded audio of one record.

    Attributes:
        samples: float32 in [-1, 1], shaped (channels, frames). A record with `channel`
            set has exactly one channel here.
        sample_rate: Frames per second of `samples`.
        timeline: Where the samples sit in the file, one `Piece` per continuous stretch,
            in local order. One piece for a track without holes; empty for audio that
            did not come from a file (built in memory), which reads as continuous
            from 0.
    """

    samples: Samples
    sample_rate: int
    timeline: tuple[Piece, ...] = ()

    @property
    def duration(self) -> float:
        """Length in seconds, from the decoded frames rather than container metadata.

        Container metadata is unreliable for some formats (mp3 without a header, webm
        written by browsers), and slice features must not depend on it.
        """
        return float(self.samples.shape[1] / self.sample_rate)

    def resampled(self, sample_rate: int) -> "AudioData":
        """Return a copy at `sample_rate`, every channel kept; self when already there.

        The original is never changed, so a component that needs its own rate (a VAD
        model at 16 kHz) works on its copy while the rest of the pipeline keeps the audio
        exactly as it came.
        """
        if sample_rate == self.sample_rate:
            return self
        samples = _resample(self.samples, self.sample_rate, sample_rate)
        return AudioData(samples, sample_rate, self.timeline)

    def mono(self) -> Samples:
        """Return the channels averaged into one, shaped (frames,).

        This is the consumer's choice, not the loader's: averaging the two sides of a
        phone call mixes two speakers, which some features want and others must avoid.
        """
        return self.samples.mean(axis=0, dtype=np.float32)


def file_time(timeline: Sequence[Piece], local: float, *, end: bool = False) -> float:
    """Return where a local time of decoded audio sits in the file.

    The time is moved by the offset of the piece it falls in. A time exactly where one
    piece ends and the next starts belongs to the next piece, unless `end` is set: the
    end of a segment that stops at a hole is where the audio stopped, not after the
    hole. A time before the first piece or after the last is moved with the nearest one.
    An empty timeline (audio built in memory) leaves the time as it is.
    """
    if not timeline:
        return local
    chosen = timeline[0]
    for piece in timeline:
        if local > piece.local_start or (local == piece.local_start and not end):
            chosen = piece
        else:
            break
    return chosen.file_start + (local - chosen.local_start)


def per_channel[T](audio: AudioData, sample_rate: int, run: Callable[[Samples], T]) -> list[T]:
    """Run a one-channel function on every channel of a copy of `audio` at `sample_rate`.

    This is the usual body of a component that never mixes channels (a VAD, a tagger):
    `run` gets one channel, shaped (frames,), at the rate its model needs, and its
    results come back in channel order. `audio` itself is not changed.
    """
    copy = audio.resampled(sample_rate)
    return [run(channel) for channel in copy.samples]


def slice_audio(audio: AudioData, start_s: float, end_s: float) -> AudioData:
    """Return a copy of `audio` from `start_s` to `end_s`, every channel, at its rate.

    The copy carries no timeline: it is a piece of audio in memory, and where it sits in
    the record is for whoever cut it to say. `audio` itself is not changed.
    """
    first = round(start_s * audio.sample_rate)
    last = round(end_s * audio.sample_rate)
    return AudioData(audio.samples[:, first:last].copy(), audio.sample_rate)


def windows(samples: Samples, sample_rate: int, window_s: float) -> Samples:
    """Cut one channel into back-to-back windows of `window_s`, shaped (windows, frames).

    This is how window models (taggers, language ID) see a channel: cut the way the
    model was trained.

    The last window is padded with zeros, so a clip shorter than one window still gives
    one window, and no audio at the end is dropped.
    """
    size = max(1, round(window_s * sample_rate))
    count = max(1, -(-samples.shape[0] // size))
    padded = np.zeros(count * size, dtype=np.float32)
    padded[: samples.shape[0]] = samples
    return padded.reshape(count, size)


def load_audio(record: SampleRecord, sample_rate: int | None = None) -> AudioData:
    """Decode the record's track, keep its channel if set, and resample if asked.

    Args:
        record: The record whose `audio` file is decoded.
        sample_rate: Rate the consumer needs; None keeps the file's own rate.

    Raises:
        ValueError: If the file cannot be decoded, has no audio stream, has several
            and the record names none, or has no track or channel with the record's
            number.
    """
    decoded = _decode(record.audio, record.track)
    samples = decoded.samples
    if record.channel is not None:
        samples = _select_channel(samples, record.channel, record.audio)
    audio = AudioData(samples, decoded.sample_rate, decoded.timeline)
    return audio if sample_rate is None else audio.resampled(sample_rate)


def probe_tracks(path: Path) -> list[TrackInfo]:
    """List the audio tracks of a file from its header, without decoding any audio.

    Raises:
        ValueError: If the file cannot be opened as a media file.
    """
    try:
        with av.open(str(path)) as container:
            return [
                TrackInfo(
                    index=index,
                    channels=stream.codec_context.channels,
                    sample_rate=stream.rate,
                    codec=stream.codec_context.name,
                )
                for index, stream in enumerate(container.streams.audio)
            ]
    except av.FFmpegError as error:
        raise ValueError(f"cannot open {path}: {error}") from None


def audio_hash(path: Path) -> str:
    """Return the sha256 of the file's bytes, as hex.

    The hash is of the bytes, not of decoded samples: it is cheaper and does not change
    when the decoder is upgraded. Within one process it is remembered by path, size and
    modification time, so a file is read once however many consumers ask.
    """
    stat = path.stat()
    return _hash_file(path.resolve(), stat.st_size, stat.st_mtime_ns)


@dataclass(frozen=True)
class _Decoded:
    """What decoding one track gives: its samples at its own rate and its timeline."""

    samples: Samples
    sample_rate: int
    timeline: tuple[Piece, ...]


def _decode(path: Path, track: int | None) -> _Decoded:
    """Decode one audio track of a file to float32 (channels, frames) at its rate.

    PyAV hands out frames in the codec's own sample format (int16 packed for wav, float
    planar for aac); a resampler at the native rate and layout only converts them to
    float planar, it does not change the rate. Each frame's timestamp goes to the
    timeline before conversion, while it still belongs to that frame.

    Raises:
        ValueError: If the file cannot be decoded, has no audio stream, or the track
            cannot be chosen (see `_pick_track`).
    """
    try:
        with av.open(str(path)) as container:
            stream = _pick_track(container, track, path)
            converter = av.AudioResampler(format="fltp", layout=stream.layout, rate=stream.rate)
            timeline = _TimelineBuilder(stream.rate, _tick(stream))
            chunks = []
            for frame in container.decode(stream):
                timeline.add(frame.pts, frame.time_base, frame.samples)
                chunks += [converted.to_ndarray() for converted in converter.resample(frame)]
            chunks += [converted.to_ndarray() for converted in converter.resample(None)]
            rate, channels = stream.rate, stream.codec_context.channels
    except av.FFmpegError as error:
        raise ValueError(f"cannot decode {path}: {error}") from None
    if not chunks:
        samples = np.zeros((channels, 0), dtype=np.float32)
    else:
        samples = np.concatenate(chunks, axis=1).astype(np.float32, copy=False)
    return _Decoded(samples, rate, timeline.pieces())


def _pick_track(
    container: av.container.InputContainer, track: int | None, path: Path
) -> av.AudioStream:
    """Return the audio stream a record names, refusing to guess between several.

    Raises:
        ValueError: If the file has no audio stream, has several and `track` is None
            (reading only one would silently drop the others), or has none numbered
            `track`.
    """
    streams = container.streams.audio
    if not streams:
        raise ValueError(f"no audio stream in {path}")
    if track is None:
        if len(streams) > 1:
            raise ValueError(f"{path} has {len(streams)} audio tracks; the record must name one")
        return streams[0]
    if track >= len(streams):
        raise ValueError(f"track {track} requested, {path} has {len(streams)}")
    return streams[track]


def _tick(stream: av.AudioStream) -> float:
    """The precision of a stream's timestamps, in seconds: one time base unit.

    Two frames closer than this to back to back are back to back: the container could
    not have written them any closer.
    """
    return float(stream.time_base) if stream.time_base else 0.0


class _TimelineBuilder:
    """Collect decoded frames' timestamps into `Piece`s, opening a piece at each jump.

    A frame continues the current piece when its timestamp is where the previous frame
    ended, within the stream's timestamp precision (one time base unit, and never less
    than one sample). Any other timestamp, later (a hole) or earlier (audio written
    twice), starts a new piece. A frame without a timestamp continues the current
    piece: nothing says it does not.
    """

    def __init__(self, sample_rate: int, tick: float) -> None:
        """Start empty for a stream at `sample_rate` whose timestamps are `tick` precise."""
        self._rate = sample_rate
        self._tolerance = max(tick, 1 / sample_rate)
        self._frames = 0
        # Each piece as (first local frame, file time of that frame in seconds).
        self._starts: list[tuple[int, float]] = []

    def add(self, pts: int | None, time_base: Any, frames: int) -> None:
        """Account for one decoded frame of `frames` samples stamped `pts`."""
        if pts is not None and time_base is not None:
            at = float(pts * time_base)
            if not self._starts or abs(at - self._expected()) > self._tolerance:
                self._starts.append((self._frames, at))
        elif not self._starts:
            self._starts.append((0, 0.0))
        self._frames += frames

    def pieces(self) -> tuple[Piece, ...]:
        """Return the pieces collected so far; none when no frame was added."""
        ends = [first for first, _ in self._starts[1:]] + [self._frames]
        return tuple(
            Piece(
                local_start=first / self._rate,
                file_start=at,
                duration=(end - first) / self._rate,
            )
            for (first, at), end in zip(self._starts, ends, strict=True)
        )

    def _expected(self) -> float:
        """The file time where the next frame continues the current piece."""
        first, at = self._starts[-1]
        return at + (self._frames - first) / self._rate


def _select_channel(samples: Samples, channel: int, path: Path) -> Samples:
    """Keep one channel, still shaped (1, frames).

    Raises:
        ValueError: If the file has no channel with that number.
    """
    if channel >= samples.shape[0]:
        raise ValueError(f"channel {channel} requested, {path} has {samples.shape[0]}")
    return samples[channel : channel + 1]


def _resample(samples: Samples, from_rate: int, to_rate: int) -> Samples:
    """Resample every channel with soxr's high-quality setting."""
    # soxr works on (frames, channels); our layout is (channels, frames).
    resampled = soxr.resample(samples.T, from_rate, to_rate, quality="HQ")
    return np.ascontiguousarray(resampled.T, dtype=np.float32).reshape(samples.shape[0], -1)


@lru_cache(maxsize=4096)
def _hash_file(path: Path, size: int, mtime_ns: int) -> str:
    """Hash a file's bytes; size and mtime are in the cache key so an edit is noticed."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_HASH_BLOCK):
            digest.update(block)
    return digest.hexdigest()
