"""Corruption operations: small pure functions from a clip to a corrupted clip.

Every operation takes a `Clip` and its settings (with ranges already drawn) and returns
a new `Clip`; nothing is modified in place and nothing is random except through the
`rng` passed in, so a build is reproducible from the recipe's seed. Operations also keep
`speech` (where speech is, in seconds) true, since that is the ground truth the VAD and
hallucination benchmarks are scored against.

Speech is kept per channel, never merged across channels: in a call recorded with one
speaker per channel, "speech on the left" and "speech on the right" are different truths.
A clip has either one list of spans per channel, or a single list that holds for the
clip as a whole (a stereo file whose source gave one truth for the file).

A clip may also hold stretches in another language (`inserts`, from `insert`), so the
LID benchmark knows where the language changes; the operations that move or cut time
keep them true like the speech spans.

A clip has one or more channels, shaped (channels, frames). Fills (silence, a noise
floor, a background stretch) are mono, shaped (frames,), and the operations that add
them put the same fill on every channel.
"""

import io
import itertools
from dataclasses import dataclass, replace

import av
import numpy as np
import numpy.typing as npt
import soxr

type Samples = npt.NDArray[np.float32]
type Span = tuple[float, float]
# Speech spans per channel; a single list holds for the whole clip (see the module docs).
type Speech = list[list[Span]]
# A stretch in another language: (start, end) in seconds and its language code.
type Switch = tuple[float, float, str]

# Peak level a mix is scaled down to when it would clip; a little under 1.0 so a later
# codec or resampler overshoot does not clip either.
_PEAK = 0.98
# Container and stream codec name for each recipe codec name.
_CODECS = {
    "pcm_mulaw": ("wav", "pcm_mulaw"),
    "pcm_alaw": ("wav", "pcm_alaw"),
    "opus": ("ogg", "libopus"),
}


@dataclass(frozen=True)
class Clip:
    """Audio being built, with where its speech is.

    Attributes:
        samples: float32 samples, shaped (channels, frames); mono is one channel.
        sample_rate: Frames per second.
        speech: Spans of speech in seconds, one list per channel, or a single list for
            the clip as a whole; `[[]]` for a clip without speech.
        offset: Where the clip starts, in seconds, in the clip it was cut from by `split`;
            0 for a clip that was not cut. Operations after the cut do not change it.
        inserts: Stretches inserted in another language, in time order, for the whole
            clip; every other stretch of speech is in the phrase's own language.
    """

    samples: Samples
    sample_rate: int
    speech: Speech
    offset: float = 0.0
    inserts: tuple[Switch, ...] = ()

    def __post_init__(self) -> None:
        """Reject samples that are not (channels, frames), and speech that fits no channels.

        Raises:
            ValueError: If `samples` is not two-dimensional with at least one channel, or
                `speech` has neither one list nor one list per channel.
        """
        if self.samples.ndim != 2 or self.samples.shape[0] == 0:
            raise ValueError(f"clip samples must be (channels, frames), got {self.samples.shape}")
        if len(self.speech) not in {1, self.samples.shape[0]}:
            raise ValueError(
                f"clip speech needs one list or one per channel ({self.samples.shape[0]}), "
                f"got {len(self.speech)}"
            )

    @property
    def channels(self) -> int:
        """Number of channels in the clip."""
        return int(self.samples.shape[0])

    @property
    def frames(self) -> int:
        """Number of frames in the clip."""
        return int(self.samples.shape[1])

    @property
    def seconds(self) -> float:
        """Length of the clip in seconds."""
        return self.frames / self.sample_rate

    @property
    def per_channel(self) -> bool:
        """Whether speech is known for each channel apart, not only for the whole clip."""
        return self.channels > 1 and len(self.speech) == self.channels

    @property
    def has_speech(self) -> bool:
        """Whether any channel has any speech."""
        return any(self.speech)


def draw(value: float | tuple[float, float], rng: np.random.Generator) -> float:
    """Return a fixed value as is, or a uniform draw from a `(low, high)` range."""
    if isinstance(value, tuple):
        return float(rng.uniform(value[0], value[1]))
    return float(value)


def bounds(value: float | tuple[float, float]) -> tuple[float, float]:
    """The `(low, high)` of a range; a fixed value is a range of one point."""
    return value if isinstance(value, tuple) else (value, value)


def zeros(frames: int) -> Samples:
    """Digital silence: exact zeros, which some models treat differently from quiet."""
    return np.zeros(frames, dtype=np.float32)


def noise_floor(frames: int, dbfs: float, rng: np.random.Generator) -> Samples:
    """White Gaussian noise with an RMS of `dbfs`, like a quiet room or a line's hiss."""
    return (rng.standard_normal(frames) * 10 ** (dbfs / 20)).astype(np.float32)


def excerpt(source: Samples, frames: int, rng: np.random.Generator) -> Samples:
    """A random stretch of `frames` from `source`, looping a source that is too short."""
    if source.shape[0] == 0:
        raise ValueError("cannot take an excerpt of empty audio")
    if source.shape[0] < frames:
        source = np.tile(source, frames // source.shape[0] + 1)
    start = int(rng.integers(0, source.shape[0] - frames + 1))
    return source[start : start + frames].astype(np.float32, copy=True)


def mix(clip: Clip, background: Samples, snr_db: float) -> Clip:
    """Add `background` under the speech so that speech is `snr_db` louder (by RMS).

    The speech level is measured over the speech spans only, so silence added by an
    earlier `pad` does not make the background louder than intended. With speech known
    per channel, each channel gets its own gain against its own speaker, so a quiet side
    of a call gets the same SNR as a loud one; a channel without any speech gets the gain
    of the whole clip. The mono `background` goes on every channel and must be as long as
    the clip (see `excerpt`). If the mix would clip, the whole clip is scaled down, which
    keeps the SNR.

    Raises:
        ValueError: If the clip has no speech or the background is silent or too short.
    """
    if not clip.has_speech:
        raise ValueError("mix needs speech to set the level against")
    if background.shape[0] != clip.frames:
        raise ValueError(f"background has {background.shape[0]} frames, clip has {clip.frames}")
    background_rms = _rms(background)
    if background_rms == 0:
        raise ValueError("background is silent, so no gain gives the requested SNR")
    target = background_rms * 10 ** (snr_db / 20)
    spans = clip.speech[0] if len(clip.speech) == 1 else union(clip.speech)
    whole = _rms(_speech_parts(clip.samples, spans, clip.sample_rate))
    gains = np.full((clip.channels, 1), whole / target, dtype=np.float64)
    if clip.per_channel:
        for index, spans in enumerate(clip.speech):
            if spans:
                own = _speech_parts(clip.samples[index : index + 1], spans, clip.sample_rate)
                gains[index] = _rms(own) / target
    mixed = clip.samples + (gains * background[None, :]).astype(np.float32)
    return replace(clip, samples=_peak_safe(mixed))


def pad(clip: Clip, before: Samples, after: Samples) -> Clip:
    """Put mono `before` in front of every channel and `after` behind, shifting the speech."""
    shift = before.shape[0] / clip.sample_rate
    parts = [_on_channels(before, clip.channels), clip.samples, _on_channels(after, clip.channels)]
    samples = np.concatenate(parts, axis=1).astype(np.float32)
    inserts = _shift_inserts(clip.inserts, shift)
    return replace(clip, samples=samples, speech=_shift(clip.speech, shift), inserts=inserts)


def join(first: Clip, silence: Samples, second: Clip) -> Clip:
    """Play `first`, then mono `silence` on every channel, then `second`.

    The second clip's speech spans move by everything before it; the first's stay. If
    either clip knows its speech per channel, so does the result.

    Raises:
        ValueError: If the clips have different sample rates or channel counts.
    """
    if first.sample_rate != second.sample_rate:
        raise ValueError(f"cannot join {first.sample_rate} Hz and {second.sample_rate} Hz")
    if first.channels != second.channels:
        raise ValueError(f"cannot join {first.channels} and {second.channels} channels")
    gap = _on_channels(silence, first.channels)
    samples = np.concatenate([first.samples, gap, second.samples], axis=1).astype(np.float32)
    shift = (first.frames + silence.shape[0]) / first.sample_rate
    ours, theirs = first.speech, _shift(second.speech, shift)
    if len(ours) != len(theirs):  # one is per channel: spread the other on every channel
        ours, theirs = _spread(ours, first.channels), _spread(theirs, first.channels)
    speech = [[*a, *b] for a, b in zip(ours, theirs, strict=True)]
    inserts = (*first.inserts, *_shift_inserts(second.inserts, shift))
    return replace(first, samples=samples, speech=speech, inserts=inserts)


def lay(turns: list[tuple[int, float, Clip]], channels: int, sample_rate: int) -> Clip:
    """Place mono clips on channels at given times: a call with one speaker per channel.

    Each turn is (channel, start in seconds, mono clip). A channel is digital silence
    wherever none of its turns plays, and its speech is its turns' spans moved to where
    they start. Turns on different channels may overlap in time (an interruption).

    Raises:
        ValueError: If a turn is not mono, has another rate, names a missing channel, or
            holds an insert.
    """
    for channel, _, clip in turns:
        if clip.channels != 1 or clip.sample_rate != sample_rate:
            raise ValueError(f"lay needs mono turns at {sample_rate} Hz")
        if not 0 <= channel < channels:
            raise ValueError(f"turn on channel {channel}, the clip has {channels}")
        if clip.inserts:
            raise ValueError("lay does not keep inserts; insert after the dialogue is laid out")
    starts = [round(start * sample_rate) for _, start, _ in turns]
    frames = max(
        (first + clip.frames for first, (_, _, clip) in zip(starts, turns, strict=True)), default=0
    )
    samples = np.zeros((channels, frames), dtype=np.float32)
    speech: Speech = [[] for _ in range(channels)]
    for first, (channel, _, clip) in zip(starts, turns, strict=True):
        samples[channel, first : first + clip.frames] += clip.samples[0]
        speech[channel] += _shift(clip.speech, first / sample_rate)[0]
    return Clip(samples, sample_rate, [sorted(spans) for spans in speech])


def split(clip: Clip, seconds: float, overlap: float = 0.0) -> list[Clip]:
    """Cut a clip into windows of `seconds`, each starting `seconds - overlap` after the last.

    This is what a pipeline does before sending long audio to a model. Windows are cut
    in whole frames; the last one is shorter if the clip does not divide evenly, and no
    window starts after one that already reached the end. Speech spans are cut to each
    window and made local to it, and so are inserts; `offset` says where the window starts.

    Raises:
        ValueError: If `seconds` is not positive or `overlap` is not below it.
    """
    if seconds <= 0 or not 0 <= overlap < seconds:
        raise ValueError(
            f"split needs seconds > 0 and 0 <= overlap < seconds, got {seconds}, {overlap}"
        )
    rate = clip.sample_rate
    window = max(1, int(seconds * rate))
    hop = max(1, window - int(overlap * rate))
    pieces = []
    for first in range(0, max(clip.frames, 1), hop):
        last = min(first + window, clip.frames)
        start, end = first / rate, last / rate
        speech = [_cut(spans, start, end) for spans in clip.speech]
        inserts = _cut_inserts(clip.inserts, start, end)
        samples = clip.samples[:, first:last].copy()
        piece = Clip(samples, rate, speech, clip.offset + start, inserts)
        pieces.append(piece)
        if last == clip.frames:
            break
    return pieces


def insert(clip: Clip, phrase: Clip, at: float, gaps: Span, language: str) -> Clip:
    """Put a mono `phrase` in `language` into `clip` at `at` seconds, with silence around it.

    `gaps` is (before, after) seconds of digital silence around the phrase: at the start
    of the clip only `after` makes sense, at the end only `before`. Speech after `at`
    moves later by everything inserted; a span that `at` falls inside is cut in two. The
    phrase is brought to the RMS level of the clip's speech first (`match_level`), and
    its stretch is added to `inserts`.

    Raises:
        ValueError: If the phrase is not mono at the clip's rate, has no speech, the
            clip's speech is known per channel, or `at` is outside the clip.
    """
    if phrase.channels != 1 or phrase.sample_rate != clip.sample_rate:
        raise ValueError(f"insert needs a mono phrase at {clip.sample_rate} Hz")
    if clip.per_channel:
        raise ValueError("insert needs speech known for the whole clip, not per channel")
    if not 0 <= at <= clip.seconds:
        raise ValueError(f"insert at {at} s is outside the {clip.seconds:.3f} s clip")
    rate = clip.sample_rate
    cut = round(at * rate)
    before, after = (zeros(round(gap * rate)) for gap in gaps)
    level = match_level(phrase, clip)
    middle = np.concatenate([before, level.samples[0], after])
    samples = np.concatenate(
        [clip.samples[:, :cut], _on_channels(middle, clip.channels), clip.samples[:, cut:]],
        axis=1,
    )
    at, start = cut / rate, (cut + before.shape[0]) / rate
    moved = middle.shape[0] / rate
    head, tail = _cut(clip.speech[0], 0.0, at), _cut(clip.speech[0], at, clip.seconds)
    speech = [[*head, *_shift([phrase.speech[0]], start)[0], *_shift([tail], at + moved)[0]]]
    earlier = _cut_inserts(clip.inserts, 0.0, at)
    later = _shift_inserts(_cut_inserts(clip.inserts, at, clip.seconds), at + moved)
    inserts = (*earlier, (start, start + phrase.seconds, language), *later)
    return replace(
        clip, samples=_peak_safe(samples.astype(np.float32)), speech=speech, inserts=inserts
    )


def match_level(phrase: Clip, clip: Clip) -> Clip:
    """Scale `phrase` so its speech has the RMS level of `clip`'s speech.

    Raises:
        ValueError: If either has no speech, or the phrase's speech is silent.
    """
    if not phrase.has_speech or not clip.has_speech:
        raise ValueError("match_level needs speech in both clips")
    target = _rms(_speech_parts(clip.samples, union(clip.speech), clip.sample_rate))
    own = _rms(_speech_parts(phrase.samples, union(phrase.speech), phrase.sample_rate))
    if own == 0:
        raise ValueError("the phrase's speech is silent, so no gain matches the level")
    return replace(phrase, samples=(phrase.samples * (target / own)).astype(np.float32))


def pause_near_middle(clip: Clip, window: float = 0.1) -> float:
    """Where to cut a clip between words, in seconds: a pause in its middle third.

    With word-level speech spans (an aligned source), it is the middle of the longest gap
    between words in the middle third. With one span for the whole phrase (no
    alignment), it is the middle of the quietest `window` there, by RMS over all
    channels, which in read speech is a pause between words.

    Raises:
        ValueError: If the clip is shorter than three windows.
    """
    rate, low, high = clip.sample_rate, clip.seconds / 3, 2 * clip.seconds / 3
    spans = union(clip.speech)
    gaps = [
        (end, start)
        for (_, end), (start, _) in itertools.pairwise(spans)
        if low <= (end + start) / 2 <= high
    ]
    if gaps:
        end, start = max(gaps, key=lambda gap: gap[1] - gap[0])
        return (end + start) / 2
    size = round(window * rate)
    if clip.frames < 3 * size:
        raise ValueError(f"a {clip.seconds:.3f} s clip is too short to find a pause in")
    first, last = round(low * rate), round(high * rate) - size
    starts = range(first, max(first, last) + 1, max(1, size // 2))
    quietest = min(starts, key=lambda frame: _rms(clip.samples[:, frame : frame + size]))
    return (quietest + size / 2) / rate


def generate(fill: Samples, sample_rate: int, channels: int = 1) -> Clip:
    """A clip without speech: mono `fill` (silence, a floor, a background) on every channel."""
    samples = _on_channels(fill, channels).astype(np.float32)
    return Clip(samples=samples, sample_rate=sample_rate, speech=[[]])


def resample(clip: Clip, rate: int) -> Clip:
    """Change the sample rate with soxr; speech spans are in seconds and stay as they are."""
    if rate == clip.sample_rate:
        return clip
    # soxr works on (frames, channels); a clip is (channels, frames).
    samples = soxr.resample(clip.samples.T, clip.sample_rate, rate, quality="HQ")
    samples = np.ascontiguousarray(samples.T, dtype=np.float32).reshape(clip.channels, -1)
    return replace(clip, samples=samples, sample_rate=rate)


def bleed(clip: Clip, db: float) -> Clip:
    """Leak every channel into the others at `db` (negative), like echo on a phone line.

    Each channel gets the sum of the other channels, `db` below their level. The speech
    truth stays as it is: a channel's truth is its own speaker, so a VAD that fires on
    the leaked voice makes a false detection, as an ASR on that channel would repeat the
    other side's words. A mono clip has nothing to leak and is returned as it is. If the
    sum would clip, the whole clip is scaled down, as in `mix`.
    """
    if clip.channels == 1:
        return clip
    others = clip.samples.sum(axis=0, keepdims=True) - clip.samples
    leaked = clip.samples + np.float32(10 ** (db / 20)) * others
    return replace(clip, samples=_peak_safe(leaked.astype(np.float32)))


def gain(clip: Clip, db: float) -> Clip:
    """Change the level by `db` decibels, clipping at full scale like an integer file.

    Too much gain is not scaled back as in `mix`: the clipping it causes is a corruption
    worth testing on its own.
    """
    samples = np.clip(clip.samples * 10 ** (db / 20), -1.0, 1.0).astype(np.float32)
    return replace(clip, samples=samples)


def codec(clip: Clip, name: str, bitrate: int | None = None) -> Clip:
    """Encode with a lossy codec and decode back, so the codec's artifacts stay.

    The decoder may return another rate (opus always decodes at 48 kHz) and a few frames
    more or less; the result is resampled back to the clip's rate and cut or padded to its
    length, so speech spans stay valid.

    Raises:
        ValueError: If `name` is not a supported codec.
    """
    if name not in _CODECS:
        raise ValueError(f"unknown codec {name!r}, known: {', '.join(_CODECS)}")
    container_format, codec_name = _CODECS[name]
    encoded = _encode(clip, container_format, codec_name, bitrate)
    decoded, rate = _decode(encoded, clip.channels)
    decoded = resample(Clip(decoded, rate, [[]]), clip.sample_rate).samples
    missing = max(0, clip.frames - decoded.shape[1])
    decoded = np.pad(decoded, ((0, 0), (0, missing)))[:, : clip.frames]
    return replace(clip, samples=decoded.astype(np.float32))


def _encode(clip: Clip, container_format: str, codec_name: str, bitrate: int | None) -> bytes:
    """Encode a clip, every channel, into an in-memory file of the given container and codec."""
    layout = _layout(clip.channels)
    buffer = io.BytesIO()
    with av.open(buffer, "w", format=container_format) as out:
        stream = out.add_stream(codec_name, rate=clip.sample_rate, layout=layout)
        if not isinstance(stream, av.AudioStream):  # narrows PyAV's union for mypy
            raise TypeError(f"{codec_name} is not an audio codec")
        if bitrate is not None:
            stream.bit_rate = bitrate
        samples = np.ascontiguousarray(clip.samples)
        frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout=layout)
        frame.sample_rate = clip.sample_rate
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            out.mux(packet)
    return buffer.getvalue()


def _decode(data: bytes, channels: int) -> tuple[Samples, int]:
    """Decode an in-memory file to float32 (channels, frames) at the decoder's rate."""
    with av.open(io.BytesIO(data), "r") as container:
        stream = container.streams.audio[0]
        converter = av.AudioResampler(format="fltp", layout=_layout(channels), rate=stream.rate)
        chunks = [
            converted.to_ndarray()
            for frame in container.decode(stream)
            for converted in converter.resample(frame)
        ]
        chunks += [converted.to_ndarray() for converted in converter.resample(None)]
        return np.concatenate(chunks, axis=1).astype(np.float32), stream.rate


def _layout(channels: int) -> str:
    """PyAV's layout name for a channel count: `mono`, `stereo`, or e.g. `4c` beyond."""
    return {1: "mono", 2: "stereo"}.get(channels, f"{channels}c")


def _on_channels(fill: Samples, channels: int) -> Samples:
    """A mono fill repeated on every channel, shaped (channels, frames)."""
    return np.broadcast_to(fill, (channels, fill.shape[0]))


def union(speech: Speech) -> list[Span]:
    """Return where any channel has speech, as sorted spans that do not overlap."""
    merged: list[Span] = []
    for start, end in sorted(span for spans in speech for span in spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _spread(speech: Speech, channels: int) -> Speech:
    """Return one list per channel, repeating a whole-clip list on each channel."""
    return speech if len(speech) == channels else [list(speech[0]) for _ in range(channels)]


def _shift(speech: Speech, seconds: float) -> Speech:
    """Move every span of every channel later by `seconds`."""
    return [[(start + seconds, end + seconds) for start, end in spans] for spans in speech]


def _shift_inserts(inserts: tuple[Switch, ...], seconds: float) -> tuple[Switch, ...]:
    """Move every insert later by `seconds`."""
    return tuple((start + seconds, end + seconds, language) for start, end, language in inserts)


def _cut_inserts(inserts: tuple[Switch, ...], start: float, end: float) -> tuple[Switch, ...]:
    """Keep the parts of `inserts` inside [start, end), made local to `start`."""
    return tuple(
        (max(a, start) - start, min(b, end) - start, language)
        for a, b, language in inserts
        if min(b, end) > max(a, start)
    )


def _cut(spans: list[Span], start: float, end: float) -> list[Span]:
    """Keep the parts of `spans` inside [start, end), made local to `start`."""
    return [
        (max(a, start) - start, min(b, end) - start)
        for a, b in spans
        if min(b, end) > max(a, start)
    ]


def _speech_parts(samples: Samples, spans: list[Span], sample_rate: int) -> Samples:
    """The samples inside `spans`, joined along time, shaped (channels, frames)."""
    parts = [samples[:, int(start * sample_rate) : int(end * sample_rate)] for start, end in spans]
    return np.concatenate(parts, axis=1) if parts else samples[:, :0]


def _rms(samples: Samples) -> float:
    """Root mean square level over all samples, in float64 so long clips keep precision."""
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def _peak_safe(samples: Samples) -> Samples:
    """Scale the whole clip down if its peak is above `_PEAK`, otherwise leave it."""
    peak = float(np.abs(samples).max()) if samples.size else 0.0
    scale = _PEAK / peak if peak > _PEAK else 1.0
    return (samples * scale).astype(np.float32)
