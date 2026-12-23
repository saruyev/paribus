"""The YAML recipe of a test set: which speech, which backgrounds, which corruptions.

A recipe is data, not code: adding a condition or a dataset is a YAML change. Every
operation is written as a one-key mapping, `{mix: {background: music, snr_db: 0}}`, and an
operation with one main setting accepts it bare: `{resample: 8000}`, `{codec: opus}`.

Settings that vary from clip to clip are a `Range`: a number for a fixed value, or
`[low, high]` for a value drawn uniformly per clip from the recipe's seed.
"""

import importlib
import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, Protocol, Self

import numpy as np
import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from paribus.engine.data import build_source
from paribus.engine.types import MetaValue
from testsets import ops
from testsets.ops import Clip, Samples


def _ordered(value: float | tuple[float, float]) -> float | tuple[float, float]:
    """Reject a `[low, high]` range whose low end is above its high end."""
    if isinstance(value, tuple) and value[0] > value[1]:
        raise ValueError(f"range low end {value[0]} is above high end {value[1]}")
    return value


type Range = Annotated[float | tuple[float, float], AfterValidator(_ordered)]


def _duration_range(value: tuple[float, float]) -> tuple[float, float]:
    """Reject a duration filter that is not `[low, high]` with `0 <= low <= high`."""
    if not 0 <= value[0] <= value[1]:
        raise ValueError(f"duration must be [low, high] with 0 <= low <= high, got {value}")
    return value


# Keep only phrases whose length in seconds is within `[low, high]`.
type Duration = Annotated[tuple[float, float], AfterValidator(_duration_range)]

# A dotted Python module name, as `plugins` lists them.
_MODULE = r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$"
# Fill names that `pad` and `generate` understand without a background of that name.
_BUILT_IN_FILLS = ("zero", "floor")


class _Model(BaseModel):
    """Base of every recipe model: immutable, and unknown keys are an error.

    A typo in a recipe (`snr: 0` for `snr_db: 0`) must fail, not build a different
    test set than the one written down.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")


def _check_source(value: dict[str, Any]) -> dict[str, Any]:
    """Validate a source config as `build_source` would, without reading any data."""
    build_source(value)
    return value


type SourceSettings = Annotated[dict[str, Any], AfterValidator(_check_source)]


class Concat(_Model):
    """Join consecutive phrases of one group (a book chapter) into long clips.

    Long recordings behave differently from short phrases (models cut them into
    windows, and hallucinate at the seams), so they get their own clips. Phrases are
    grouped, sorted by id within a group, and joined in that order until a clip reaches
    its drawn length.

    Attributes:
        seconds: Target length of each long clip, drawn per clip; a clip never gets
            longer than the high end unless a single phrase is, and a leftover shorter
            than the low end is dropped.
        gap: Digital silence between joined phrases, drawn per gap. Noise over the whole
            clip is a condition's job, so the clean long clip stays clean.
        group_by: `id_prefix` groups by the record id up to its last `separator`
            (`1089-134686-0000` -> `1089-134686`); any other value is a `meta` key.
        separator: Separator for `id_prefix`.
    """

    seconds: Range
    gap: Range = 0.5
    group_by: str = "id_prefix"
    separator: str = Field(default="-", min_length=1)


class Dialogue(_Model):
    """Two speakers taking turns, one per channel, like a call recorded in stereo.

    Speakers are paired at random (two different people), and their phrases alternate:
    A, B, A, B. Each channel holds only its speaker, with digital silence while the other
    talks, and gets its own speech truth, so components are scored per channel.

    Attributes:
        seconds: Target length of each dialogue, drawn per dialogue; a dialogue shorter
            than the low end (a speaker ran out of phrases) is dropped.
        turn_gap: Time from the end of one turn to the start of the next, drawn per
            turn. Negative is an interruption: the turns overlap, but a turn never starts
            before the one it interrupts, nor before its speaker's previous turn ended.
        speaker_by: `id_head` takes the record id up to its first `separator`
            (`1089-134686-0000` -> `1089`, the LibriSpeech speaker); any other value is a
            `meta` key that names the speaker.
        separator: Separator for `id_head`.
    """

    seconds: Range
    turn_gap: Range = (-0.3, 1.0)
    speaker_by: str = "id_head"
    separator: str = Field(default="-", min_length=1)


class SpeechInput(_Model):
    """Where source phrases come from and how many to take.

    Attributes:
        source: A source config, exactly as `paribus.engine.data.build_source` takes it.
        take: Number of phrases to keep from this source (long clips, with `concat`).
        duration: Keep only phrases whose length in seconds is within `[low, high]`;
            with `concat`, this filters the phrases before they are joined.
        concat: Join phrases into long clips before any condition is applied.
        dialogue: Pair speakers into two-channel dialogues before any condition; not
            together with `concat`.
        speaker_by: Write each phrase's speaker to `meta.speaker`, as
            `<source name>/<speaker>`, so a split can keep a speaker's records on one
            side (`keep_together: [speaker]`). `id_head` takes the record id up to its
            first `speaker_separator` (`1089-134686-0000` -> `1089`, the LibriSpeech
            speaker); any other value is a `meta` key that names the speaker. None
            writes no speaker, for sources that do not say who speaks (FLEURS).
        speaker_separator: Separator for `id_head`.
    """

    source: SourceSettings
    take: int = Field(ge=1)
    duration: Duration | None = None
    concat: Concat | None = None
    dialogue: Dialogue | None = None
    speaker_by: str | None = None
    speaker_separator: str = Field(default="-", min_length=1)

    @model_validator(mode="after")
    def _one_way_to_join(self) -> Self:
        """Reject `concat` with `dialogue`: a phrase goes into one kind of long clip."""
        if self.concat is not None and self.dialogue is not None:
            raise ValueError("a speech input takes concat or dialogue, not both")
        return self


class Background(_Model):
    """A pool of background audio (music, noise) mixed under speech or played alone.

    Attributes:
        source: A source config for the background clips.
        license_column: A `meta` key holding each clip's own license, for pools that mix
            licenses (MUSAN does). Needed when `licenses` is set.
        licenses: Allowed values of `license_column`; clips with any other license are
            left out of the pool.
        max_seconds: Keep only this many seconds from the middle of each clip. The pool
            is held in memory, so a pool of whole songs (hours of audio) needs a cap; the
            middle skips intros and fade-outs, and does not depend on the seed. None
            keeps whole clips.
    """

    source: SourceSettings
    license_column: str | None = None
    licenses: list[str] | None = None
    max_seconds: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _licenses_need_a_column(self) -> Self:
        """Reject an allow-list without the column it applies to, and the reverse."""
        if (self.license_column is None) != (self.licenses is None):
            raise ValueError("license_column and licenses go together")
        return self


class InsertPool(_Model):
    """A pool of phrases in another language, which `insert` puts into the speech.

    Unlike a background, every phrase keeps its language and its transcript: they become
    the inserted stretch's language truth and its part of the clip's reference. Take the
    pool from a different split than the speech when the corpus is parallel (FLEURS),
    or a phrase may get its own translation inserted into it.

    Attributes:
        source: A source config for the phrases; it must give each record a language.
        duration: Keep only phrases whose length in seconds is within `[low, high]`.
    """

    source: SourceSettings
    duration: Duration | None = None


@dataclass(frozen=True)
class PoolPhrase:
    """One phrase of an insert pool, as `OpContext.phrase` hands it to an operation.

    Attributes:
        id: `<source name>/<record id>`, noted in the clip's `meta` as `insert_id`.
        clip: Mono audio at the rate asked for, with its speech spans.
        language: The phrase's language code.
        reference: Its gold transcript, if the source has one.
    """

    id: str
    clip: Clip
    language: str
    reference: str | None


class OpContext(Protocol):
    """What an operation gets from the build for the one clip it is working on.

    Everything random goes through it, so a build stays reproducible from the seed, and
    every drawn setting lands in the clip's `meta`, so results can be sliced by it.
    """

    @property
    def rng(self) -> np.random.Generator:
        """The clip's random generator; draw from it, never from a global one."""
        ...

    @property
    def sample_rate(self) -> int:
        """Rate for a clip made from nothing: the recipe's, or 16000 if it is `native`."""
        ...

    def value(self, key: str, setting: Range, digits: int) -> float:
        """Draw a setting (fixed or a range), record it in `meta` under `key`, return it."""
        ...

    def note(self, key: str, value: MetaValue) -> None:
        """Record a value in `meta`; a repeated key gets `_2`, `_3`..."""
        ...

    def fill(self, fill: str, frames: int, floor_dbfs: float, sample_rate: int) -> Samples:
        """`frames` at `sample_rate` of `zero`, a noise `floor`, or a background's stretch."""
        ...

    def phrase(self, pool: str, sample_rate: int) -> PoolPhrase:
        """A random phrase of an insert pool at `sample_rate`, noted as `insert_id`."""
        ...

    @property
    def reference(self) -> str | None:
        """The clip's gold transcript so far: its phrase's, until an operation changes it."""
        ...

    def set_reference(self, text: str | None) -> None:
        """Replace the clip's gold transcript; None when it is no longer known."""
        ...


class Operation(_Model):
    """Base of every operation, built in or your own: its settings plus what it does.

    A subclass declares its settings as fields (validated when the recipe loads) and
    overrides `apply`. It becomes usable in recipes once registered with `register_op`.

    Attributes:
        shorthand: The setting a bare value stands for: `{gain: -20}` is `{gain: {db: -20}}`.
        starts_clip: True for an operation that makes a clip without speech from nothing
            (overrides `make`); it must be the first op of a `speech: none` condition.
        splits: True for an operation that cuts a clip into pieces (overrides `expand`).
            Every clip of a condition with such an operation is written as pieces of a
            group, with `group_id` and `offset`, even one that came out in one piece.
    """

    shorthand: ClassVar[str | None] = None
    starts_clip: ClassVar[bool] = False
    splits: ClassVar[bool] = False

    def apply(self, clip: Clip, ctx: OpContext) -> Clip:
        """Return the corrupted clip; keep `clip.speech` true to where speech now is."""
        raise NotImplementedError(f"{type(self).__name__} does not change a clip")

    def make(self, ctx: OpContext) -> Clip:
        """Return a new clip without speech (only for `starts_clip` operations)."""
        raise NotImplementedError(f"{type(self).__name__} does not make a clip")

    def expand(self, clip: Clip, ctx: OpContext) -> list[Clip]:
        """Return the clips this one becomes: itself corrupted, or its pieces (`splits`).

        The operations after this one run on every piece separately, each piece with its
        own copy of the `meta` drawn so far.
        """
        return [self.apply(clip, ctx)]

    def backgrounds(self) -> list[str]:
        """Names of the recipe backgrounds this operation draws from, checked at load."""
        return []

    def inserts(self) -> list[str]:
        """Names of the recipe insert pools this operation draws from, checked at load."""
        return []


_OPS: dict[str, type[Operation]] = {}


def register_op[O: type[Operation]](name: str) -> Callable[[O], O]:
    """Class decorator that makes an `Operation` usable in recipes as `name`.

    Raises:
        ValueError: If `name` is already taken, so two plugins cannot silently swap
            one operation for another.
    """

    def add(cls: O) -> O:
        """Register `cls` under `name` and return it unchanged."""
        if name in _OPS:
            raise ValueError(f"operation {name!r} is already registered by {_OPS[name]}")
        _OPS[name] = cls
        return cls

    return add


def _fill_backgrounds(fill: str) -> list[str]:
    """The background a fill names, or nothing for a built-in fill."""
    return [] if fill in _BUILT_IN_FILLS else [fill]


@register_op("mix")
class Mix(Operation):
    """Mix a background under the speech at `snr_db`, measured against the speech's RMS."""

    background: str
    snr_db: Range

    shorthand: ClassVar[str | None] = "background"

    def apply(self, clip: Clip, ctx: OpContext) -> Clip:
        """Draw the SNR, take a background stretch as long as the clip, mix it in."""
        snr_db = ctx.value("snr_db", self.snr_db, 2)
        background = ctx.fill(self.background, clip.frames, 0.0, clip.sample_rate)
        return ops.mix(clip, background, snr_db)

    def backgrounds(self) -> list[str]:
        """The background mixed in."""
        return [self.background]


@register_op("pad")
class Pad(Operation):
    """Add `before` and `after` seconds of `fill` around the speech.

    `fill` is `zero` (digital silence), `floor` (white noise at `floor_dbfs`) or the name
    of a background.
    """

    before: Range = 0.0
    after: Range = 0.0
    fill: str = "zero"
    floor_dbfs: float = -60.0

    def apply(self, clip: Clip, ctx: OpContext) -> Clip:
        """Draw both lengths in whole frames, record them, and pad with one fill."""
        rate = clip.sample_rate
        before = int(ops.draw(self.before, ctx.rng) * rate)
        after = int(ops.draw(self.after, ctx.rng) * rate)
        # Recorded from the frame counts, so the meta matches the audio exactly.
        ctx.note("pad_before", round(before / rate, 3))
        ctx.note("pad_after", round(after / rate, 3))
        filler = ctx.fill(self.fill, before + after, self.floor_dbfs, rate)
        return ops.pad(clip, filler[:before], filler[before:])

    def backgrounds(self) -> list[str]:
        """The fill's background, if it is one."""
        return _fill_backgrounds(self.fill)


@register_op("generate")
class Generate(Operation):
    """Make a clip without speech: `seconds` of `fill` (as in `Pad`).

    `sample_rate` is the new clip's rate; without it, the recipe's rate, or 16000 when
    the recipe keeps each file's own rate. `channels` is how many channels it has, all
    with the same fill.
    """

    fill: str
    seconds: Range
    floor_dbfs: float = -60.0
    sample_rate: int | None = Field(default=None, gt=0)
    channels: int = Field(default=1, ge=1)

    shorthand: ClassVar[str | None] = "fill"
    starts_clip: ClassVar[bool] = True

    def make(self, ctx: OpContext) -> Clip:
        """Draw the length and fill it, at the recipe's sample rate."""
        rate = self.sample_rate or ctx.sample_rate
        frames = int(ctx.value("seconds", self.seconds, 3) * rate)
        fill = ctx.fill(self.fill, frames, self.floor_dbfs, rate)
        return ops.generate(fill, rate, self.channels)

    def backgrounds(self) -> list[str]:
        """The fill's background, if it is one."""
        return _fill_backgrounds(self.fill)


@register_op("resample")
class Resample(Operation):
    """Change the sample rate, e.g. to 8000 to imitate narrowband telephony."""

    rate: int = Field(gt=0)

    shorthand: ClassVar[str | None] = "rate"

    def apply(self, clip: Clip, ctx: OpContext) -> Clip:
        """Resample, and record the rate the clip ends up at."""
        ctx.note("sample_rate_out", self.rate)
        return ops.resample(clip, self.rate)


@register_op("codec")
class Codec(Operation):
    """Encode with a lossy codec and decode back, keeping the codec's artifacts.

    `bitrate` (bits per second) applies to `opus` only.
    """

    name: Literal["pcm_mulaw", "pcm_alaw", "opus"]
    bitrate: int | None = Field(default=None, gt=0)

    shorthand: ClassVar[str | None] = "name"

    @model_validator(mode="after")
    def _bitrate_only_for_opus(self) -> Self:
        """Reject a bitrate for the PCM codecs, whose bitrate is fixed by the rate."""
        if self.bitrate is not None and self.name != "opus":
            raise ValueError(f"bitrate applies to opus only, not {self.name}")
        return self

    def apply(self, clip: Clip, ctx: OpContext) -> Clip:
        """Round-trip through the codec, and record which one (with its bitrate)."""
        ctx.note("codec", self.name if self.bitrate is None else f"{self.name}@{self.bitrate}")
        return ops.codec(clip, self.name, self.bitrate)


@register_op("gain")
class Gain(Operation):
    """Change the level by `db` decibels (negative is quieter)."""

    db: Range

    shorthand: ClassVar[str | None] = "db"

    def apply(self, clip: Clip, ctx: OpContext) -> Clip:
        """Draw the gain, record it, apply it."""
        return ops.gain(clip, ctx.value("gain_db", self.db, 2))


@register_op("bleed")
class Bleed(Operation):
    """Leak each channel into the others `db` below its level: echo or crosstalk on a line.

    The truth stays each channel's own speaker, so detections on the leaked voice count
    as errors. A mono clip passes through unchanged.
    """

    db: Range

    shorthand: ClassVar[str | None] = "db"

    @model_validator(mode="after")
    def _below_zero(self) -> Self:
        """Reject a leak at or above the channel's own level: that is mixing, not bleed."""
        if ops.bounds(self.db)[1] >= 0:
            raise ValueError(f"bleed db must be below 0, got {self.db}")
        return self

    def apply(self, clip: Clip, ctx: OpContext) -> Clip:
        """Draw the leak level, record it, apply it."""
        return ops.bleed(clip, ctx.value("bleed_db", self.db, 2))


@register_op("split")
class Split(Operation):
    """Cut a clip into windows, as a pipeline does before sending long audio to a model.

    `seconds` is the window length, drawn once per clip; `overlap` is how much each
    window repeats of the one before. Operations after `split` run on each piece, so
    the order matters: `[resample, split]` resamples the whole file, `[split, resample]`
    each piece.
    """

    seconds: Range
    overlap: float = Field(default=0.0, ge=0)

    shorthand: ClassVar[str | None] = "seconds"
    splits: ClassVar[bool] = True

    @model_validator(mode="after")
    def _overlap_below_window(self) -> Self:
        """Reject an overlap as long as the shortest window, which would never advance."""
        low = self.seconds[0] if isinstance(self.seconds, tuple) else self.seconds
        if low <= 0 or self.overlap >= low:
            raise ValueError(f"split needs seconds > 0 and overlap below it, got {self.seconds}")
        return self

    def expand(self, clip: Clip, ctx: OpContext) -> list[Clip]:
        """Draw the window length, record it and the overlap, and cut."""
        seconds = ctx.value("split_seconds", self.seconds, 3)
        ctx.note("split_overlap", self.overlap)
        return ops.split(clip, seconds, self.overlap)


@register_op("insert")
class Insert(Operation):
    """Put a phrase in another language into the speech, as when a caller switches language.

    `at` is where: `start` and `end` join the phrase before or after the speech, with
    `gap` seconds of digital silence between; `middle` cuts the speech in two between
    words and puts the phrase in the cut, with `gap` on both sides. The inserted phrase
    is brought to the RMS level of the speech, so its loudness does not give it away.
    """

    pool: str
    at: Literal["start", "middle", "end"]
    gap: Range = (0.2, 0.6)

    def apply(self, clip: Clip, ctx: OpContext) -> Clip:
        """Draw a phrase and a gap, put the phrase in, and record what went where.

        The transcript is the two joined in order at the start or end. In the middle it
        becomes unknown (None): the clip's speech spans say where words are, not which
        words, so its transcript cannot be cut at the same point.
        """
        phrase = ctx.phrase(self.pool, clip.sample_rate)
        gap = ctx.value("insert_gap", self.gap, 3)
        if self.at == "start":
            at, gaps, text = 0.0, (0.0, gap), _joined(phrase.reference, ctx.reference)
        elif self.at == "end":
            at, gaps, text = clip.seconds, (gap, 0.0), _joined(ctx.reference, phrase.reference)
        else:
            at, gaps, text = ops.pause_near_middle(clip), (gap, gap), None
        ctx.note("insert_language", phrase.language)
        ctx.note("insert_at", self.at)
        ctx.note("insert_seconds", round(phrase.clip.seconds, 3))
        ctx.set_reference(text)
        return ops.insert(clip, phrase.clip, at, gaps, phrase.language)

    def inserts(self) -> list[str]:
        """The insert pool the phrase comes from."""
        return [self.pool]


def _joined(first: str | None, second: str | None) -> str | None:
    """Two transcripts in order, or None if either is unknown."""
    return None if first is None or second is None else f"{first} {second}"


def _unwrap_op(value: Any) -> Operation:
    """Turn the YAML form `{mix: {...}}` or `{resample: 8000}` into a registered operation.

    Raises:
        ValueError: If the form is wrong, the operation is unknown, or its settings are
            invalid (the settings' own error is included).
    """
    if isinstance(value, Operation):
        return value
    if not isinstance(value, dict) or len(value) != 1:
        raise ValueError(f"an operation is a mapping with one key, one of: {', '.join(_OPS)}")
    ((name, settings),) = value.items()
    if name not in _OPS:
        raise ValueError(f"unknown operation {name!r}, known: {', '.join(_OPS)}")
    cls = _OPS[name]
    if not isinstance(settings, dict):
        if cls.shorthand is None:
            raise ValueError(f"operation {name!r} needs a mapping of settings")
        settings = {cls.shorthand: settings}
    return cls.model_validate(settings)


class Condition(_Model):
    """One way of corrupting the phrases.

    In a `paired` recipe every condition gets the same phrases; in a `population` recipe
    each phrase goes to exactly one condition, `share` of them to this one.

    Attributes:
        name: Becomes `meta.condition` and the audio subfolder; letters, digits, `_`, `-`.
        speech: `all` corrupts the source phrases it gets; `none` makes clips without
            speech, which must then start with `generate`.
        count: Number of clips for a `none` condition.
        share: In a `population` recipe, the fraction of all phrases that get this
            condition; set on every speech condition, and only there.
        languages: Only phrases in these languages get this condition (English inserted
            into English speech is no switch); all phrases when not set.
        ops: Operations applied in order.
    """

    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    speech: Literal["all", "none"] = "all"
    count: int | None = Field(default=None, ge=1)
    share: float | None = Field(default=None, gt=0, le=1)
    languages: list[str] | None = Field(default=None, min_length=1)
    ops: list[Operation] = Field(default_factory=list)

    @field_validator("ops", mode="before")
    @classmethod
    def _ops(cls, value: Any) -> Any:
        """Accept operations in their one-key YAML form."""
        return [_unwrap_op(item) for item in value] if isinstance(value, list) else value

    @model_validator(mode="after")
    def _generate_iff_no_speech(self) -> Self:
        """A clip is speech or made from nothing: a clip-making op comes first, and only then."""
        starts = [op.starts_clip for op in self.ops]
        if self.speech == "none":
            if not starts or not starts[0] or self.count is None:
                raise ValueError(
                    "speech: none needs count and must start with generate "
                    "(or another operation that makes a clip)"
                )
            if any(starts[1:]):
                raise ValueError("an operation that makes a clip can only be the first one")
        elif any(starts) or self.count is not None:
            raise ValueError("generate and count are only for speech: none")
        if self.speech == "none" and self.languages is not None:
            raise ValueError("languages picks phrases, so it needs speech: all")
        if self.speech == "none" and self.share is not None:
            raise ValueError("share divides phrases, so it needs speech: all; use count")
        return self


class Duplicates(_Model):
    """Copies of clips already in the set, as when a pipeline gets the same input twice.

    Attributes:
        share: Fraction of the speech clips, all conditions together, sent a second time.
        ops: Operations on the copy. None gives a byte-identical file; `gain` or `codec`
            give a near-duplicate, re-encoded on the way. What they draw is written to
            the copy's `meta` with a `duplicate_` prefix, apart from the original's.
    """

    share: float = Field(gt=0, le=1)
    ops: list[Operation] = Field(default_factory=list)

    @field_validator("ops", mode="before")
    @classmethod
    def _ops(cls, value: Any) -> Any:
        """Accept operations in their one-key YAML form."""
        return [_unwrap_op(item) for item in value] if isinstance(value, list) else value

    @model_validator(mode="after")
    def _one_clip_in_one_clip_out(self) -> Self:
        """A copy is one clip of the original: nothing made from nothing, no pieces."""
        if any(op.starts_clip or op.splits for op in self.ops):
            raise ValueError("duplicates take operations that change a clip, not make or split")
        return self


class Recipe(_Model):
    """A whole test set: inputs, backgrounds and conditions, reproducible from `seed`.

    Attributes:
        name: Name of the test set; becomes the output folder.
        seed: Seed of every random choice, so a recipe always builds the same clips.
        design: `paired` gives every speech condition the same phrases, so a difference
            between conditions comes from the condition (component benches);
            `population` gives each phrase to exactly one condition in known shares,
            like real traffic where a slice is part of the input (slice recovery).
        sample_rate: `native` keeps every file at its own rate, so only a `resample`
            operation changes it; a number resamples every phrase and background to it
            when they are loaded.
        channels: `keep` keeps every channel of a file (a stereo call stays stereo);
            `mono` averages them. Backgrounds are always mono and go on every channel.
        speech: Sources of the phrases that every speech condition corrupts.
        backgrounds: Background pools by name, referred to by `mix`, `pad` and `generate`.
        inserts: Pools of phrases in other languages by name, referred to by `insert`.
        conditions: The corruptions; names must be unique.
        duplicates: Copies of some speech clips, each with `meta.duplicate_of`; none
            when not set.
        plugins: Python modules with your own operations, imported by `load_recipe`
            before the conditions are read. Kept here so `sources.json` says which
            code a set was built with.
    """

    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    seed: int
    design: Literal["paired", "population"] = "paired"
    plugins: list[Annotated[str, Field(pattern=_MODULE)]] = Field(default_factory=list)
    sample_rate: Annotated[int, Field(gt=0)] | Literal["native"] = "native"
    channels: Literal["keep", "mono"] = "keep"
    speech: list[SpeechInput] = Field(min_length=1)
    backgrounds: dict[str, Background] = Field(default_factory=dict)
    inserts: dict[str, InsertPool] = Field(default_factory=dict)
    conditions: list[Condition] = Field(min_length=1)
    duplicates: Duplicates | None = None

    @field_validator("backgrounds")
    @classmethod
    def _background_names(cls, value: dict[str, Background]) -> dict[str, Background]:
        """Keep background names apart from the built-in fills, so `fill: zero` is unambiguous."""
        for name in value:
            if name in _BUILT_IN_FILLS:
                raise ValueError(f"background name {name!r} is reserved for the built-in fill")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Check that condition names are unique and every pool an operation uses exists.

        That includes the operations of `duplicates`.
        """
        names = [condition.name for condition in self.conditions]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"condition names repeat: {', '.join(duplicates)}")
        users = [(f"condition {c.name!r}", c.ops) for c in self.conditions]
        if self.duplicates is not None:
            users.append(("duplicates", self.duplicates.ops))
        for user, operations in users:
            for op in operations:
                for background in op.backgrounds():
                    if background not in self.backgrounds:
                        raise ValueError(f"{user} uses unknown background {background!r}")
                for pool in op.inserts():
                    if pool not in self.inserts:
                        raise ValueError(f"{user} uses unknown insert pool {pool!r}")
        return self

    @model_validator(mode="after")
    def _shares_fit_design(self) -> Self:
        """Shares belong to a population, all of its speech conditions, and add up to 1."""
        shares = [c.share for c in self.conditions if c.speech == "all"]
        if self.design == "paired":
            if any(share is not None for share in shares):
                raise ValueError("share is only for design: population")
            return self
        if not shares or any(share is None for share in shares):
            raise ValueError("design: population needs a share on every speech condition")
        total = sum(share for share in shares if share is not None)
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError(f"shares of the speech conditions add up to {total:g}, not 1")
        return self


class ObservedInput(_Model):
    """One source of real records, taken as they are.

    Attributes:
        source: A source config, exactly as `paribus.engine.data.build_source` takes it.
            Its `output`, `reference` and `meta` reach the set unchanged.
        limit: Keep only the first `limit` records in the source's own order; None keeps
            all. The order is the source's, so the same limit always gives the same
            records. Sampling by stratum is a separate step, not done here.
    """

    source: SourceSettings
    limit: int | None = Field(default=None, ge=1)


class ObservedRecipe(_Model):
    """A set of real records taken as they are: no corruption, no new audio.

    This is the way a user's own pipeline data (recordings with the transcripts the
    pipeline wrote, flags and metadata) enters paribus. Nothing is made up and nothing
    is changed: a pipeline output stays an `output` and is never turned into gold.

    Attributes:
        name: Name of the set; becomes the output folder.
        design: Always `observed`; it is what tells this recipe from a `Recipe`.
        audio: `link` keeps the recordings where they are and writes their absolute
            paths to the manifest (real recordings are large and often private);
            `copy` puts byte-identical copies in the set.
        records: The sources to read, in order; record ids must be unique across them.
    """

    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    design: Literal["observed"]
    audio: Literal["link", "copy"] = "link"
    records: list[ObservedInput] = Field(min_length=1)


def load_observed(path: Path) -> ObservedRecipe:
    """Read a recipe file with `design: observed` and validate it.

    Raises:
        ValidationError: If the recipe does not match `ObservedRecipe`.
    """
    with path.open(encoding="utf-8") as handle:
        return ObservedRecipe.model_validate(yaml.safe_load(handle))


def load_recipe(path: Path) -> Recipe:
    """Read a recipe file, import its `plugins`, and validate it.

    Plugins are imported first because the conditions can name operations they
    register. A plugin is found on `sys.path` or next to the recipe file.

    Raises:
        ImportError: If a plugin cannot be imported (the cause is chained).
        ValidationError: If the recipe does not match the models above.
    """
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    plugins = raw.get("plugins") if isinstance(raw, dict) else None
    if isinstance(plugins, list):
        _import_plugins([str(name) for name in plugins], path.resolve().parent)
    return Recipe.model_validate(raw)


def _import_plugins(names: list[str], folder: Path) -> None:
    """Import each module, looking in `folder` too, so their `register_op` calls run.

    Raises:
        ImportError: If a module is not found, naming it and the recipe's folder; an
            import that fails inside the module is raised as it is.
    """
    sys.path.insert(0, str(folder))
    try:
        for name in names:
            try:
                importlib.import_module(name)
            except ModuleNotFoundError as error:
                missing = error.name or ""
                if name != missing and not name.startswith(missing + "."):
                    raise  # the plugin exists, but something it imports does not
                raise ImportError(
                    f"recipe plugin {name!r} not found on sys.path or in {folder}"
                ) from error
    finally:
        sys.path.remove(str(folder))
