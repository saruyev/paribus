"""Build a test set from a recipe: phrases x conditions -> wav files + a paribus manifest.

Usage: `python -m testsets.build RECIPE --out DIR [--force]`

The set is written to `DIR/<recipe name>/`: `audio/<condition>/...wav`, `manifest.jsonl`
(read it with a `manifest` source) and `sources.json` (every input with its revision and
license). It is built in a temporary folder next to the target and moved into place at
the end, so an interrupted build never leaves a half-written set behind.

Every clip has its own random generator seeded from (recipe seed, condition, clip
number), so a rebuild gives byte-identical files. In a `paired` recipe adding a condition
changes no existing clip; in a `population` one it re-deals the phrases
(`testsets.population`).
"""

import argparse
import itertools
import json
import shutil
import wave
import zlib
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from paribus.engine.audio import load_audio
from paribus.engine.data import build_source
from paribus.engine.types import MetaValue, SampleRecord
from testsets import ops
from testsets.observed import write_observed
from testsets.ops import Clip, Samples, Span
from testsets.population import allocate, rank
from testsets.recipe import (
    Background,
    Concat,
    Condition,
    Dialogue,
    InsertPool,
    PoolPhrase,
    Range,
    Recipe,
    SpeechInput,
    load_observed,
    load_recipe,
)

# Rate of clips made from nothing when the recipe keeps every file at its own rate.
_DEFAULT_RATE = 16000


@dataclass(frozen=True)
class Voice:
    """Who speaks on one channel of a dialogue, and what they say.

    Attributes:
        speaker: The speaker's name, as `Dialogue.speaker_by` found it.
        reference: That speaker's gold transcripts in turn order, if the source has them.
    """

    speaker: str
    reference: str | None


@dataclass(frozen=True)
class Phrase:
    """A source phrase, decoded once and corrupted by every speech condition.

    Attributes:
        key: `<source name>/<record id>`, unique across the recipe's inputs; a long clip
            made by `concat` is `<first part's key>+<number of parts>`.
        record_id: Id of the (first) source record, used for grouping and ordering.
        language: Expected language, from the source record.
        reference: Gold transcript, if the source has one.
        clip: Mono audio at the recipe's sample rate, with ground-truth speech spans.
        truth: `alignment` if the spans come from the source, `utterance_bounds` if
            they are just the whole phrase.
        meta: The source record's metadata, plus what `concat` adds; it goes into the
            built record, so slice search can use the source's own columns.
        origin: The source file, when `clip` is that whole file unchanged (its own rate,
            all of it); a condition without operations then copies it byte for byte.
        voices: For a dialogue, who speaks on each channel; empty otherwise.
    """

    key: str
    record_id: str
    language: str | None
    reference: str | None
    clip: Clip
    truth: str
    meta: dict[str, MetaValue] = field(default_factory=dict)
    origin: Path | None = None
    voices: tuple[Voice, ...] = ()


@dataclass(frozen=True)
class Pool:
    """Background clips of one recipe background, decoded once.

    Attributes:
        clips: (clip id, clip) pairs, mono, at the recipe's rate or, if it is `native`,
            at each file's own rate.
        licenses: Number of clips in the pool under each license, for `sources.json`.
        used: How many built clips took a stretch of this pool, for `sources.json`.
    """

    clips: list[tuple[str, Clip]]
    licenses: Counter[str] = field(default_factory=Counter)
    used: Counter[str] = field(default_factory=Counter)
    _resampled: dict[tuple[str, int], Samples] = field(default_factory=dict, init=False, repr=False)

    def pick(self, rng: np.random.Generator, sample_rate: int) -> tuple[str, Samples]:
        """Choose one clip at random, count it as used, return it at `sample_rate`.

        A whole background clip is resampled once per rate and kept, so a stretch of
        it is cut from the same samples whichever clip it goes under.
        """
        clip_id, clip = self.clips[int(rng.integers(len(self.clips)))]
        self.used[clip_id] += 1
        if clip.sample_rate == sample_rate:
            return clip_id, clip.samples[0]
        key = (clip_id, sample_rate)
        if key not in self._resampled:
            self._resampled[key] = ops.resample(clip, sample_rate).samples[0]
        return clip_id, self._resampled[key]


@dataclass(frozen=True)
class PhrasePool:
    """Phrases of one recipe insert pool, decoded once.

    Attributes:
        phrases: The pool's phrases, mono, at the recipe's rate or each file's own.
        used: How many built clips took each phrase, for `sources.json`.
    """

    phrases: list[PoolPhrase]
    used: Counter[str] = field(default_factory=Counter)
    _resampled: dict[tuple[str, int], Clip] = field(default_factory=dict, init=False, repr=False)

    def pick(self, rng: np.random.Generator, sample_rate: int) -> PoolPhrase:
        """Choose one phrase at random, count it as used, return it at `sample_rate`.

        A phrase is resampled once per rate and kept, as in `Pool.pick`.
        """
        phrase = self.phrases[int(rng.integers(len(self.phrases)))]
        self.used[phrase.id] += 1
        if phrase.clip.sample_rate == sample_rate:
            return phrase
        key = (phrase.id, sample_rate)
        if key not in self._resampled:
            self._resampled[key] = ops.resample(phrase.clip, sample_rate)
        return replace(phrase, clip=self._resampled[key])


@dataclass
class _Context:
    """The `OpContext` of one clip: its generator, its `meta`, and the build's fills.

    Every drawn setting is written down, so slice search can later tell which SNR or
    pad length a clip got.

    Attributes:
        rng: The clip's own generator.
        meta: What the clip's operations drew and noted.
        sample_rate: Rate of clips made from nothing (`OpContext.sample_rate`).
        pools: Decoded backgrounds by name, for `fill`.
        phrases: Decoded insert pools by name, for `phrase`.
        reference: The clip's gold transcript, as operations leave it.
    """

    rng: np.random.Generator
    meta: dict[str, MetaValue]
    sample_rate: int
    pools: Mapping[str, Pool]
    phrases: Mapping[str, PhrasePool] = field(default_factory=dict)
    reference: str | None = None

    def value(self, key: str, setting: Range, digits: int) -> float:
        """Draw a setting (fixed or a range), record it rounded under `key`, return it."""
        drawn = ops.draw(setting, self.rng)
        self.note(key, round(drawn, digits))
        return drawn

    def note(self, key: str, value: MetaValue) -> None:
        """Set `meta[key]`, or `key_2`, `key_3`... when an operation repeats in a condition."""
        name, number = key, 1
        while name in self.meta:
            number += 1
            name = f"{key}_{number}"
        self.meta[name] = value

    def fork(self) -> "_Context":
        """A context for one piece after a split: the same generator, its own `meta`."""
        return replace(self, meta=dict(self.meta))

    def fill(self, fill: str, frames: int, floor_dbfs: float, sample_rate: int) -> Samples:
        """Make `frames` of digital zero, a noise floor, or a random background stretch."""
        if fill == "zero":
            return ops.zeros(frames)
        if fill == "floor":
            return ops.noise_floor(frames, floor_dbfs, self.rng)
        background_id, samples = self.pools[fill].pick(self.rng, sample_rate)
        self.note("background_id", background_id)
        return ops.excerpt(samples, frames, self.rng) if frames else ops.zeros(0)

    def phrase(self, pool: str, sample_rate: int) -> PoolPhrase:
        """Pick a phrase of an insert pool at `sample_rate` and note its id."""
        phrase = self.phrases[pool].pick(self.rng, sample_rate)
        self.note("insert_id", phrase.id)
        return phrase

    def set_reference(self, text: str | None) -> None:
        """Replace the clip's gold transcript."""
        self.reference = text


@dataclass(frozen=True)
class _Made:
    """A finished clip and what is known about it, ready to be written."""

    condition: Condition
    number: int
    phrase: Phrase | None
    clip: Clip
    meta: dict[str, MetaValue]
    reference: str | None
    copy: Path | None = None
    part: int | None = None  # the piece's number, in a condition that splits
    duplicate_of: str | None = None  # the original clip's id, for a duplicate


def build(recipe: Recipe, out_dir: Path, force: bool = False) -> Path:
    """Build the recipe's test set under `out_dir` and return its manifest path.

    Raises:
        FileExistsError: If the set already exists and `force` is not set.
        ValueError: If an input has fewer usable phrases than the recipe takes.
    """
    target = out_dir / recipe.name
    if target.exists() and not force:
        raise FileExistsError(f"{target} exists; pass --force to rebuild it")
    partial = out_dir / f".{recipe.name}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    phrases = _load_phrases(recipe)
    pools = {
        name: _load_pool(background, _fixed_rate(recipe))
        for name, background in recipe.backgrounds.items()
    }
    inserts = {
        name: _load_phrase_pool(name, insert, _fixed_rate(recipe))
        for name, insert in recipe.inserts.items()
    }
    run = _Build(recipe, pools, inserts)
    dealt = _phrases_by_condition(recipe, phrases)
    made = [clip for c in recipe.conditions for clip in run.clips(c, dealt.get(c.name, []))]
    made += run.duplicates(made)
    records = [record for clip in made for record in _write_clip(partial, clip)]
    _write_manifest(partial / "manifest.jsonl", records)
    _write_sources(partial / "sources.json", run, records)
    shutil.rmtree(target, ignore_errors=True)
    partial.rename(target)
    return target / "manifest.jsonl"


def _phrases_by_condition(recipe: Recipe, phrases: list[Phrase]) -> dict[str, list[Phrase]]:
    """The phrases each speech condition corrupts: all of them, or its deal in a population."""
    if recipe.design == "population":
        return allocate(phrases, recipe.conditions, recipe.seed)
    return {c.name: phrases for c in recipe.conditions if c.speech == "all"}


def _load_phrases(recipe: Recipe) -> list[Phrase]:
    """Decode every input's phrases and take `take` of each, chosen by the seed.

    Raises:
        ValueError: If two inputs share a source name, or an input has too few phrases
            within its duration filter.
    """
    phrases: list[Phrase] = []
    for number, speech in enumerate(recipe.speech):
        rng = np.random.default_rng([recipe.seed, number])
        candidates = _candidates(speech, _fixed_rate(recipe), recipe.channels == "mono")
        if speech.concat is not None:
            _check_joinable(candidates, number)
            packer = _Packer(speech.concat, np.random.default_rng([recipe.seed, number, 1]))
            candidates = packer.pack(candidates)
        if speech.dialogue is not None:
            _check_mono(candidates, number)
            talks = _Dialogues(speech.dialogue, np.random.default_rng([recipe.seed, number, 2]))
            candidates = talks.make(candidates)
        if len(candidates) < speech.take:
            kind = (
                "long clips"
                if speech.concat
                else "dialogues"
                if speech.dialogue
                else "phrases within its duration filter"
            )
            raise ValueError(
                f"speech input {number} has {len(candidates)} {kind}, "
                f"the recipe takes {speech.take}"
            )
        chosen = sorted(rng.choice(len(candidates), size=speech.take, replace=False))
        phrases.extend(candidates[index] for index in chosen)
    keys = [phrase.key for phrase in phrases]
    if len(set(keys)) != len(keys):
        raise ValueError("two speech inputs share a source name; give them distinct `name`s")
    return phrases


def _check_joinable(phrases: list[Phrase], number: int) -> None:
    """Require one sample rate and one channel count across the phrases `concat` joins.

    With a fixed recipe rate and `channels: mono` this always holds. Otherwise the files
    must already agree, because joining 8 kHz and 16 kHz audio, or mono and stereo, would
    need a silent conversion.

    Raises:
        ValueError: If the phrases differ in rate or channels, listing what was found.
    """
    for what, unit, values in [
        ("sample rates", " Hz", {phrase.clip.sample_rate for phrase in phrases}),
        ("channel counts", "", {phrase.clip.channels for phrase in phrases}),
    ]:
        if len(values) > 1:
            listed = ", ".join(str(value) for value in sorted(values))
            raise ValueError(
                f"speech input {number} joins phrases with concat, but they have different "
                f"{what} ({listed}{unit}); set the recipe's sample_rate to one rate "
                "and channels to mono"
            )


def _fixed_rate(recipe: Recipe) -> int | None:
    """The rate every input is resampled to on load, or None to keep each file's own."""
    return None if recipe.sample_rate == "native" else recipe.sample_rate


def _candidates(speech: SpeechInput, sample_rate: int | None, mono: bool) -> list[Phrase]:
    """Decode an input's records and keep those within its duration filter.

    `sample_rate` None keeps every file at its own rate; `mono` averages its channels.
    """
    source = build_source(speech.source)
    candidates = []
    for record in source.records():
        spans = record.speech_segments
        audio = load_audio(record, sample_rate)
        downmix = mono and audio.samples.shape[0] > 1
        samples = audio.mono()[None, :] if downmix else audio.samples
        clip = Clip(samples, audio.sample_rate, [list(spans or [])])
        # Unchanged means: the whole file at its own rate, with all its channels.
        unchanged = sample_rate is None and record.channel is None and not downmix
        if speech.duration is not None and not (
            speech.duration[0] <= clip.seconds <= speech.duration[1]
        ):
            continue
        if spans is None:  # no ground truth from the source: the whole phrase is speech
            clip = replace(clip, speech=[[(0.0, clip.seconds)]])
        phrase = Phrase(
            key=f"{source.name}/{record.id}",
            record_id=record.id,
            language=record.language,
            reference=record.reference,
            clip=clip,
            truth="alignment" if spans is not None else "utterance_bounds",
            meta=dict(record.meta),
            origin=record.audio if unchanged else None,
        )
        candidates.append(_with_speaker(phrase, speech, source.name))
    return candidates


def _with_speaker(phrase: Phrase, speech: SpeechInput, source: str) -> Phrase:
    """Add `meta.speaker` (`<source>/<speaker>`) when the input names speakers.

    The source name keeps two sources' speakers apart: speaker 19 of LibriSpeech and
    speaker 19 of another corpus are not one person, and must not be split together.

    Args:
        phrase: A phrase just read from the input.
        speech: The input's settings, with `speaker_by`.
        source: The input's source name.

    Raises:
        ValueError: If naming speakers by a `meta` key the phrase does not have.
    """
    if speech.speaker_by is None:
        return phrase
    speaker = speaker_of(phrase, speech.speaker_by, speech.speaker_separator)
    return replace(phrase, meta={**phrase.meta, "speaker": f"{source}/{speaker}"})


@dataclass(frozen=True)
class _Packer:
    """Joins consecutive phrases of each group into long clips of the drawn lengths.

    Attributes:
        concat: The input's `concat` settings.
        rng: Generator for target lengths and gaps, separate from phrase selection, so
            adding `concat` to one input does not change what other inputs pick.
    """

    concat: Concat
    rng: np.random.Generator

    def pack(self, phrases: list[Phrase]) -> list[Phrase]:
        """Group phrases and pack each group, in group-key order, into long clips.

        Within a group phrases follow their record ids, so the parts of a clip follow
        each other as in the source (a book chapter, read aloud).
        """
        groups: dict[str, list[Phrase]] = {}
        for phrase in phrases:
            groups.setdefault(self._group_of(phrase), []).append(phrase)
        packed: list[Phrase] = []
        for group, members in sorted(groups.items()):
            ordered = sorted(members, key=lambda member: member.record_id)
            packed.extend(self._pack_group(group, ordered))
        return packed

    def _pack_group(self, group: str, phrases: list[Phrase]) -> list[Phrase]:
        """Pack one group's phrases, in order, into clips between the `seconds` bounds.

        A clip is closed when it reaches its drawn target, or early when the next phrase
        would push it past the high bound. A clip shorter than the low bound is dropped.
        """
        low, high = ops.bounds(self.concat.seconds)
        packed: list[Phrase] = []
        current: list[tuple[float, Phrase]] = []  # (silence before, phrase)
        target = ops.draw(self.concat.seconds, self.rng)

        def close() -> None:
            """Keep the current clip if it is long enough, and start the next one."""
            nonlocal current, target
            if current and _length(current) >= low:
                packed.append(self._join(group, current))
            current, target = [], ops.draw(self.concat.seconds, self.rng)

        for phrase in phrases:
            gap = ops.draw(self.concat.gap, self.rng) if current else 0.0
            if current and _length(current) + gap + phrase.clip.seconds > high:
                close()
                gap = 0.0
            current.append((gap, phrase))
            if _length(current) >= target:
                close()
        close()
        return packed

    def _group_of(self, phrase: Phrase) -> str:
        """The group a phrase belongs to: its id prefix, or a value from its metadata.

        Raises:
            ValueError: If grouping by a `meta` key the phrase does not have.
        """
        if self.concat.group_by == "id_prefix":
            return phrase.record_id.rsplit(self.concat.separator, 1)[0]
        if self.concat.group_by not in phrase.meta:
            raise ValueError(f"phrase {phrase.key} has no meta {self.concat.group_by!r}")
        return str(phrase.meta[self.concat.group_by])

    def _join(self, group: str, parts: list[tuple[float, Phrase]]) -> Phrase:
        """Join phrases into one with `ops.join`, each after its silence."""
        phrases = [phrase for _, phrase in parts]
        first = phrases[0]
        clip = first.clip
        for gap, phrase in parts[1:]:
            clip = ops.join(clip, ops.zeros(int(gap * clip.sample_rate)), phrase.clip)
        references = [phrase.reference for phrase in phrases if phrase.reference]
        aligned = all(phrase.truth == "alignment" for phrase in phrases)
        return Phrase(
            key=f"{first.key}+{len(phrases)}",
            record_id=first.record_id,
            language=first.language,
            reference=" ".join(references) if references else None,
            clip=clip,
            truth="alignment" if aligned else "utterance_bounds",
            meta={**first.meta, "concat_parts": len(phrases), "concat_group": group},
        )


@dataclass
class _Dialogues:
    """Pairs speakers and lays their phrases out as two-channel dialogues.

    Attributes:
        dialogue: The input's `dialogue` settings.
        rng: Generator for the pairing, lengths and turn gaps, separate from phrase
            selection, so adding `dialogue` to one input does not change other inputs.
    """

    dialogue: Dialogue
    rng: np.random.Generator

    def make(self, phrases: list[Phrase]) -> list[Phrase]:
        """Group phrases by speaker, pair speakers at random, and talk each pair out.

        With an odd number of speakers, the one left over takes part in no dialogue.
        """
        speakers: dict[str, list[Phrase]] = {}
        by, separator = self.dialogue.speaker_by, self.dialogue.separator
        for phrase in phrases:
            speakers.setdefault(speaker_of(phrase, by, separator), []).append(phrase)
        names = sorted(speakers)
        order = [names[index] for index in self.rng.permutation(len(names))]
        made: list[Phrase] = []
        for first, second in zip(order[::2], order[1::2], strict=False):
            pair = [sorted(speakers[name], key=lambda p: p.record_id) for name in (first, second)]
            made.extend(self._talk((first, second), pair))
        return made

    def _talk(self, names: tuple[str, str], queues: list[list[Phrase]]) -> list[Phrase]:
        """Alternate the two speakers' phrases into dialogues between the `seconds` bounds.

        A dialogue is closed when it reaches its drawn target, or early when the next
        turn would end past the high bound; the turn then opens the next dialogue. The
        pair stops when the speaker whose turn it is has no phrases left.
        """
        low, high = ops.bounds(self.dialogue.seconds)
        made: list[Phrase] = []
        turns: list[tuple[int, float, Phrase]] = []
        target = ops.draw(self.dialogue.seconds, self.rng)
        channel, cursor = 0, [0, 0]
        while cursor[channel] < len(queues[channel]):
            phrase = queues[channel][cursor[channel]]
            cursor[channel] += 1
            start = self._next_start(turns, channel)
            if turns and start + phrase.clip.seconds > high:
                made += [self._finish(names, turns)] if _end(turns) >= low else []
                turns, target, start = [], ops.draw(self.dialogue.seconds, self.rng), 0.0
            turns.append((channel, start, phrase))
            if _end(turns) >= target:
                made.append(self._finish(names, turns))
                turns, target = [], ops.draw(self.dialogue.seconds, self.rng)
            channel = 1 - channel
        if turns and _end(turns) >= low:
            made.append(self._finish(names, turns))
        return made

    def _next_start(self, turns: list[tuple[int, float, Phrase]], channel: int) -> float:
        """Start of the next turn on `channel`: a drawn gap after the last turn.

        It never starts before the turn it follows, and never before the same speaker's
        previous turn has ended: one person does not talk over themselves.
        """
        if not turns:
            return 0.0
        _, start, phrase = turns[-1]
        after = max(start, start + phrase.clip.seconds + ops.draw(self.dialogue.turn_gap, self.rng))
        own = [begin + p.clip.seconds for ch, begin, p in turns if ch == channel]
        return max([after, *own])

    def _finish(self, names: tuple[str, str], turns: list[tuple[int, float, Phrase]]) -> Phrase:
        """Lay the turns out on two channels and describe the dialogue."""
        first = turns[0][2]
        clip = ops.lay([(ch, start, p.clip) for ch, start, p in turns], 2, first.clip.sample_rate)
        voices = tuple(
            Voice(
                name,
                " ".join(p.reference for ch, _, p in turns if ch == index and p.reference) or None,
            )
            for index, name in enumerate(names)
        )
        overlap = sum(
            max(0.0, start + phrase.clip.seconds - later)
            for (_, start, phrase), (_, later, _) in itertools.pairwise(turns)
        )
        source = first.key.split("/", 1)[0]
        return Phrase(
            key=f"{source}/dialogue-{names[0]}-{names[1]}-{first.record_id}",
            record_id=first.record_id,
            language=first.language,
            reference=None,
            clip=clip,
            truth="alignment"
            if all(p.truth == "alignment" for _, _, p in turns)
            else "utterance_bounds",
            meta={"dialogue_turns": len(turns), "dialogue_overlap": round(overlap, 3)},
            voices=voices,
        )


def speaker_of(phrase: Phrase, by: str, separator: str) -> str:
    """The phrase's speaker: the head of its id, or a value from its metadata.

    Args:
        phrase: The phrase whose speaker is wanted.
        by: `id_head` for the record id up to the first `separator`, or a `meta` key.
        separator: Separator for `id_head`.

    Raises:
        ValueError: If naming speakers by a `meta` key the phrase does not have.
    """
    if by == "id_head":
        return phrase.record_id.split(separator, 1)[0]
    if by not in phrase.meta:
        raise ValueError(f"phrase {phrase.key} has no meta {by!r}")
    return str(phrase.meta[by])


def _end(turns: list[tuple[int, float, Phrase]]) -> float:
    """When the last of the turns stops, in seconds from the start of the dialogue."""
    return max(start + phrase.clip.seconds for _, start, phrase in turns)


def _check_mono(phrases: list[Phrase], number: int) -> None:
    """Require mono phrases at one rate for `dialogue`, which puts each on its own channel.

    Raises:
        ValueError: If a phrase has more than one channel, or the rates differ.
    """
    channels = {phrase.clip.channels for phrase in phrases}
    rates = {phrase.clip.sample_rate for phrase in phrases}
    if channels - {1} or len(rates) > 1:
        raise ValueError(
            f"speech input {number} builds dialogues, which need mono phrases at one rate "
            f"(found channels {sorted(channels)}, rates {sorted(rates)}); set the recipe's "
            "sample_rate to one rate and channels to mono"
        )


def _length(parts: list[tuple[float, Phrase]]) -> float:
    """Length in seconds of phrases joined with their silences."""
    return sum(gap + phrase.clip.seconds for gap, phrase in parts)


def _load_phrase_pool(name: str, insert: InsertPool, sample_rate: int | None) -> PhrasePool:
    """Decode an insert pool's phrases within its duration filter, as mono.

    Raises:
        ValueError: If a phrase has no language, or no phrase is left.
    """
    speech = SpeechInput(source=insert.source, take=1, duration=insert.duration)
    phrases = []
    for candidate in _candidates(speech, sample_rate, mono=True):
        if candidate.language is None:
            raise ValueError(f"insert pool {name!r}: {candidate.key} has no language")
        clip = candidate.clip
        phrases.append(PoolPhrase(candidate.key, clip, candidate.language, candidate.reference))
    if not phrases:
        raise ValueError(f"insert pool {name!r} has no phrase within its duration filter")
    return PhrasePool(phrases)


def _load_pool(background: Background, sample_rate: int | None) -> Pool:
    """Decode a background's clips, keeping only those whose license is allowed.

    `sample_rate` None keeps every clip at its file's rate; `Pool.pick` converts it.

    Raises:
        ValueError: If no clip is left after the license filter.
    """
    source = build_source(background.source)
    clips: list[tuple[str, Clip]] = []
    licenses: Counter[str] = Counter()
    for record in source.records():
        license_name = (
            str(record.meta.get(background.license_column, ""))
            if background.license_column
            else source.license
        )
        if background.licenses is not None and license_name not in background.licenses:
            continue
        audio = load_audio(record, sample_rate)
        clip = Clip(audio.mono()[None, :], audio.sample_rate, [[]])
        if background.max_seconds is not None:
            clip = _window(clip, background.max_seconds)
        clips.append((f"{source.name}/{record.id}", clip))
        licenses[license_name] += 1
    if not clips:
        raise ValueError(f"background source {source.name!r} has no clip with an allowed license")
    return Pool(clips=clips, licenses=licenses)


def _window(clip: Clip, seconds: float) -> Clip:
    """Keep `seconds` from the middle of a background clip; a shorter clip stays whole.

    The copy matters: a slice would keep the whole decoded song alive in memory.
    """
    frames = round(seconds * clip.sample_rate)
    if clip.frames <= frames:
        return clip
    start = (clip.frames - frames) // 2
    samples = clip.samples[:, start : start + frames].copy()
    return Clip(samples, clip.sample_rate, [[]])


@dataclass(frozen=True)
class _Build:
    """What stays the same for a whole build: the recipe and its decoded backgrounds.

    Attributes:
        recipe: The recipe being built.
        pools: Decoded background clips by background name; they count their own use.
        inserts: Decoded insert pools by name; they count their own use too.
    """

    recipe: Recipe
    pools: Mapping[str, Pool]
    inserts: Mapping[str, PhrasePool] = field(default_factory=dict)

    def clips(self, condition: Condition, phrases: list[Phrase]) -> list[_Made]:
        """Make every clip of one condition: one per phrase, or `count` without speech."""
        starts: list[tuple[Phrase | None, Clip | None]]
        if condition.speech == "none":
            assert condition.count is not None  # guaranteed by Condition's validator
            starts = [(None, None)] * condition.count
        else:
            starts = [
                (phrase, phrase.clip)
                for phrase in phrases
                if condition.languages is None or phrase.language in condition.languages
            ]
        salt = zlib.crc32(condition.name.encode())
        made_rate = _fixed_rate(self.recipe) or _DEFAULT_RATE
        grouped = any(op.splits for op in condition.ops)
        made = []
        for number, (phrase, clip) in enumerate(starts):
            rng = np.random.default_rng([self.recipe.seed, salt, number])
            reference = phrase.reference if phrase is not None else None
            meta: dict[str, MetaValue] = {"condition": condition.name}
            ctx = _Context(rng, meta, made_rate, self.pools, self.inserts, reference)
            copy = phrase.origin if phrase is not None and not condition.ops else None
            for part, (piece, piece_ctx) in enumerate(self.run(condition, clip, ctx)):
                piece_part = part if grouped else None
                made.append(
                    _Made(
                        condition,
                        number,
                        phrase,
                        piece,
                        piece_ctx.meta,
                        piece_ctx.reference,
                        copy,
                        piece_part,
                    )
                )
        return made

    def duplicates(self, made: list[_Made]) -> list[_Made]:
        """Copy `duplicates.share` of the whole speech clips, each run through its ops.

        Only whole clips with speech are copied (no pieces of a split, no clips made from
        nothing), chosen by a seeded hash of their id, so the choice does not depend on
        the order conditions are built in. A copy without ops reuses the original's
        bytes; with ops, it gets its own generator and its draws go to `duplicate_*`.
        """
        if self.recipe.duplicates is None:
            return []
        dup = self.recipe.duplicates
        whole = [m for m in made if m.phrase is not None and m.part is None]
        seed = self.recipe.seed
        whole.sort(key=lambda m: rank("duplicate", seed, _clip_id(m)))
        salt = zlib.crc32(b"duplicates")
        copies = []
        for number, original in enumerate(whole[: round(dup.share * len(whole))]):
            ctx = _Context(
                np.random.default_rng([seed, salt, number]),
                {},
                original.clip.sample_rate,
                self.pools,
                self.inserts,
                original.reference,
            )
            clip = original.clip
            for op in dup.ops:
                clip = op.apply(clip, ctx)
            drawn = {f"duplicate_{key}": value for key, value in ctx.meta.items()}
            copies.append(
                replace(
                    original,
                    clip=clip,
                    meta={**original.meta, **drawn},
                    reference=ctx.reference,
                    copy=None if dup.ops else original.copy,
                    duplicate_of=_clip_id(original),
                )
            )
        return copies

    def run(
        self, condition: Condition, clip: Clip | None, ctx: _Context
    ) -> list[tuple[Clip, _Context]]:
        """Run a condition's operations on one starting clip, giving the pieces it ends as.

        Without `split` that is one clip. After a split, each piece goes on with its own
        copy of the context, so what later operations draw lands in that piece's `meta`.
        """
        remaining = list(condition.ops)
        if clip is None:  # a no-speech condition: the validator put a clip-maker first
            clip = remaining.pop(0).make(ctx)
        pieces = [(clip, ctx)]
        for op in remaining:
            expanded = []
            for piece, piece_ctx in pieces:
                outs = op.expand(piece, piece_ctx)
                forked = len(outs) > 1
                expanded += [(out, piece_ctx.fork() if forked else piece_ctx) for out in outs]
            pieces = expanded
        return pieces


def _clip_id(made: _Made) -> str:
    """The id a whole clip is written under: `<condition>/<phrase key or number>`."""
    name = made.phrase.key if made.phrase is not None else f"{made.number:04d}"
    return f"{made.condition.name}/{name}"


def _write_clip(root: Path, made: _Made) -> list[SampleRecord]:
    """Write one clip as 16-bit wav and return its records, with the audio path relative.

    A clip whose speech is known per channel (a call with one speaker per channel) gives
    one record per channel of the same file, grouped by the clip, each with its own
    truth: that is how a pipeline that splits channels sends them to ASR. Any other clip
    gives one record with the clip's single truth, as before.
    """
    phrase, meta = made.phrase, made.meta
    name = phrase.key if phrase is not None else f"{made.number:04d}"
    group_id = offset = None
    if made.duplicate_of is not None:  # a copy: `<clip>+dup`, beside its original
        name = f"{name}+dup"
        meta = {**meta, "duplicate_of": made.duplicate_of}
    if made.part is not None:  # a piece: `<clip>/<part>`, grouped under the whole clip
        group_id, offset = f"{made.condition.name}/{name}", round(made.clip.offset, 4)
        name = f"{name}/{made.part:03d}"
        meta = {**meta, "split_part": made.part}
    folder = Path("audio") / made.condition.name
    if made.copy is not None:  # the original file, untouched
        relative = folder / f"{name}{made.copy.suffix.lower()}"
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(made.copy, root / relative)
    else:
        relative = folder / f"{name}.wav"
        _write_wav(root / relative, made.clip)
    if phrase is not None:
        meta = {**phrase.meta, **meta, "source_id": phrase.key, "speech_truth": phrase.truth}
    record = SampleRecord(
        id=f"{made.condition.name}/{name}",
        audio=relative,
        language=phrase.language if phrase else None,
        reference=made.reference,
        speech_segments=_rounded(made.clip.speech[0]) if not made.clip.per_channel else None,
        language_spans=_language_spans(made.clip, phrase.language) if phrase else None,
        group_id=group_id,
        offset=offset,
        meta=meta,
    )
    if not made.clip.per_channel:
        return [record]
    voices = phrase.voices if phrase is not None else ()
    return [
        record.model_copy(
            update={
                "id": f"{record.id}/ch{channel}",
                "channel": channel,
                "group_id": record.group_id or record.id,
                "speech_segments": _rounded(spans),
                **_voice_fields(record, voices, channel),
            }
        )
        for channel, spans in enumerate(made.clip.speech)
    ]


def _voice_fields(record: SampleRecord, voices: tuple[Voice, ...], channel: int) -> dict[str, Any]:
    """The reference and speaker of one channel's record, when the clip is a dialogue."""
    if channel >= len(voices):
        return {}
    voice = voices[channel]
    return {"reference": voice.reference, "meta": {**record.meta, "speaker": voice.speaker}}


def _language_spans(clip: Clip, language: str | None) -> list[tuple[float, float, str]] | None:
    """Each speech span with its language, for a clip with inserts; None for any other.

    A span inside an insert is in the insert's language, any other is in the phrase's.
    `insert` refuses clips with speech per channel, so the one list is the truth.

    Raises:
        ValueError: If the phrase has no language, so the rest of the speech has none.
    """
    if not clip.inserts:
        return None
    if language is None:
        raise ValueError("a clip with inserts needs its phrase's language")
    spans = []
    for start, end in _rounded(clip.speech[0]):
        middle = (start + end) / 2
        inside = [code for low, high, code in clip.inserts if low <= middle <= high]
        spans.append((start, end, inside[0] if inside else language))
    return spans


def _rounded(spans: list[Span]) -> list[Span]:
    """Round span edges to 0.1 ms, which is below one frame at any common rate."""
    return [(round(start, 4), round(end, 4)) for start, end in spans]


def _write_wav(path: Path, clip: Clip) -> None:
    """Write a clip as 16-bit PCM with all its channels, the format every tool reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # wav interleaves channels frame by frame: (frames, channels) in memory order.
    pcm = np.round(np.clip(clip.samples.T, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(clip.channels)
        out.setsampwidth(2)
        out.setframerate(clip.sample_rate)
        out.writeframes(pcm.tobytes())


def _write_manifest(path: Path, records: list[SampleRecord]) -> None:
    """Write records as JSONL, one per line, with audio paths relative to the manifest."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for record in records:
            row = record.model_dump(mode="json", exclude_none=True)
            row["audio"] = record.audio.as_posix()
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_sources(path: Path, run: _Build, records: list[SampleRecord]) -> None:
    """Write every input with its full config (dataset, revision) and license.

    It also counts the records of each condition, which in a population is the share
    of the input each slice really got.
    """
    recipe = run.recipe
    inputs: list[dict[str, Any]] = [
        {"role": "speech", "source": speech.source, "take": speech.take} for speech in recipe.speech
    ]
    for name, background in recipe.backgrounds.items():
        pool = run.pools[name]
        inputs.append(
            {
                "role": f"background:{name}",
                "source": background.source,
                "clips_in_pool_by_license": dict(sorted(pool.licenses.items())),
                "clips_used": pool.used.total(),
            }
        )
    for name, insert in recipe.inserts.items():
        phrase_pool = run.inserts[name]
        inputs.append(
            {
                "role": f"insert:{name}",
                "source": insert.source,
                "phrases_in_pool": len(phrase_pool.phrases),
                "phrases_used": phrase_pool.used.total(),
            }
        )
    document = {
        "recipe": recipe.name,
        "seed": recipe.seed,
        "plugins": recipe.plugins,
        "design": recipe.design,
        "inputs": inputs,
        "records_per_condition": dict(Counter(str(r.meta["condition"]) for r in records)),
        "duplicate_records": sum("duplicate_of" in r.meta for r in records),
    }
    path.write_text(json.dumps(document, indent=2, default=str) + "\n", encoding="utf-8")


def _is_observed(path: Path) -> bool:
    """Whether the recipe file says `design: observed`, which has its own model."""
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return isinstance(raw, dict) and raw.get("design") == "observed"


def main() -> None:
    """Command line: build one recipe."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    parser.add_argument("recipe", type=Path, help="recipe YAML file")
    parser.add_argument("--out", type=Path, required=True, help="folder to build the set in")
    parser.add_argument("--force", action="store_true", help="rebuild an existing set")
    args = parser.parse_args()
    if _is_observed(args.recipe):
        manifest = write_observed(load_observed(args.recipe), args.out, force=args.force)
    else:
        manifest = build(load_recipe(args.recipe), args.out, force=args.force)
    print(f"wrote {manifest}")


if __name__ == "__main__":
    main()
