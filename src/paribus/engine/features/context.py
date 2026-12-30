"""What a feature pack computes from: a record and the component answers about it.

Several packs need the same answers: the `audio` pack and the `asr_output` pack both
need the VAD's speech spans, one for the speech ratio, the other for words per second
of speech. A `RecordContext` fetches each answer once per record and shares it, and
keeps the expensive ones (VAD spans, tagger scores, level statistics) in the feature
cache, so a re-run reads them instead of decoding the audio and running a model again.

The models are built only when an answer is missing (`Component`): a re-run with every
answer cached loads no model at all.
"""

from collections.abc import Mapping
from functools import cache, cached_property
from typing import Any

from pydantic import BaseModel, TypeAdapter

from paribus.components.asr.pipeline import Transcription
from paribus.components.asr.sources import TranscriptSource
from paribus.components.tagger import TAGGERS, Tagger, Tags
from paribus.components.vad import VADS, Span, Vad
from paribus.engine.audio import AudioData, load_audio, probe_tracks
from paribus.engine.features.signal import (
    CLIP_LEVEL,
    MAX_SNR_DB,
    MIN_NOISE_S,
    AudioLevels,
    audio_levels,
    estimate_snr,
)
from paribus.engine.registry import Prepared
from paribus.engine.types import SampleRecord
from paribus.store.feature_cache import (
    CacheKey,
    FeatureCache,
    Fingerprint,
    cached,
    package_versions,
)

# Bumped by hand when this module starts storing VAD or tagger answers differently.
_VERSION = "1"

# How the cached answers are read back: one entry per channel.
_SPANS = TypeAdapter(list[list[Span]])
_TAGS = TypeAdapter(list[Tags])
_LEVELS = TypeAdapter(AudioLevels)
_SNR = TypeAdapter(list[float | None])


@cache
def _levels_fingerprint() -> Fingerprint:
    """Return the fingerprint of level statistics: the clip level and the loudness code.

    Raises:
        PackageNotFoundError: If `pyloudnorm` is not installed (the `features` extra).
    """
    versions = {**package_versions("pyloudnorm"), "feature": _VERSION}
    return Fingerprint(kind="levels", settings={"clip_level": CLIP_LEVEL}, versions=versions)


def _snr_fingerprint(vad: Fingerprint) -> Fingerprint:
    """Return the fingerprint of the SNR estimate: its limits and the VAD it is measured with."""
    versions = {"feature": _VERSION}
    settings = {"min_noise_s": MIN_NOISE_S, "max_snr_db": MAX_SNR_DB, "vad": vad.digest}
    return Fingerprint(kind="snr", settings=settings, versions=versions)


class Component[C: BaseModel, T]:
    """A component from YAML settings, built on first use, with the fingerprint of its answers.

    Attributes:
        kind: What the component is (`vad`, `tagger`), the fingerprint's kind.
        config: Its validated settings.
    """

    def __init__(self, kind: str, prepared: Prepared[C, T]) -> None:
        """Keep the settings; the model is not loaded yet."""
        self.kind = kind
        self.config = prepared.config
        self._prepared = prepared
        self._built: T | None = None

    def get(self) -> T:
        """Return the component, building it (loading its model) on the first call."""
        if self._built is None:
            self._built = self._prepared.build()
        return self._built

    @cached_property
    def fingerprint(self) -> Fingerprint:
        """Return the fingerprint of the component's answers, without building it.

        The versions are those of the distributions its config class lists in
        `packages`, plus this module's own version.
        """
        packages: tuple[str, ...] = getattr(type(self.config), "packages", ())
        versions = {**package_versions(*packages), "feature": _VERSION}
        return Fingerprint.of(self.kind, self.config, versions)


class Components:
    """The models every pack shares: one VAD, one tagger, and where transcripts come from.

    One VAD for every pack, so the speech ratio and words per second of speech are
    measured on the same speech.

    Attributes:
        vad: The VAD, built from its YAML settings on first use.
        tagger: The tagger, built from its YAML settings on first use.
        transcripts: Where a record's transcription comes from (the pipeline's existing
            output, or a stored pipeline run); None when the features need none.
    """

    def __init__(
        self,
        vad: Mapping[str, Any],
        tagger: Mapping[str, Any],
        transcripts: TranscriptSource | None = None,
    ) -> None:
        """Validate the VAD and tagger settings now, so a typo fails before any record.

        Raises:
            ValueError: If a `type` is missing or not registered.
            ValidationError: If settings do not match their type's config.
        """
        self.vad: Component[Any, Vad] = Component("vad", VADS.prepare(vad))
        self.tagger: Component[Any, Tagger] = Component("tagger", TAGGERS.prepare(tagger))
        self.transcripts = transcripts


class RecordContext:
    """One record and the answers about it, each fetched once and shared by every pack.

    Attributes:
        record: The record the features are computed for.
    """

    def __init__(self, record: SampleRecord, components: Components, cache: FeatureCache) -> None:
        """Keep the record; nothing is decoded or run until a pack asks for it."""
        self.record = record
        self._components = components
        self._cache = cache
        self._audio: AudioData | None = None
        self._speech: list[list[Span]] | None = None
        self._tags: list[Tags] | None = None
        self._levels: AudioLevels | None = None
        self._snr: list[float | None] | None = None
        self._transcription: Transcription | None = None
        self._transcribed = False

    def audio(self) -> AudioData:
        """Return the record's audio as it is (native rate, every channel), decoded once."""
        if self._audio is None:
            self._audio = load_audio(self.record)
        return self._audio

    def levels(self) -> AudioLevels:
        """Return duration, rate, codec and every channel's levels, from the cache when stored."""
        if self._levels is None:
            key = CacheKey.for_record(self.record, _levels_fingerprint())
            self._levels = cached(self._cache, key, _LEVELS, self._measure_levels)
        return self._levels

    def speech(self) -> list[list[Span]]:
        """Return the VAD's speech spans of every channel, from the cache when stored."""
        if self._speech is None:
            vad = self._components.vad
            key = CacheKey.for_record(self.record, vad.fingerprint)
            self._speech = cached(self._cache, key, _SPANS, lambda: vad.get().speech(self.audio()))
        return self._speech

    def tags(self) -> list[Tags]:
        """Return the tagger's group scores of every channel, from the cache when stored."""
        if self._tags is None:
            tagger = self._components.tagger
            key = CacheKey.for_record(self.record, tagger.fingerprint)
            self._tags = cached(self._cache, key, _TAGS, lambda: tagger.get().tags(self.audio()))
        return self._tags

    def snr(self) -> list[float | None]:
        """Return every channel's SNR estimate in dB, from the cache when stored.

        It follows the shared VAD, so a VAD with other settings has its own entries.
        """
        if self._snr is None:
            key = CacheKey.for_record(
                self.record, _snr_fingerprint(self._components.vad.fingerprint)
            )
            self._snr = cached(self._cache, key, _SNR, self._measure_snr)
        return self._snr

    def _measure_snr(self) -> list[float | None]:
        """Estimate each channel's SNR from its own speech spans."""
        audio = self.audio()
        speech = self.speech()
        return [
            estimate_snr(samples, audio.sample_rate, speech[channel])
            for channel, samples in enumerate(audio.samples)
        ]

    def _measure_levels(self) -> AudioLevels:
        """Decode the audio and measure it; the codec comes from the record's track header."""
        tracks = probe_tracks(self.record.audio)
        codec = tracks[self.record.track or 0].codec
        return audio_levels(self.audio(), codec)

    def transcription(self) -> Transcription | None:
        """Return the record's transcription, asked for once; None without a source or output."""
        if not self._transcribed:
            source = self._components.transcripts
            self._transcription = None if source is None else source.transcription(self.record)
            self._transcribed = True
        return self._transcription
