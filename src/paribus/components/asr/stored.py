"""A pipeline whose transcriptions are stored, so a record is transcribed only once.

Re-analysis must not re-transcribe (architecture section 13): a pipeline's answer for a
record is kept in the feature cache, next to VAD spans and tagger scores, and read back
when the same pipeline meets the same audio again. The key is the audio's hash and
channel, plus a fingerprint of everything that decides the answer: the ASR settings
from YAML (its `name` aside), the language the model was told, and what the model runs
on (`runtime()`: framework and version, device, precision, model build). A changed
setting, an upgrade or another GPU misses instead of returning a stale answer.

The price is not part of the key. What is stored is the transcripts, the times and the
usage; the price is computed on every read by the pipeline's current cost model, so a
new tariff needs no new transcription. A failed run is not stored, so the next run
tries again, as with every cached component.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter

from paribus.components.asr.cost import Usage
from paribus.components.asr.pipeline import Pipeline, Transcription
from paribus.engine.types import SampleRecord, Transcript
from paribus.store.feature_cache import CacheKey, FeatureCache, Fingerprint

# Bumped by hand when this module starts storing or reading transcriptions differently.
_VERSION = "1"

# `runtime()` entries that differ between two runs of the same model and so must not
# be part of the key: the sidecar's log file is a new temporary path each run.
_UNSTABLE_RUNTIME = frozenset({"log"})

# ASR config fields that only label a model in reports.
_LABEL_FIELDS = frozenset({"name"})


class _Stored(BaseModel):
    """What the cache keeps of one successful run: everything but the price.

    Attributes:
        transcripts: One transcript per channel.
        wall_ms: The run's round trip, as it was measured then.
        engine_ms: The engine's own time, if it reported one.
        usage: What the run used, priced again on every read.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    transcripts: list[Transcript]
    wall_ms: float
    engine_ms: float | None
    usage: Usage


_STORED = TypeAdapter(_Stored)


class StoredPipeline:
    """A `TranscriptSource` that runs a pipeline once per record and audio, then reads.

    Attributes:
        pipeline: The pipeline that runs on a miss.
        cache: Where runs are stored.
        language_from: `model` leaves the language to the model; `record` tells it the
            record's `language`, as a pipeline that passes it from metadata does.
    """

    def __init__(
        self,
        pipeline: Pipeline,
        cache: FeatureCache,
        language_from: Literal["model", "record"] = "model",
    ) -> None:
        """Keep the pipeline and the cache; nothing runs until a record is asked for."""
        self.pipeline = pipeline
        self.cache = cache
        self.language_from = language_from

    @property
    def name(self) -> str:
        """Return the pipeline's name."""
        return self.pipeline.name

    def transcription(self, record: SampleRecord) -> Transcription:
        """Return the stored run for `record`, or run the pipeline and store it.

        A stored run comes back marked `cached`, with the times measured then and the
        price computed now.

        Raises:
            ValueError: If the model cannot be told the record's language, or the
                audio does not decode (see `Pipeline.transcribe`).
        """
        language = record.language if self.language_from == "record" else None
        key = transcription_key(self.pipeline, record, language)
        stored = self.cache.get(key, _STORED)
        if stored is not None:
            return Transcription(
                transcripts=tuple(stored.transcripts),
                wall_ms=stored.wall_ms,
                engine_ms=stored.engine_ms,
                cost=self.pipeline.price(stored.usage),
                usage=stored.usage,
                cached=True,
            )
        run = self.pipeline.transcribe(record, language)
        if not run.failed and run.wall_ms is not None and run.usage is not None:
            kept = _Stored(
                transcripts=list(run.transcripts),
                wall_ms=run.wall_ms,
                engine_ms=run.engine_ms,
                usage=run.usage,
            )
            self.cache.put(key, kept, _STORED)
        return run


def transcription_key(pipeline: Pipeline, record: SampleRecord, language: str | None) -> CacheKey:
    """Return where `pipeline`'s run on `record`, told `language`, is stored.

    Reads the audio file to hash it, but does not decode it.
    """
    settings: dict[str, Any] = {
        "asr": {k: v for k, v in pipeline.config.asr_settings.items() if k not in _LABEL_FIELDS},
        "language": language,
    }
    # A pipeline of the one `asr` node keys as it always did, so stored runs stay valid.
    if len(pipeline.config.node_entries) > 1:
        settings["nodes"] = pipeline.config.node_entries
    runtime = {k: v for k, v in pipeline.runtime().items() if k not in _UNSTABLE_RUNTIME}
    fingerprint = Fingerprint(
        kind="asr", settings=settings, versions={**runtime, "pipeline": _VERSION}
    )
    return CacheKey.for_record(record, fingerprint)
