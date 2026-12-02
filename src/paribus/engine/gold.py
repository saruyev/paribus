"""Gold labels: whether a symptom is truly present, from a record's reference transcript.

Rung 3 of the quality ladder (architecture section 4) is a reference transcript: one a
test set builds in, or one the user has. With it, the symptoms the cheaper signals guess
at can be judged directly, by the same scoring as the ASR bench (`score_clip`):

- `hallucination`: text that was never said. On a clip without speech, any text at
  all (as the bench counts it); on a clip with speech, at least `min_inserted`
  inserted units that are also at least `insertion_rate` of the reference, so a stray
  extra word is not a hallucination but an invented sentence is.
- `high_error`: an error rate (WER, or CER for zh/ja) of at least `high_error_rate` on
  a clip with speech; None on a clip without speech, where `hallucination` says it.

A record has no speech when its ground-truth `speech_segments` are empty or its
reference has no words; it has speech when its reference has words. A record without a
reference, and not known to be silent, has no gold: it is unlabelled.

Gold is per row, like features and signals. A record whose transcription has one
transcript is one row (channel 0, or None for an output that does not name its
channel); one with several channels has no gold until test sets carry truth per
channel. A failed transcription has no gold either: the failure is recorded by the
`failed` feature, and a signal about text cannot be right or wrong about text that does
not exist.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

from paribus.components.asr.pipeline import Transcription
from paribus.components.asr.scoring import AsrClip, ClipScore, score_clip, units
from paribus.engine.types import SampleRecord

# The symptoms gold can judge, in the order results list them.
SYMPTOMS = ("hallucination", "high_error")


class GoldConfig(BaseModel):
    """Where a symptom starts, as judged against the reference.

    Attributes:
        min_inserted: Fewest inserted units that count as a hallucination on speech.
        insertion_rate: Smallest share of inserted units over reference units that
            counts as a hallucination on speech.
        high_error_rate: Smallest error rate that counts as `high_error`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_inserted: int = Field(default=3, ge=1)
    insertion_rate: float = Field(default=0.2, gt=0)
    high_error_rate: float = Field(default=0.3, gt=0)


@dataclass(frozen=True)
class GoldRow:
    """The true symptoms of one row.

    Attributes:
        record_id: The record's `id`.
        channel: The channel, or None for a row about all channels mixed.
        labels: Symptom -> whether it is present; None where gold cannot say.
    """

    record_id: str
    channel: int | None
    labels: Mapping[str, bool | None]


def gold_rows(
    record: SampleRecord, transcription: Transcription, config: GoldConfig
) -> list[GoldRow]:
    """Return the record's gold row, or none when it is unlabelled, multi-channel or failed."""
    has_speech = _has_speech(record)
    transcripts = transcription.transcripts
    if has_speech is None or transcription.failed or len(transcripts) != 1:
        return []
    clip = AsrClip(
        language=record.language,
        reference=record.reference,
        has_speech=has_speech,
        transcript=transcripts[0],
        duration_s=0.0,
        wall_ms=0.0,
        also_spoken=frozenset(language for _, _, language in record.language_spans or []),
    )
    channel = 0 if transcription.per_channel else None
    return [GoldRow(record.id, channel, labels(score_clip(clip), config))]


def labels(score: ClipScore, config: GoldConfig) -> dict[str, bool | None]:
    """Return every symptom of one scored clip, judged at the config's thresholds."""
    errors = score.errors
    if errors is None:
        return {"hallucination": bool(score.hallucinated), "high_error": None}
    inserted = errors.insertions
    insertion_rate = errors.rate(inserted) or 0.0
    error_rate = errors.rate(errors.total)
    return {
        "hallucination": inserted >= config.min_inserted
        and insertion_rate >= config.insertion_rate,
        "high_error": None if error_rate is None else error_rate >= config.high_error_rate,
    }


def _has_speech(record: SampleRecord) -> bool | None:
    """Return whether the record holds speech, from its truth; None when it has no truth.

    Speech without a reference is unlabelled too: there is nothing to count errors
    against.
    """
    if record.speech_segments is not None and not record.speech_segments:
        return False
    if record.reference is None:
        return None
    return bool(units(record.reference, record.language))
