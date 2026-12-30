"""The `asr_output` feature pack: cheap facts about what the ASR wrote, one row per channel.

These are the output heuristics of the quality ladder's first rung (architecture
section 4), model-agnostic and free:

- `failed`: the model failed on the record (recorded and measured, never skipped:
  section 10.2); every other value of the row is then None;
- `empty`: it wrote nothing;
- `words`: how much it wrote, in the units WER counts (characters for zh/ja);
- `words_per_speech_s`: words per second of speech the shared VAD found on the same
  channel; text with no speech under it has no rate (None);
- `repetition_ratio`: how much of the text repeats itself, from word n-grams; a model
  stuck in a loop ("thank you thank you thank you") scores high;
- `compression_ratio`: bytes of the text over bytes after zlib, the check Whisper
  itself uses for loops; repetitive text compresses well and scores high;
- `text_in_silence_ratio`: the share of words, by their timestamps, whose middle falls
  where the VAD heard no speech: a model writing over silence (a hallucination).
  None when the output has no word timestamps, which is unknown, not zero.

A transcription that says which channel spoke gives one row per channel of the audio
(a channel the model wrote nothing for gets an empty transcript). One that does not
(`per_channel=False`, an existing output with no channels on its segments) gives one
row with `channel=None`, measured against the speech of all channels together. A
record without a transcription gets no rows.
"""

import zlib
from bisect import bisect_right
from collections.abc import Sequence
from typing import Literal

from pydantic import Field

from paribus.components.asr.pipeline import Transcription
from paribus.components.asr.scoring import units
from paribus.components.vad import Span, union
from paribus.engine.features import (
    FeatureRow,
    FeatureSpec,
    FeatureValue,
    PackConfig,
    RecordContext,
    register_pack,
)
from paribus.engine.features.audio_pack import clip_spans
from paribus.engine.types import Transcript

SPECS = (
    FeatureSpec(
        name="failed",
        kind="bool",
        means="The model failed on the record; the row's other values are then empty.",
    ),
    FeatureSpec(name="empty", kind="bool", means="The model wrote no text."),
    FeatureSpec(
        name="words",
        kind="int",
        means="Words written (characters for Chinese and Japanese), as WER counts them.",
    ),
    FeatureSpec(
        name="words_per_speech_s",
        kind="float",
        unit="1/s",
        means="Words per second of VAD speech on the same channel; empty without speech.",
    ),
    FeatureSpec(
        name="repetition_ratio",
        kind="float",
        means="Share of word n-grams that repeat an earlier one; high for a model in a loop.",
    ),
    FeatureSpec(
        name="compression_ratio",
        kind="float",
        means="Text bytes over zlib-compressed bytes (Whisper's loop check); high when repetitive.",
    ),
    FeatureSpec(
        name="text_in_silence_ratio",
        kind="float",
        means=(
            "Share of timestamped words whose middle is outside the VAD's speech; "
            "empty without word timestamps. High means text written over silence."
        ),
    ),
)

# The values of a row whose transcription failed: nothing was written to measure.
_FAILED: dict[str, FeatureValue] = {
    "failed": True,
    **{spec.name: None for spec in SPECS if spec.name != "failed"},
}


class AsrOutputConfig(PackConfig):
    """Settings of the `asr_output` pack.

    Attributes:
        repetition_n: Length of the word n-grams `repetition_ratio` counts. 3 catches
            loops of short phrases without flagging a word said twice.
    """

    type: Literal["asr_output"] = "asr_output"
    repetition_n: int = Field(default=3, ge=1)


class AsrOutputPack:
    """Computes the `asr_output` features of a record's transcription."""

    def __init__(self, config: AsrOutputConfig) -> None:
        """Keep the config."""
        self.config = config

    @property
    def name(self) -> str:
        """Return the config's label."""
        return self.config.label

    @property
    def specs(self) -> Sequence[FeatureSpec]:
        """Return the features, in the order of a row's values."""
        return SPECS

    def compute(self, context: RecordContext) -> list[FeatureRow]:
        """Return one row per channel, one mixed row, or none without a transcription."""
        transcription = context.transcription()
        if transcription is None:
            return []
        duration = context.levels().duration_s
        speech = [clip_spans(spans, duration) for spans in context.speech()]
        record_id = context.record.id
        if not transcription.per_channel:
            values = self._values(transcription, 0, union(speech), context)
            return [FeatureRow(record_id, None, values)]
        return [
            FeatureRow(record_id, channel, self._values(transcription, channel, spans, context))
            for channel, spans in enumerate(speech)
        ]

    def _values(
        self,
        transcription: Transcription,
        index: int,
        speech: Sequence[Span],
        context: RecordContext,
    ) -> dict[str, FeatureValue]:
        """Return the values of transcript `index`, against the seconds of `speech`.

        A channel past the last transcript was given no text: it is measured as empty.
        """
        if transcription.failed:
            return dict(_FAILED)
        transcripts = transcription.transcripts
        transcript = transcripts[index] if index < len(transcripts) else Transcript(text="")
        language = transcript.language or context.record.language
        return {
            **text_values(transcript.text, language, speech, self.config.repetition_n),
            "text_in_silence_ratio": text_in_silence_ratio(transcript, speech),
        }


def text_values(
    text: str, language: str | None, speech: Sequence[Span], repetition_n: int
) -> dict[str, FeatureValue]:
    """Return the features of one transcript's text, against the seconds of `speech`."""
    words = units(text, language)
    seconds = sum(end - start for start, end in speech)
    return {
        "failed": False,
        "empty": not words,
        "words": len(words),
        "words_per_speech_s": len(words) / seconds if seconds > 0 else None,
        "repetition_ratio": repetition_ratio(words, repetition_n) if words else None,
        "compression_ratio": compression_ratio(text) if words else None,
    }


def text_in_silence_ratio(transcript: Transcript, speech: Sequence[Span]) -> float | None:
    """Return the share of the transcript's timestamped words that sit outside `speech`.

    A word sits in silence when its middle is in no speech span. Words count as the
    model wrote them, one per timestamped word, whatever the language. `speech` must be
    sorted and not overlapping, as `clip_spans` leaves it.

    Returns:
        The share, or None when the transcript has no word timestamps (no segments, or
        segments without words), which is not the same as nothing in silence.
    """
    middles = [
        (word.start + word.end) / 2
        for segment in transcript.segments or []
        for word in segment.words or []
        if word.text.strip()
    ]
    if not middles:
        return None
    starts = [start for start, _ in speech]
    silent = 0
    for middle in middles:
        index = bisect_right(starts, middle) - 1
        if index < 0 or middle >= speech[index][1]:
            silent += 1
    return silent / len(middles)


def repetition_ratio(words: Sequence[str], n: int) -> float:
    """Return the share of the text's word n-grams that repeat an earlier n-gram.

    0 for text without a repeated n-gram, or shorter than `n`; close to 1 for one
    phrase said over and over.
    """
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def compression_ratio(text: str) -> float:
    """Return the text's UTF-8 bytes over its zlib-compressed bytes, as Whisper computes it."""
    data = text.encode("utf-8")
    return len(data) / len(zlib.compress(data))


register_pack("asr_output", AsrOutputConfig, AsrOutputPack)
