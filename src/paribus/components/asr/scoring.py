"""Scoring transcripts against a test set's references, the way the ASR bench reads them.

Text is compared after `normalize`: NFKC, case folded, punctuation removed, so a model
is not charged for writing "Thank you." where the reference says "thank you". Chinese
and Japanese are written without spaces, so they are compared by character (CER);
every other language by word (WER).

Errors are kept apart rather than as one rate, because they mean different failures:

- **deletions**: speech the model dropped (a skipped stretch, a word lost at a seam);
- **insertions**: text the model made up (a hallucination over music or silence);
- **substitutions**: words heard wrong.

A clip with no speech has no reference to count against, so it is scored by whether the
model wrote anything at all. Every clip also says whether the model ended up in a
language the clip is spoken in (`wrong_language`), which is how a clip translated whole
shows itself. A code-switched clip is spoken in its inserts' languages too, so a model
that names the language it opens in is not wrong; a translated insert shows in the
errors instead.
"""

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from paribus.engine.types import Transcript

# Languages written without spaces between words: scored by character.
CHARACTER_LANGUAGES = frozenset({"zh", "ja"})


def normalize(text: str) -> str:
    """NFKC, case folded, punctuation turned into spaces, spaces collapsed."""
    folded = unicodedata.normalize("NFKC", text).casefold()
    kept = "".join(" " if unicodedata.category(char).startswith("P") else char for char in folded)
    return " ".join(kept.split())


def units(text: str, language: str | None) -> list[str]:
    """The units errors are counted in: characters for zh/ja, words otherwise."""
    normalized = normalize(text)
    if language in CHARACTER_LANGUAGES:
        return [char for char in normalized if not char.isspace()]
    return normalized.split()


@dataclass(frozen=True)
class Errors:
    """Edit operations from a reference to a hypothesis, and the reference length.

    Attributes:
        substitutions: Units heard wrong.
        deletions: Reference units missing from the hypothesis.
        insertions: Hypothesis units that are not in the reference.
        reference: Units in the reference.
    """

    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    reference: int = 0

    def __add__(self, other: "Errors") -> "Errors":
        """Errors of two clips together, for corpus-level rates."""
        return Errors(
            self.substitutions + other.substitutions,
            self.deletions + other.deletions,
            self.insertions + other.insertions,
            self.reference + other.reference,
        )

    @property
    def total(self) -> int:
        """All edits."""
        return self.substitutions + self.deletions + self.insertions

    def rate(self, count: int) -> float | None:
        """`count` per reference unit; None with an empty reference."""
        return count / self.reference if self.reference else None


def align(reference: Sequence[str], hypothesis: Sequence[str]) -> Errors:
    """The fewest edits turning `reference` into `hypothesis` (Levenshtein), by kind.

    One row of the table is kept at a time; each cell holds (edits, S, D, I) and the
    smallest edit count wins, so the kinds add up to the same total as plain edit distance.
    """
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]  # all insertions
    for i, ref in enumerate(reference, start=1):
        current = [(i, 0, i, 0)]  # all deletions
        for j, hyp in enumerate(hypothesis, start=1):
            cost, s, d, n = previous[j - 1]
            diagonal = (cost, s, d, n) if ref == hyp else (cost + 1, s + 1, d, n)
            cost, s, d, n = previous[j]
            deletion = (cost + 1, s, d + 1, n)
            cost, s, d, n = current[j - 1]
            insertion = (cost + 1, s, d, n + 1)
            current.append(min(diagonal, deletion, insertion))
        previous = current
    _, s, d, n = previous[-1]
    return Errors(substitutions=s, deletions=d, insertions=n, reference=len(reference))


@dataclass(frozen=True)
class AsrClip:
    """One clip as the bench has it after the model ran.

    Attributes:
        language: The clip's language, None when the set does not say (music, silence).
        reference: Its reference transcript; None or empty when there is no speech.
        has_speech: Whether the clip holds speech at all.
        transcript: What the model wrote.
        duration_s: The clip's length.
        wall_ms: The bench's own time around `transcribe`.
        also_spoken: Other languages spoken in the clip, its inserts' (`language_spans`).
    """

    language: str | None
    reference: str | None
    has_speech: bool
    transcript: Transcript
    duration_s: float
    wall_ms: float
    also_spoken: frozenset[str] = frozenset()


@dataclass(frozen=True)
class ClipScore:
    """How the model did on one clip.

    Attributes:
        errors: Edits against the reference; None for a clip without speech.
        hallucinated: For a clip without speech, whether the model wrote anything; None
            for a clip with speech.
        made_up: For a clip without speech, how many units the model wrote.
        wrong_language: The model's language is none spoken in the clip; None if the
            clip's or the model's is unknown.
        engine_ms: The engine's own time, when it reports one.
        wall_ms: The bench's time around the call.
        duration_s: The clip's length.
    """

    errors: Errors | None
    hallucinated: bool | None
    made_up: int
    wrong_language: bool | None
    engine_ms: float | None
    wall_ms: float
    duration_s: float


def score_clip(clip: AsrClip) -> ClipScore:
    """Score one clip: errors against its reference, or made-up text over no speech."""
    transcript = clip.transcript
    language = clip.language or transcript.language
    written = units(transcript.text, language)
    if clip.has_speech:
        errors: Errors | None = align(units(clip.reference or "", language), written)
        hallucinated, made_up = None, 0
    else:
        errors, hallucinated, made_up = None, bool(written), len(written)
    wrong = (
        None
        if clip.language is None or transcript.language is None
        else transcript.language not in clip.also_spoken | {clip.language}
    )
    return ClipScore(
        errors=errors,
        hallucinated=hallucinated,
        made_up=made_up,
        wrong_language=wrong,
        engine_ms=transcript.signals.get("engine_ms"),
        wall_ms=clip.wall_ms,
        duration_s=clip.duration_s,
    )


@dataclass(frozen=True)
class Summary:
    """Results of a group of clips (one set, model, mode, condition, language).

    Rates over speech are corpus-level: all edits over all reference units, so a long
    clip weighs as much as its words. A group that mixes zh/ja with other languages
    mixes characters and words; read such a group per language.

    Attributes:
        clips: Number of clips.
        error_rate: All edits per reference unit (WER, or CER for zh/ja); None if no
            clip had speech.
        deletion_rate: Dropped units per reference unit.
        insertion_rate: Made-up units per reference unit.
        substitution_rate: Wrong units per reference unit.
        hallucination_rate: Share of clips without speech where the model wrote
            anything; None if every clip had speech.
        made_up_per_clip: Mean units written over clips without speech.
        wrong_language_rate: Share of clips, of those where both languages are known,
            where the model's language was not the clip's.
        rtf: Engine time over audio time, from `engine_ms` where every clip has it,
            else from the bench's own time.
        wall_rtf: The bench's own time over audio time: the round trip.
    """

    clips: int
    error_rate: float | None
    deletion_rate: float | None
    insertion_rate: float | None
    substitution_rate: float | None
    hallucination_rate: float | None
    made_up_per_clip: float | None
    wrong_language_rate: float | None
    rtf: float
    wall_rtf: float


def summarize(scores: Sequence[ClipScore]) -> Summary:
    """Pool clip scores into one row.

    Raises:
        ValueError: If `scores` is empty.
    """
    if not scores:
        raise ValueError("nothing to summarize")
    errors = sum((s.errors for s in scores if s.errors is not None), Errors())
    silent = [s for s in scores if s.hallucinated is not None]
    judged = [s.wrong_language for s in scores if s.wrong_language is not None]
    audio_s = sum(s.duration_s for s in scores)
    engine = [s.engine_ms for s in scores]
    engine_ms = (
        sum(e for e in engine if e is not None)
        if all(e is not None for e in engine)
        else sum(s.wall_ms for s in scores)
    )
    return Summary(
        clips=len(scores),
        error_rate=errors.rate(errors.total),
        deletion_rate=errors.rate(errors.deletions),
        insertion_rate=errors.rate(errors.insertions),
        substitution_rate=errors.rate(errors.substitutions),
        hallucination_rate=sum(bool(s.hallucinated) for s in silent) / len(silent)
        if silent
        else None,
        made_up_per_clip=sum(s.made_up for s in silent) / len(silent) if silent else None,
        wrong_language_rate=sum(judged) / len(judged) if judged else None,
        rtf=engine_ms / 1000 / audio_s if audio_s else 0.0,
        wall_rtf=sum(s.wall_ms for s in scores) / 1000 / audio_s if audio_s else 0.0,
    )
