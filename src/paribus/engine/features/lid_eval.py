"""Scoring a language-ID model against the language a test set says each clip is in.

The truth is the record's `language`, and for a clip with a phrase of another language
inserted, its `language_spans` (where each language is spoken). A clip is judged from
its window scores, so one model run can be scored many ways: pooled by `mean` or
`log_mean`, over every language the model knows or only the `allowed` ones.

Two questions are asked of every clip:

- **The whole clip**: is the pooled top language the clip's language, and how sure was
  the model (`p_truth`)? Below `threshold` the model is taken to say "I don't know",
  which a pipeline can act on (leave the language to the ASR model) instead of forcing
  a wrong one.
- **Clips with an insert**: did any window that is mostly the inserted language get
  that language (`insert_found`), and how many windows got the language most of their
  speech is in (`window_accuracy`)? This is the code-switch question: a French call
  with one English sentence should be French overall, and the English sentence should
  still be seen somewhere. A window is judged by its top language, without the
  threshold: the question is what the model hears there, not whether to act on it.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from paribus.engine.features.lid import LangScores, pool, restrict

# A stretch of speech and its language, as test sets write it: (start s, end s, code).
type Span = tuple[float, float, str]


@dataclass(frozen=True)
class Scoring:
    """How a clip's answer is judged.

    Attributes:
        threshold: The pooled top probability below which the model is taken to
            abstain ("I don't know") rather than answer.
    """

    threshold: float = 0.5


@dataclass(frozen=True)
class Judging:
    """How a clip's windows are turned into one answer; these settings travel together.

    Attributes:
        pool: `mean` or `log_mean`, as for `lid.pool`.
        allowed: The only languages a caller expects, or None for every language the
            model knows.
        scoring: The abstain threshold.
    """

    pool: str
    allowed: Sequence[str] | None
    scoring: Scoring


@dataclass(frozen=True)
class LidClip:
    """One record's window scores and what is known about it.

    Attributes:
        condition: The test-set condition the record belongs to.
        language: The clip's language: the one most of its speech is in.
        language_spans: Where each language is spoken, for a clip with an insert; None
            for a clip in one language.
        seconds: The clip's duration.
        window_s: The window length the model scored, so window i covers
            [i * window_s, (i + 1) * window_s), the last one cut at `seconds`.
        windows: The model's scores per window, in time order.
    """

    condition: str
    language: str
    language_spans: Sequence[Span] | None
    seconds: float
    window_s: float
    windows: Sequence[LangScores]


@dataclass(frozen=True)
class ClipResult:
    """How the model did on one clip.

    Attributes:
        condition: The clip's condition.
        language: The clip's language.
        top: The pooled answer's most likely language.
        p_truth: The pooled probability of the clip's language.
        correct: `top` is the clip's language (whether or not the model abstained).
        answered: The top probability reached the threshold.
        insert_found: For a clip with an insert, whether a window that is mostly the
            inserted language got that language; None for a clip without one.
        window_hits: For a clip with an insert, windows whose top language is the one
            most of their speech is in; None for a clip without one.
        window_count: For a clip with an insert, windows that hold any speech.
    """

    condition: str
    language: str
    top: str
    p_truth: float
    correct: bool
    answered: bool
    insert_found: bool | None
    window_hits: int | None
    window_count: int | None


@dataclass(frozen=True)
class Summary:
    """Results of a group of clips (one set, condition, model, way of judging, language).

    Attributes:
        clips: Number of clips.
        accuracy: Share of clips whose top language was right.
        mean_p_truth: Mean probability given to the right language.
        top_wrong: The most frequent wrong answer; None if none was wrong.
        top_wrong_rate: Share of all clips that got `top_wrong`.
        abstain_rate: Share of clips where the model did not reach the threshold.
        accuracy_answered: Accuracy over the clips it answered; None if it answered none.
        insert_found_rate: Share of clips with an insert where the insert was found;
            None if no clip had one.
        window_accuracy: Over the speech windows of clips with an insert, the share that
            got the language most of their speech is in; None if no clip had one.
    """

    clips: int
    accuracy: float
    mean_p_truth: float
    top_wrong: str | None
    top_wrong_rate: float | None
    abstain_rate: float
    accuracy_answered: float | None
    insert_found_rate: float | None
    window_accuracy: float | None


def score_clip(clip: LidClip, judging: Judging) -> ClipResult:
    """Judge one clip: its pooled answer, and for an insert, its windows.

    Raises:
        ValueError: If the clip has no windows, or its language is not among the
            allowed ones (it could never be right, which says nothing about the model).
    """
    if judging.allowed is not None and clip.language not in judging.allowed:
        raise ValueError(f"language {clip.language!r} is not among the allowed {judging.allowed}")
    windows = _restricted(clip.windows, judging.allowed)
    answer = pool(windows, judging.pool, window_seconds(clip.seconds, clip.window_s, len(windows)))
    top = max(answer, key=answer.__getitem__)
    hits, count, found = _windows(clip, windows)
    return ClipResult(
        condition=clip.condition,
        language=clip.language,
        top=top,
        p_truth=answer[clip.language],
        correct=top == clip.language,
        answered=answer[top] >= judging.scoring.threshold,
        insert_found=found,
        window_hits=hits,
        window_count=count,
    )


def summarize(results: Sequence[ClipResult]) -> Summary:
    """Pool clip results into rates; the insert figures are None when no clip had one.

    Raises:
        ValueError: If there are no results.
    """
    if not results:
        raise ValueError("nothing to summarize")
    count = len(results)
    wrong = [result.top for result in results if not result.correct]
    top_wrong = max(set(wrong), key=wrong.count) if wrong else None
    answered = [result for result in results if result.answered]
    inserts = [result for result in results if result.insert_found is not None]
    hits = sum(result.window_hits or 0 for result in inserts)
    speech = sum(result.window_count or 0 for result in inserts)
    return Summary(
        clips=count,
        accuracy=sum(result.correct for result in results) / count,
        mean_p_truth=sum(result.p_truth for result in results) / count,
        top_wrong=top_wrong,
        top_wrong_rate=wrong.count(top_wrong) / count if top_wrong else None,
        abstain_rate=1 - len(answered) / count,
        accuracy_answered=(
            sum(result.correct for result in answered) / len(answered) if answered else None
        ),
        insert_found_rate=(
            sum(bool(result.insert_found) for result in inserts) / len(inserts) if inserts else None
        ),
        window_accuracy=hits / speech if speech else None,
    )


def window_seconds(seconds: float, window_s: float, count: int) -> list[float]:
    """How many seconds of audio each of `count` windows holds: `window_s` but the last."""
    return [max(min(window_s, seconds - i * window_s), 1e-6) for i in range(count)]


def _restricted(windows: Sequence[LangScores], allowed: Sequence[str] | None) -> list[LangScores]:
    """Keep only the allowed languages in every window, or all of them if None."""
    if not windows:
        raise ValueError("a clip needs at least one window to be judged")
    if allowed is None:
        return list(windows)
    return [restrict(window, allowed) for window in windows]


def _windows(
    clip: LidClip, windows: Sequence[LangScores]
) -> tuple[int | None, int | None, bool | None]:
    """For a clip with an insert: (windows right, windows with speech, insert found)."""
    if clip.language_spans is None:
        return None, None, None
    hits = count = 0
    found = False
    for index, scores in enumerate(windows):
        start = index * clip.window_s
        heard = _speech_by_language(clip.language_spans, start, start + clip.window_s)
        if not heard:
            continue
        majority = max(heard, key=heard.__getitem__)
        top = max(scores, key=scores.__getitem__)
        count += 1
        hits += top == majority
        mostly_insert = majority != clip.language and heard[majority] > sum(heard.values()) / 2
        found = found or (mostly_insert and top == majority)
    return hits, count, found


def _speech_by_language(spans: Sequence[Span], start: float, end: float) -> dict[str, float]:
    """Seconds of each language's speech between `start` and `end`; languages with none left out."""
    heard: dict[str, float] = {}
    for span_start, span_end, language in spans:
        overlap = min(end, span_end) - max(start, span_start)
        if overlap > 0:
            heard[language] = heard.get(language, 0.0) + overlap
    return heard
