"""Scoring a tagger by whether it notices the background a test set added on purpose.

Only known corruption is evidence. A test set says what it mixed in (`background_id` in
a record's meta names the background's source), and the grid maps those sources to the
tagger's groups (`musan_music` -> `music`). Nothing is concluded from clips nobody
corrupted: a "noise" score on an untouched recording may be real noise in the source,
which on real data is exactly what one wants to find, so it is never counted as an
error.

A background mixed under speech is judged against the same phrase without it (the
`baseline` condition, same `source_id` and channel): did the added group's score rise,
and by how much? Whatever the source already had is in both versions, so it cancels.
A clip that is only background (no speech, nothing to pair with) is judged against a
plain threshold, which is fair there because the clip holds nothing else.

Confusion is the other way to be wrong: noise was added and the music score rose.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from paribus.engine.features.tagger import Tags


@dataclass(frozen=True)
class Scoring:
    """How tagged clips are judged; the settings travel together, so they are one object.

    Attributes:
        baseline: Condition holding each phrase without corruption, to pair with.
        margin: A score must rise by more than this over its baseline to count as found
            (or, for another group, as confused).
        threshold: For background-only clips, the score that counts as found.
    """

    baseline: str = "clean"
    margin: float = 0.1
    threshold: float = 0.5


@dataclass(frozen=True)
class TaggedClip:
    """One record's tags and what is known about it.

    Attributes:
        condition: The test-set condition the record belongs to.
        source_id: The phrase it was made from, shared across conditions; None for a
            clip generated without speech.
        channel: The record's channel, for per-channel records; None otherwise.
        added: The group the corruption added, or None if no known background was.
        tags: The tagger's score per group.
    """

    condition: str
    source_id: str | None
    channel: int | None
    added: str | None
    tags: Tags


@dataclass(frozen=True)
class ClipResult:
    """How the tagger did on one corrupted clip.

    Attributes:
        condition: The clip's condition.
        target: The group that was added.
        paired: True if judged against its baseline, False if against the threshold.
        rise: Score of `target` minus its baseline's; None when not paired.
        found: The target rose by more than the margin (paired) or reached the
            threshold (not paired).
        confused: Another truth group did the same, so the background was taken for it.
    """

    condition: str
    target: str
    paired: bool
    rise: float | None
    found: bool
    confused: bool


@dataclass(frozen=True)
class Summary:
    """Results of a group of corrupted clips (one set, condition, tagger and target).

    Attributes:
        clips: Number of clips.
        paired: How many were judged against a baseline.
        win_rate: Share of paired clips whose target score rose at all; None if none
            were paired. Needs no margin or threshold.
        mean_rise: Mean rise of the target score over the paired clips.
        found_rate: Share of all clips where the background was found.
        confused_rate: Share of all clips where it was taken for another group.
    """

    clips: int
    paired: int
    win_rate: float | None
    mean_rise: float | None
    found_rate: float
    confused_rate: float


def added_tag(background_id: str | None, truth: Mapping[str, Sequence[str]]) -> str | None:
    """Return the group a record's background belongs to, from its source's name.

    `background_id` is `<source>/<record>` as test sets write it; the source is looked
    up in `truth` (group -> background sources).

    Raises:
        ValueError: If the source is in no group, so an unmapped background cannot be
            silently scored as "nothing added".
    """
    if background_id is None:
        return None
    source = background_id.split("/", 1)[0]
    for group, sources in truth.items():
        if source in sources:
            return group
    raise ValueError(f"background source {source!r} is in no truth group; add it to `truth`")


def score_clips(
    clips: Sequence[TaggedClip], groups: Sequence[str], scoring: Scoring
) -> tuple[list[ClipResult], int]:
    """Judge every corrupted clip; return the results and how many had no baseline.

    `groups` are the truth groups confusion is checked among (music and noise, not
    speech, which corruption never adds). A corrupted clip of a phrase whose baseline
    is missing is not guessed at: it is counted and left out.

    Raises:
        ValueError: If no clip has a known added background, since then nothing can be
            measured.
    """
    corrupted = [clip for clip in clips if clip.added is not None]
    if not corrupted:
        raise ValueError(
            "no clip has a known added background: without known corruption the "
            "tagger's accuracy cannot be measured"
        )
    baselines = {
        (clip.source_id, clip.channel): clip
        for clip in clips
        if clip.condition == scoring.baseline and clip.added is None and clip.source_id
    }
    results, unpaired = [], 0
    for clip in corrupted:
        target = clip.added
        if target is None:  # never: `corrupted` holds clips with a background only
            continue
        if clip.source_id is None:
            results.append(_absolute(clip, target, groups, scoring))
        elif (base := baselines.get((clip.source_id, clip.channel))) is not None:
            results.append(_paired(clip, base, target, groups, scoring))
        else:
            unpaired += 1
    return results, unpaired


def summarize(results: Sequence[ClipResult]) -> Summary:
    """Pool clip results into rates; paired-only figures are None when none were paired."""
    rises = [result.rise for result in results if result.rise is not None]
    count = len(results)
    return Summary(
        clips=count,
        paired=len(rises),
        win_rate=sum(rise > 0 for rise in rises) / len(rises) if rises else None,
        mean_rise=sum(rises) / len(rises) if rises else None,
        found_rate=sum(result.found for result in results) / count if count else 0.0,
        confused_rate=sum(result.confused for result in results) / count if count else 0.0,
    )


def _paired(
    clip: TaggedClip, base: TaggedClip, target: str, groups: Sequence[str], scoring: Scoring
) -> ClipResult:
    """Judge a background under speech by how far each score rose over its baseline."""
    rise = clip.tags[target] - base.tags[target]
    others = [g for g in groups if g != target]
    return ClipResult(
        condition=clip.condition,
        target=target,
        paired=True,
        rise=rise,
        found=rise > scoring.margin,
        confused=any(clip.tags[g] - base.tags[g] > scoring.margin for g in others),
    )


def _absolute(clip: TaggedClip, target: str, groups: Sequence[str], scoring: Scoring) -> ClipResult:
    """Judge a background-only clip by its scores alone."""
    others = [g for g in groups if g != target]
    return ClipResult(
        condition=clip.condition,
        target=target,
        paired=False,
        rise=None,
        found=clip.tags[target] >= scoring.threshold,
        confused=any(clip.tags[g] >= scoring.threshold for g in others),
    )
