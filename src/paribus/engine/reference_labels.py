"""Gold transcripts added to a source later, from a separate labels file.

Real data arrives without gold: the records carry what the user's pipeline wrote
(`output`) and nothing else. People then transcribe some of them, a batch at a time. The
labels go in a JSONL file kept apart from the data, one line per labelled record:

    {"id": "call-1", "reference": "hello world"}
    {"id": "call-7", "reference_segments": [{"start": 0.0, "end": 2.1, "text": "thanks"}]}

A source with `labels: <file>` in its config gets them merged into its records as they are
read, so the data is never rebuilt or copied when a new batch is labelled: append lines,
or point `labels` at a newer file. A record with no line has no gold, which is not an
error: the set is partly labelled. The file holds gold only, so a line can set nothing
else, and a pipeline output is never taken for it.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

from paribus.engine.data import (
    MAX_ISSUES,
    Source,
    SourceError,
    SourceIssue,
    _describe,
    _parse_jsonl_line,
    _read_jsonl_lines,
)
from paribus.engine.types import SampleRecord, TextSegment


class Label(BaseModel):
    """One line of a labels file: the gold transcript of one record.

    Attributes:
        id: The record's id, as the source gives it (after the source split a multi-track
            file, `<id>#t<k>`).
        reference: The gold text; filled from `reference_segments` when only they are given.
        reference_segments: The gold transcript with times in seconds and, for several
            channels, the channel of each segment.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    reference: str | None = None
    reference_segments: list[TextSegment] | None = None

    @model_validator(mode="after")
    def _says_something(self) -> Self:
        """A line that carries no gold is a mistake, not a label."""
        if self.reference is None and self.reference_segments is None:
            raise ValueError("a label needs reference or reference_segments")
        return self


class LabeledSource:
    """A source whose records get the gold of a labels file merged in as they are read."""

    def __init__(self, source: Source, labels: Path) -> None:
        """Wrap `source`; the file is read when `records()` is called."""
        self.source = source
        self.labels = labels
        self.name = source.name
        self.license = source.license

    def records(self) -> Iterator[SampleRecord]:
        """Yield the wrapped source's records, with the gold of those that have a label.

        The labels and the records are checked together before anything is yielded.

        Raises:
            SourceError: If a line is invalid, an id repeats, a label names no record, or a
                record already has a different reference.
        """
        labels, issues = _read_labels(self.labels)
        records, merge_issues = _merge(list(self.source.records()), labels, self.labels)
        issues.extend(merge_issues)
        if issues:
            raise SourceError(self.name, issues[:MAX_ISSUES], len(issues) > MAX_ISSUES)
        yield from records


def _read_labels(path: Path) -> tuple[dict[str, Label], list[SourceIssue]]:
    """Read and check every line of a labels file, collecting problems."""
    labels: dict[str, Label] = {}
    issues: list[SourceIssue] = []
    for number, text in _read_jsonl_lines(path):
        where = f"{path}:{number}"
        try:
            label = Label.model_validate(_parse_jsonl_line(text))
        except (ValidationError, ValueError) as error:
            issues.append(SourceIssue(where, _describe(error)))
            continue
        if label.id in labels:
            issues.append(SourceIssue(where, f"id {label.id!r} is labelled twice"))
            continue
        labels[label.id] = label
    return labels, issues


def _merge(
    records: list[SampleRecord], labels: dict[str, Label], path: Path
) -> tuple[list[SampleRecord], list[SourceIssue]]:
    """Put each label's gold on its record; report labels for records that do not exist."""
    merged: list[SampleRecord] = []
    issues: list[SourceIssue] = []
    known = {record.id for record in records}
    for id_ in sorted(labels.keys() - known):
        issues.append(SourceIssue(str(path), f"label for unknown record {id_!r}"))
    for record in records:
        label = labels.get(record.id)
        if label is None:
            merged.append(record)
            continue
        try:
            merged.append(_labelled(record, label))
        except (ValidationError, ValueError) as error:
            issues.append(SourceIssue(f"{path}: {record.id}", _describe(error)))
    return merged, issues


def _labelled(record: SampleRecord, label: Label) -> SampleRecord:
    """Return the record with the label's gold; refuse to change a gold it already has."""
    if record.reference is not None:
        raise ValueError("the record already has a reference; it is not overwritten")
    gold = label.model_dump(exclude={"id"}, exclude_none=True)
    return SampleRecord.model_validate({**record.model_dump(), **gold})
