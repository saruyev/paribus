"""Feature cache: a component's answer for one audio file, kept so a re-run does not recompute it.

A cached value is exactly what a component (VAD, tagger, language ID, ...) returned for
one record's audio: a list with one entry per channel. It is found again by a key of
three parts:

- the audio: `audio_hash`, the sha256 of the file's bytes, so a renamed or copied file
  still hits and an edited one misses;
- the channel selection: the record's `channel`, or `ALL_CHANNELS` for the whole file;
- the component's `Fingerprint`: its kind, every setting that can change its answer and
  the versions of the code that computes it. A changed threshold, model revision or
  library upgrade is a different fingerprint, so it misses instead of returning a stale
  answer.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from importlib.metadata import version
from typing import Any, Self

from pydantic import BaseModel

from paribus.engine.audio import audio_hash
from paribus.engine.types import SampleRecord

# The channel selection of a record that covers every channel of its file.
ALL_CHANNELS = -1

# Config fields that only label a component in reports and never change its answer.
_LABEL_FIELDS = frozenset({"name"})


@dataclass(frozen=True)
class Fingerprint:
    """Everything about a component that decides its answer for a given audio.

    Attributes:
        kind: What the component is: `vad`, `tagger`, `lid`, `asr`. Two kinds with
            identical settings must not share entries.
        settings: The component's config as JSON-ready values, without label fields.
        versions: Versions of the code behind the answer: installed packages (see
            `package_versions`) and a `feature` version the component bumps by hand
            when its own code starts answering differently.
    """

    kind: str
    settings: Mapping[str, Any]
    versions: Mapping[str, str]

    @classmethod
    def of(cls, kind: str, config: BaseModel, versions: Mapping[str, str]) -> Self:
        """Build the fingerprint of a component from its pydantic config.

        `name` is left out: `silero` and `silero-t0.5` with the same settings give the
        same answer, so they share entries. Everything else is kept, including fields
        left at their defaults: a default that changes between releases is a change.
        """
        settings = config.model_dump(mode="json", exclude=set(_LABEL_FIELDS))
        return cls(kind=kind, settings=settings, versions=dict(versions))

    @cached_property
    def digest(self) -> str:
        """Return the sha256 of the canonical JSON of all three fields, as hex.

        Keys are sorted and whitespace is fixed, so the same fingerprint gives the same
        digest in every process and on every machine.
        """
        payload = {"kind": self.kind, "settings": self.settings, "versions": self.versions}
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(text.encode()).hexdigest()


def package_versions(*names: str) -> dict[str, str]:
    """Return the installed version of each distribution, by name.

    For `Fingerprint.versions`: `package_versions("silero-vad", "onnxruntime")`. An
    upgrade of any of them then misses the cache.

    Raises:
        PackageNotFoundError: If a distribution is not installed; a component that
            depends on it could not run either.
    """
    return {name: version(name) for name in names}


@dataclass(frozen=True)
class CacheKey:
    """Where one component's answer for one record's audio is kept.

    Attributes:
        audio: sha256 of the audio file's bytes.
        channel: The record's channel, or `ALL_CHANNELS`.
        fingerprint: The component that answered.
    """

    audio: str
    channel: int
    fingerprint: Fingerprint

    @classmethod
    def for_record(cls, record: SampleRecord, fingerprint: Fingerprint) -> Self:
        """Build the key for `record` without decoding its audio.

        Only the file's bytes are hashed, so a hit costs one read of the file and no
        decoding. A record on one channel and a record on the whole file do not share
        entries: telling them apart would need the channel count, which needs decoding.
        """
        channel = ALL_CHANNELS if record.channel is None else record.channel
        return cls(audio=audio_hash(record.audio), channel=channel, fingerprint=fingerprint)
