"""Feature cache: a component's answer for one audio file, kept so a re-run does not recompute it.

A cached value is exactly what a component (VAD, tagger, language ID, ...) returned for
one record's audio: a list with one entry per channel. It is found again by a key of
four parts:

- the audio: `audio_hash`, the sha256 of the file's bytes, so a renamed or copied file
  still hits and an edited one misses;
- the track: the record's `track`, 0 for a file's only track;
- the channel selection: the record's `channel`, or `ALL_CHANNELS` for the whole track;
- the component's `Fingerprint`: its kind, every setting that can change its answer and
  the versions of the code that computes it. A changed threshold, model revision or
  library upgrade is a different fingerprint, so it misses instead of returning a stale
  answer.

Entries live in one SQLite file, `<cache_dir>/features.sqlite`. It is a cache, not data:
deleting it only costs recomputation. A file of the previous schema version is migrated,
because some answers (a transcription on a GPU) are expensive to recompute; a file of
any other version is emptied.
"""

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import cached_property
from importlib.metadata import version
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from pydantic import BaseModel, TypeAdapter

from paribus.engine.audio import audio_hash
from paribus.engine.types import SampleRecord
from paribus.settings.app import AppSettings

# The channel selection of a record that covers every channel of its file.
ALL_CHANNELS = -1

# Config fields that only label a component in reports and never change its answer.
_LABEL_FIELDS = frozenset({"name"})

# The cache file's name under `AppSettings.cache_dir`.
CACHE_FILE = "features.sqlite"

# The track of a record that names none: the file's only audio track. Version 1 always
# decoded the first audio stream, so its entries are track 0 too.
ONLY_TRACK = 0

# Bumped when the tables below change. A file of version 1 is migrated on open
# (`_migrate_from_1`); a file of any other version is emptied.
_SCHEMA_VERSION = 2

# `fingerprints` says what each digest stands for, so a human can read the cache.
# `features` holds the answers as JSON, one row per key.
_SCHEMA = (
    """
CREATE TABLE fingerprints (
    digest   TEXT PRIMARY KEY,
    kind     TEXT NOT NULL,
    settings TEXT NOT NULL,
    versions TEXT NOT NULL
)
""",
    """
CREATE TABLE features (
    audio       TEXT    NOT NULL,
    track       INTEGER NOT NULL,
    channel     INTEGER NOT NULL,
    fingerprint TEXT    NOT NULL REFERENCES fingerprints (digest),
    value       TEXT    NOT NULL,
    created     TEXT    NOT NULL,
    PRIMARY KEY (audio, track, channel, fingerprint)
) WITHOUT ROWID
""",
)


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

    def to_json(self) -> tuple[str, str]:
        """Return `settings` and `versions` as canonical JSON, the way `digest` sees them."""
        return _canonical(self.settings), _canonical(self.versions)

    @cached_property
    def digest(self) -> str:
        """Return the sha256 of the canonical JSON of all three fields, as hex.

        Keys are sorted and whitespace is fixed, so the same fingerprint gives the same
        digest in every process and on every machine.
        """
        payload = {"kind": self.kind, "settings": self.settings, "versions": self.versions}
        return hashlib.sha256(_canonical(payload).encode()).hexdigest()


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
        track: The record's track, or `ONLY_TRACK`.
        channel: The record's channel, or `ALL_CHANNELS`.
        fingerprint: The component that answered.
    """

    audio: str
    track: int
    channel: int
    fingerprint: Fingerprint

    @classmethod
    def for_record(cls, record: SampleRecord, fingerprint: Fingerprint) -> Self:
        """Build the key for `record` without decoding its audio.

        Only the file's bytes are hashed, so a hit costs one read of the file and no
        decoding. A record on one channel and a record on the whole file do not share
        entries: telling them apart would need the channel count, which needs decoding.
        A record without a track is on the file's only track, so it shares entries with
        a record on track 0 of the same file.
        """
        track = ONLY_TRACK if record.track is None else record.track
        channel = ALL_CHANNELS if record.channel is None else record.channel
        return cls(
            audio=audio_hash(record.audio), track=track, channel=channel, fingerprint=fingerprint
        )


class FeatureCache:
    """Component answers in one SQLite file, by `CacheKey`.

    Use it as a context manager so the file is closed. One instance is for one thread;
    several processes may share the file (it runs in WAL mode, so readers do not block
    the writer).
    """

    def __init__(self, path: Path) -> None:
        """Open the cache at `path`, creating it and its folder when missing.

        A file of the previous schema version is migrated; one left by any other
        version is emptied: entries are only a cache.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, autocommit=True)
        self._db.execute("PRAGMA journal_mode = WAL")
        _ensure_schema(self._db)

    @classmethod
    def open(cls, settings: AppSettings) -> Self:
        """Open the cache in `settings.cache_dir`."""
        return cls(settings.cache_dir / CACHE_FILE)

    def get[T](self, key: CacheKey, adapter: TypeAdapter[T]) -> T | None:
        """Return the answer stored under `key`, or None on a miss.

        Raises:
            ValidationError: If the stored JSON no longer fits `adapter`'s type: the
                component changed its output without bumping its `feature` version.
        """
        row = self._db.execute(
            "SELECT value FROM features"
            " WHERE audio = ? AND track = ? AND channel = ? AND fingerprint = ?",
            (key.audio, key.track, key.channel, key.fingerprint.digest),
        ).fetchone()
        return None if row is None else adapter.validate_json(row[0])

    def put[T](self, key: CacheKey, value: T, adapter: TypeAdapter[T]) -> None:
        """Store `value` under `key`, replacing an older answer for the same key."""
        settings, versions = key.fingerprint.to_json()
        created = datetime.now(UTC).isoformat()
        with _transaction(self._db):
            self._db.execute(
                "INSERT OR IGNORE INTO fingerprints VALUES (?, ?, ?, ?)",
                (key.fingerprint.digest, key.fingerprint.kind, settings, versions),
            )
            self._db.execute(
                "INSERT OR REPLACE INTO features VALUES (?, ?, ?, ?, ?, ?)",
                (
                    key.audio,
                    key.track,
                    key.channel,
                    key.fingerprint.digest,
                    adapter.dump_json(value).decode(),
                    created,
                ),
            )

    def close(self) -> None:
        """Close the file; the cache cannot be used afterwards."""
        self._db.close()

    def __enter__(self) -> Self:
        """Return self, so `with FeatureCache(path) as cache:` closes it at the end."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the file."""
        self.close()


def _canonical(value: Any) -> str:
    """Return `value` as JSON with sorted keys and fixed separators."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@contextmanager
def _transaction(db: sqlite3.Connection, mode: str = "DEFERRED") -> Iterator[None]:
    """Run the block in one transaction: commit at the end, roll back on an error.

    The connection is in autocommit mode (WAL can only be switched on outside a
    transaction), where `with db:` does nothing, so BEGIN and COMMIT are explicit.
    `IMMEDIATE` takes the write lock at once, for a read-then-write block.
    """
    db.execute(f"BEGIN {mode}")
    try:
        yield
    except BaseException:
        db.execute("ROLLBACK")
        raise
    db.execute("COMMIT")


def _ensure_schema(db: sqlite3.Connection) -> None:
    """Bring the file to the current schema: create, migrate from version 1, or recreate.

    The version is read again under the write lock: two processes opening a new file
    at once must not both create the tables, or one drop what the other just wrote.
    """
    if _schema_version(db) == _SCHEMA_VERSION:
        return
    with _transaction(db, "IMMEDIATE"):
        current = _schema_version(db)
        if current == _SCHEMA_VERSION:
            return
        if current == 1:
            _migrate_from_1(db)
        else:
            _recreate(db)
        db.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")


def _recreate(db: sqlite3.Connection) -> None:
    """Drop whatever tables the file has and create the current ones, empty."""
    db.execute("DROP TABLE IF EXISTS features")
    db.execute("DROP TABLE IF EXISTS fingerprints")
    for statement in _SCHEMA:
        db.execute(statement)


def _migrate_from_1(db: sqlite3.Connection) -> None:
    """Add the track to every entry of a version 1 file, keeping the entries.

    Version 1 decoded only the first audio stream of a file, so each of its entries is
    an answer for track 0. SQLite cannot change a primary key in place, so the table is
    copied into the new layout. `fingerprints` did not change and stays as it is.
    """
    db.execute("ALTER TABLE features RENAME TO features_v1")
    db.execute(_SCHEMA[1])
    db.execute(
        "INSERT INTO features (audio, track, channel, fingerprint, value, created)"
        f" SELECT audio, {ONLY_TRACK}, channel, fingerprint, value, created FROM features_v1"
    )
    db.execute("DROP TABLE features_v1")


def _schema_version(db: sqlite3.Connection) -> int:
    """Return the file's schema version; 0 for a new file."""
    (current,) = db.execute("PRAGMA user_version").fetchone()
    return int(current)


def cached[T](
    cache: FeatureCache, key: CacheKey, adapter: TypeAdapter[T], compute: Callable[[], T]
) -> T:
    """Return the answer under `key`, computing and storing it on a miss.

    `compute` runs only on a miss, so the audio is decoded and the model runs only then.
    An exception from `compute` is not stored: a crash or an out-of-memory error must
    not stick to the audio for good, and the next run tries again.

    Example:
        >>> fingerprint = Fingerprint.of("vad", config, {"feature": "1"})
        >>> key = CacheKey.for_record(record, fingerprint)
        >>> spans = cached(cache, key, SPANS, lambda: vad.speech(load_audio(record)))
    """
    hit = cache.get(key, adapter)
    if hit is not None:
        return hit
    value = compute()
    cache.put(key, value, adapter)
    return value
