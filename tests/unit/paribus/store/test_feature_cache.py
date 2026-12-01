"""Tests for paribus.store.feature_cache: when an answer is reused, and how it is stored."""

import sqlite3
from contextlib import closing
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest
from pydantic import BaseModel, TypeAdapter

from paribus.engine.types import SampleRecord
from paribus.settings.app import AppSettings
from paribus.store.feature_cache import (
    ALL_CHANNELS,
    CACHE_FILE,
    ONLY_TRACK,
    CacheKey,
    FeatureCache,
    Fingerprint,
    package_versions,
)


class _Config(BaseModel):
    """A stand-in component config with a label and one real setting."""

    type: str = "fake"
    name: str | None = None
    threshold: float = 0.5


def _fingerprint(config: _Config, feature: str = "1") -> Fingerprint:
    """Fingerprint a VAD-like component with a fixed feature version."""
    return Fingerprint.of("vad", config, {"feature": feature})


def test_name_does_not_change_the_digest() -> None:
    """Two configs that differ only in their report label share entries."""
    assert _fingerprint(_Config()).digest == _fingerprint(_Config(name="silero-t0.5")).digest


def test_a_changed_setting_changes_the_digest() -> None:
    """Another threshold is another answer."""
    assert _fingerprint(_Config()).digest != _fingerprint(_Config(threshold=0.7)).digest


def test_a_changed_version_changes_the_digest() -> None:
    """A bumped feature version or package upgrade misses the cache."""
    assert _fingerprint(_Config()).digest != _fingerprint(_Config(), feature="2").digest


def test_kind_is_part_of_the_digest() -> None:
    """Two kinds with identical settings do not share entries."""
    config = _Config()
    assert Fingerprint.of("vad", config, {}).digest != Fingerprint.of("lid", config, {}).digest


def test_digest_ignores_key_order() -> None:
    """The digest is of canonical JSON, so mapping order does not matter."""
    first = Fingerprint("vad", {"a": 1, "b": 2}, {"x": "1", "y": "2"})
    second = Fingerprint("vad", {"b": 2, "a": 1}, {"y": "2", "x": "1"})

    assert first.digest == second.digest


def test_package_versions_reads_installed_versions() -> None:
    """Versions come from the installed distributions."""
    assert package_versions("pydantic") == {"pydantic": version("pydantic")}


def test_package_versions_fails_on_a_missing_package() -> None:
    """A missing distribution is an error, not an empty version."""
    with pytest.raises(PackageNotFoundError):
        package_versions("no-such-distribution-paribus")


def test_key_hashes_the_file_bytes(tmp_path: Path) -> None:
    """Copies of one file share a key; another content does not."""
    original, copy, other = tmp_path / "a.wav", tmp_path / "b.wav", tmp_path / "c.wav"
    original.write_bytes(b"same bytes")
    copy.write_bytes(b"same bytes")
    other.write_bytes(b"other bytes")
    fingerprint = _fingerprint(_Config())

    def key(path: Path) -> CacheKey:
        """Key the file at `path` as a whole-file record."""
        return CacheKey.for_record(SampleRecord(id=path.stem, audio=path), fingerprint)

    assert key(original).audio == key(copy).audio
    assert key(original).audio != key(other).audio


def test_key_keeps_the_channel_selection(tmp_path: Path) -> None:
    """A whole-file record and a one-channel record have different keys."""
    path = tmp_path / "call.wav"
    path.write_bytes(b"stereo")
    fingerprint = _fingerprint(_Config())

    whole = CacheKey.for_record(SampleRecord(id="call", audio=path), fingerprint)
    left = CacheKey.for_record(SampleRecord(id="call-0", audio=path, channel=0), fingerprint)

    assert (whole.channel, left.channel) == (ALL_CHANNELS, 0)


def test_key_keeps_the_track(tmp_path: Path) -> None:
    """Two tracks of one file have different keys; no track is the file's only one."""
    path = tmp_path / "meeting.mkv"
    path.write_bytes(b"two tracks")
    fingerprint = _fingerprint(_Config())

    only = CacheKey.for_record(SampleRecord(id="m", audio=path), fingerprint)
    second = CacheKey.for_record(SampleRecord(id="m#t1", audio=path, track=1), fingerprint)

    assert (only.track, second.track) == (ONLY_TRACK, 1)


_SPANS = TypeAdapter(list[list[tuple[float, float]]])


def _key(
    fingerprint: Fingerprint, audio: str = "a" * 64, track: int = 0, channel: int = 0
) -> CacheKey:
    """A key on a made-up audio hash; the cache never reads the audio itself."""
    return CacheKey(audio=audio, track=track, channel=channel, fingerprint=fingerprint)


def test_get_misses_on_an_empty_cache(tmp_path: Path) -> None:
    """Nothing stored, nothing found; the file and its folder are created."""
    with FeatureCache(tmp_path / "nested" / "features.sqlite") as cache:
        assert cache.get(_key(_fingerprint(_Config())), _SPANS) is None
    assert (tmp_path / "nested" / "features.sqlite").exists()


def test_put_then_get_returns_the_value(tmp_path: Path) -> None:
    """A stored answer comes back with its types (tuples stay tuples)."""
    value = [[(0.0, 1.5), (2.0, 3.25)], []]
    key = _key(_fingerprint(_Config()))
    with FeatureCache(tmp_path / "features.sqlite") as cache:
        cache.put(key, value, _SPANS)
        assert cache.get(key, _SPANS) == value


def test_values_survive_reopening(tmp_path: Path) -> None:
    """The cache is a file: a new process finds what an earlier one stored."""
    key = _key(_fingerprint(_Config()))
    with FeatureCache(tmp_path / "features.sqlite") as cache:
        cache.put(key, [[(0.0, 1.0)]], _SPANS)
    with FeatureCache(tmp_path / "features.sqlite") as cache:
        assert cache.get(key, _SPANS) == [[(0.0, 1.0)]]


def test_every_key_part_separates_entries(tmp_path: Path) -> None:
    """Another audio, track, channel or fingerprint is a miss."""
    fingerprint = _fingerprint(_Config())
    with FeatureCache(tmp_path / "features.sqlite") as cache:
        cache.put(_key(fingerprint), [[(0.0, 1.0)]], _SPANS)

        assert cache.get(_key(fingerprint, audio="b" * 64), _SPANS) is None
        assert cache.get(_key(fingerprint, track=1), _SPANS) is None
        assert cache.get(_key(fingerprint, channel=ALL_CHANNELS), _SPANS) is None
        assert cache.get(_key(_fingerprint(_Config(threshold=0.7))), _SPANS) is None


def test_put_replaces_an_older_value(tmp_path: Path) -> None:
    """Storing under the same key again keeps the newest answer."""
    key = _key(_fingerprint(_Config()))
    with FeatureCache(tmp_path / "features.sqlite") as cache:
        cache.put(key, [[(0.0, 1.0)]], _SPANS)
        cache.put(key, [[(0.0, 2.0)]], _SPANS)
        assert cache.get(key, _SPANS) == [[(0.0, 2.0)]]


def test_fingerprints_are_readable_in_the_file(tmp_path: Path) -> None:
    """Behind each digest the file keeps the kind, settings and versions as JSON."""
    fingerprint = _fingerprint(_Config(threshold=0.7))
    path = tmp_path / "features.sqlite"
    with FeatureCache(path) as cache:
        cache.put(_key(fingerprint), [], _SPANS)
    with closing(sqlite3.connect(path)) as db:
        row = db.execute("SELECT kind, settings, versions FROM fingerprints").fetchone()

    assert row == ("vad", '{"threshold":0.7,"type":"fake"}', '{"feature":"1"}')


def test_a_file_of_another_schema_version_is_emptied(tmp_path: Path) -> None:
    """An old cache file is reset instead of being read with the wrong layout."""
    path = tmp_path / "features.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE features (old TEXT)")
        db.execute("PRAGMA user_version = 999")
        db.commit()
    key = _key(_fingerprint(_Config()))

    with FeatureCache(path) as cache:
        assert cache.get(key, _SPANS) is None
        cache.put(key, [[(0.0, 1.0)]], _SPANS)
        assert cache.get(key, _SPANS) == [[(0.0, 1.0)]]


def _write_version_1(path: Path, fingerprint: Fingerprint, value: str) -> None:
    """Write a cache file the way schema version 1 laid it out, with one entry."""
    settings, versions = fingerprint.to_json()
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            "CREATE TABLE fingerprints (digest TEXT PRIMARY KEY, kind TEXT NOT NULL,"
            " settings TEXT NOT NULL, versions TEXT NOT NULL)"
        )
        db.execute(
            "CREATE TABLE features (audio TEXT NOT NULL, channel INTEGER NOT NULL,"
            " fingerprint TEXT NOT NULL, value TEXT NOT NULL, created TEXT NOT NULL,"
            " PRIMARY KEY (audio, channel, fingerprint)) WITHOUT ROWID"
        )
        db.execute(
            "INSERT INTO fingerprints VALUES (?, ?, ?, ?)",
            (fingerprint.digest, fingerprint.kind, settings, versions),
        )
        db.execute(
            "INSERT INTO features VALUES (?, ?, ?, ?, ?)",
            ("a" * 64, 0, fingerprint.digest, value, "2026-11-30T00:00:00+00:00"),
        )
        db.execute("PRAGMA user_version = 1")
        db.commit()


def test_a_version_1_file_is_migrated_as_track_0(tmp_path: Path) -> None:
    """Entries of version 1 survive: they were answers for the first audio stream."""
    path = tmp_path / "features.sqlite"
    fingerprint = _fingerprint(_Config())
    _write_version_1(path, fingerprint, "[[[0.0,1.0]]]")

    with FeatureCache(path) as cache:
        assert cache.get(_key(fingerprint, track=0), _SPANS) == [[(0.0, 1.0)]]
        assert cache.get(_key(fingerprint, track=1), _SPANS) is None
        cache.put(_key(fingerprint, track=1), [[(2.0, 3.0)]], _SPANS)
        assert cache.get(_key(fingerprint, track=1), _SPANS) == [[(2.0, 3.0)]]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (2,)


def test_open_uses_the_cache_dir_from_settings(tmp_path: Path) -> None:
    """The file lives at <cache_dir>/features.sqlite."""
    with FeatureCache.open(AppSettings(cache_dir=tmp_path)):
        pass
    assert (tmp_path / CACHE_FILE).exists()
