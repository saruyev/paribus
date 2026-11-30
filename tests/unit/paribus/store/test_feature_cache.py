"""Tests for paribus.store.feature_cache: fingerprints and keys say when an answer is reusable."""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import pytest
from pydantic import BaseModel

from paribus.engine.types import SampleRecord
from paribus.store.feature_cache import ALL_CHANNELS, CacheKey, Fingerprint, package_versions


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
