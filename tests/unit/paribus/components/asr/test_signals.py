"""Tests for signal declarations: registering, overriding from YAML, finding undeclared ones."""

from collections.abc import Iterator

import pytest
from pydantic import ValidationError

import paribus.components.asr  # noqa: F401  (registers the built-in types and their signals)
from paribus.components.asr import signals
from paribus.components.asr.signals import (
    SignalSpec,
    declared_signals,
    register_signals,
    undeclared,
)
from paribus.engine.types import TextSegment, Transcript, Word


@pytest.fixture
def clean_declarations(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give a test its own copy of the declarations, so its registrations do not leak."""
    monkeypatch.setattr(signals, "_DECLARED", dict(signals._DECLARED))
    yield


def _spec(name: str, level: signals.SignalLevel = "segment") -> SignalSpec:
    """A spec with fixed scale and direction, for tests that only care about keys."""
    return SignalSpec(name=name, level=level, scale="value", higher_is="neutral")


def test_spec_rejects_unknown_scale() -> None:
    """A scale outside the four known ones is a config error, not a free-form label."""
    with pytest.raises(ValidationError):
        SignalSpec.model_validate(
            {"name": "x", "level": "segment", "scale": "percent", "higher_is": "better"}
        )


def test_spec_key_is_level_and_name() -> None:
    """The same name on two levels gives two keys."""
    assert _spec("p", "word").key == ("word", "p")
    assert _spec("p", "segment").key != _spec("p", "word").key


@pytest.mark.usefixtures("clean_declarations")
def test_register_twice_is_refused() -> None:
    """A type declares its signals once, so a plugin cannot silently replace them."""
    register_signals("fake", [_spec("a")])
    with pytest.raises(ValueError, match="already declared"):
        register_signals("fake", [_spec("b")])


@pytest.mark.usefixtures("clean_declarations")
def test_register_refuses_duplicate_key() -> None:
    """One list cannot declare the same `(level, name)` twice."""
    with pytest.raises(ValueError, match="declared twice"):
        register_signals("fake", [_spec("a"), _spec("a")])


@pytest.mark.usefixtures("clean_declarations")
def test_extra_adds_and_overrides() -> None:
    """YAML declarations add new signals and replace the type's own by key."""
    register_signals("fake", [_spec("a"), _spec("b")])
    better_a = SignalSpec(name="a", level="segment", scale="logprob", higher_is="better")

    declared = declared_signals("fake", [better_a, _spec("c", "word")])

    assert set(declared) == {("segment", "a"), ("segment", "b"), ("word", "c")}
    assert declared[("segment", "a")] == better_a


def test_unknown_type_has_only_extra() -> None:
    """A type with no declarations (a user's own) gets what its YAML declares."""
    assert declared_signals("nobody-registered-this", [_spec("a")]) == {
        ("segment", "a"): _spec("a")
    }


def test_undeclared_finds_every_level() -> None:
    """Signals on the transcript, its segments and its words are all checked."""
    transcript = Transcript(
        text="hi",
        signals={"t": 1.0},
        segments=[
            TextSegment(
                start=0,
                end=1,
                text="hi",
                signals={"s": 1.0},
                words=[Word(text="hi", start=0, end=1, signals={"w": 1.0})],
            )
        ],
    )
    declared = {_spec("s").key: _spec("s")}

    assert undeclared(transcript, declared) == {("transcript", "t"), ("word", "w")}


def test_builtin_declarations() -> None:
    """Built-in types declare what they emit; a type with engine-specific output does not."""
    faster = declared_signals("faster-whisper", [])
    sidecar = declared_signals("sidecar", [])

    assert ("word", "probability") in faster
    assert faster[("segment", "compression_ratio")].higher_is == "worse"
    assert ("transcript", "language_probability") in declared_signals("whisper-transformers", [])
    assert ("segment", "no_speech_prob") in declared_signals("openai-http", [])
    assert {("transcript", "engine_ms"), ("segment", "avg_logprob")} <= set(sidecar)
    assert declared_signals("transformers-asr", []) == {}
