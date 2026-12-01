"""What each raw signal of an ASR model means, declared next to the model that gives it.

Models return raw signals under their own names (`avg_logprob`, `no_speech_prob`, a
word's `probability`) on words, segments and the whole transcript, and `Transcript`
keeps them as they are, with no normalised confidence. A number alone does not say how
to read it: is it a probability or a log-probability, and is a higher value a better or
a worse sign? A `SignalSpec` says so, once per signal, for the quality ladder's
model-specific rung (architecture section 4) and for the report.

A declaration is a meaning, not a promise that the signal is any good: Whisper turbo in
faster-whisper declares `no_speech_prob` and returns 0.0 on every clip. How far a signal
can be trusted is measured against gold, per model and runtime, never assumed here.

Built-in ASR types declare their signals with `register_signals` next to their
`register_asr`, and a plugin does the same for its own type. A type whose signals depend
on what runs behind it (`sidecar`: whisper.cpp or NeMo) declares none; the pipeline's
YAML declares them, and the same YAML can override a built-in declaration. A signal
that a transcript carries and nobody declared is reported as undeclared and not used.
"""

from collections.abc import Iterator, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from paribus.engine.types import Signals, Transcript

# Where a signal sits in a transcript: on a word, on a segment or on the whole transcript.
type SignalLevel = Literal["word", "segment", "transcript"]

# A signal's key: the same name can sit on two levels with two meanings.
type SignalKey = tuple[SignalLevel, str]


class SignalSpec(BaseModel):
    """The meaning of one raw signal, as an ASR type or a pipeline declares it.

    Attributes:
        name: The signal's name in `signals`, as the runtime spells it (`avg_logprob`).
        level: Whether it sits on words, segments or the whole transcript.
        scale: How its values read: `probability` in [0, 1], `logprob` at most 0,
            `ratio` at least 0, or `value` for anything else.
        higher_is: Whether a higher value is a `better` or `worse` sign for the text,
            or `neutral` when it says something else: a high `no_speech_prob` is no
            fault by itself, it is one when the model wrote text anyway.
        means: One line on what the signal is, for the report and the agent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    level: SignalLevel
    scale: Literal["probability", "logprob", "ratio", "value"]
    higher_is: Literal["better", "worse", "neutral"]
    means: str = ""

    @property
    def key(self) -> SignalKey:
        """Return `(level, name)`, the key a declaration is found and overridden by."""
        return (self.level, self.name)


# Declared signals of each ASR type, by the type's registered name.
_DECLARED: dict[str, tuple[SignalSpec, ...]] = {}


def register_signals(asr_type: str, specs: Sequence[SignalSpec]) -> None:
    """Declare the signals `asr_type` gives; a type declares its signals only once.

    The type does not have to be registered with `register_asr` yet, so a plugin can
    call the two in either order.

    Raises:
        ValueError: If `asr_type` already has declarations, or `specs` declares one
            `(level, name)` twice.
    """
    if asr_type in _DECLARED:
        raise ValueError(f"signals of ASR type {asr_type!r} are already declared")
    _by_key(specs)
    _DECLARED[asr_type] = tuple(specs)


def declared_signals(asr_type: str, extra: Sequence[SignalSpec]) -> dict[SignalKey, SignalSpec]:
    """Return the signals a pipeline of `asr_type` declares, by `(level, name)`.

    The type's own declarations come first; `extra`, from the pipeline's YAML, adds
    signals and replaces a declaration with the same key.

    Raises:
        ValueError: If `extra` declares one `(level, name)` twice.
    """
    return {**_by_key(_DECLARED.get(asr_type, ())), **_by_key(extra)}


def undeclared(transcript: Transcript, declared: Mapping[SignalKey, SignalSpec]) -> set[SignalKey]:
    """Return the keys of signals in `transcript` that `declared` does not explain."""
    return {key for key in _signal_keys(transcript) if key not in declared}


def _by_key(specs: Sequence[SignalSpec]) -> dict[SignalKey, SignalSpec]:
    """Index `specs` by key, refusing a key declared twice in the same list.

    Raises:
        ValueError: If two specs share a `(level, name)`.
    """
    indexed: dict[SignalKey, SignalSpec] = {}
    for spec in specs:
        if spec.key in indexed:
            raise ValueError(f"signal {spec.name!r} on {spec.level} is declared twice")
        indexed[spec.key] = spec
    return indexed


def _signal_keys(transcript: Transcript) -> Iterator[SignalKey]:
    """Yield the key of every signal in `transcript`, on every level, repeats included."""
    yield from _keys("transcript", transcript.signals)
    for segment in transcript.segments or []:
        yield from _keys("segment", segment.signals)
        for word in segment.words or []:
            yield from _keys("word", word.signals)


def _keys(level: SignalLevel, signals: Signals) -> Iterator[SignalKey]:
    """Yield `(level, name)` for each signal name in `signals`."""
    for name in signals:
        yield (level, name)
