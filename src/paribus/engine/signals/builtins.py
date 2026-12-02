"""Built-in rung-1 signals: output heuristics and model confidence, read from features.

- `threshold`: one numeric feature above or below a threshold. It covers most of rung 1:
  compression ratio and repetition (loops), words per second of speech out of range,
  and the model's own confidence from the `asr_model` pack (`no_speech_prob`,
  `avg_logprob`, word probability).
- `text_without_speech`: the model wrote words where the VAD heard almost no speech, at
  the level of the whole row. Text placed in silence by its timestamps is a finer
  feature of a later pack.
- `empty_with_speech`: the model wrote nothing where the VAD heard plenty of speech.
- `phrases`: the text holds a phrase known to be written over silence or music
  ("thank you for watching"); the list is the config's, extend it with what your
  pipeline writes.

The defaults here are starting points, not findings: reliability vs gold calibrates
them per model and runtime.
"""

from collections.abc import Mapping
from typing import Literal

from pydantic import Field

from paribus.components.asr.scoring import normalize
from paribus.engine.features import FeatureValue
from paribus.engine.signals import SignalConfig, SignalInfo, SignalInput, register_signal


def number(values: Mapping[str, FeatureValue], name: str) -> float | None:
    """Return feature `name` as a float: a bool as 0 or 1, None if missing or not numeric."""
    value = values.get(name)
    if isinstance(value, bool | int | float):
        return float(value)
    return None


def _info(config: SignalConfig, means: str) -> SignalInfo:
    """Return the info of a rung-1 signal; the config's own `means` wins over `means`."""
    return SignalInfo(name=config.name, symptom=config.symptom, rung=1, means=config.means or means)


class ThresholdConfig(SignalConfig):
    """Settings of a `threshold` signal.

    Attributes:
        feature: The feature it reads (`compression_ratio`).
        direction: `above` flags values over `threshold`, `below` values under it.
        threshold: Where the flag starts; the score does not depend on it.
    """

    type: Literal["threshold"] = "threshold"
    feature: str = Field(min_length=1)
    direction: Literal["above", "below"]
    threshold: float


class ThresholdSignal:
    """One feature against a threshold; the score is the value, negated for `below`."""

    def __init__(self, config: ThresholdConfig) -> None:
        """Keep the config."""
        self.config = config
        side = ">" if config.direction == "above" else "<"
        self._info = _info(config, f"{config.feature} {side} {config.threshold:g}")

    @property
    def info(self) -> SignalInfo:
        """Return the signal's info."""
        return self._info

    def score(self, row: SignalInput) -> float | None:
        """Return the feature's value, negated for `below` so that higher is worse."""
        value = number(row.values, self.config.feature)
        if value is None:
            return None
        return value if self.config.direction == "above" else -value

    def flag(self, row: SignalInput) -> bool | None:
        """Return True when the value is past the threshold, strictly."""
        value = number(row.values, self.config.feature)
        if value is None:
            return None
        if self.config.direction == "above":
            return value > self.config.threshold
        return value < self.config.threshold


class TextWithoutSpeechConfig(SignalConfig):
    """Settings of a `text_without_speech` signal.

    Attributes:
        max_speech_ratio: At most this share of VAD speech counts as none.
        min_words: At least this many words count as text.
    """

    type: Literal["text_without_speech"] = "text_without_speech"
    max_speech_ratio: float = Field(default=0.05, ge=0, le=1)
    min_words: int = Field(default=1, ge=1)


class TextWithoutSpeechSignal:
    """Words where the VAD heard (almost) no speech; the score is the words written there."""

    def __init__(self, config: TextWithoutSpeechConfig) -> None:
        """Keep the config."""
        self.config = config
        self._info = _info(
            config,
            f">= {config.min_words} words with speech_ratio <= {config.max_speech_ratio:g}",
        )

    @property
    def info(self) -> SignalInfo:
        """Return the signal's info."""
        return self._info

    def score(self, row: SignalInput) -> float | None:
        """Return the words written when there is no speech, 0 when there is."""
        words, ratio = number(row.values, "words"), number(row.values, "speech_ratio")
        if words is None or ratio is None:
            return None
        return words if ratio <= self.config.max_speech_ratio else 0.0

    def flag(self, row: SignalInput) -> bool | None:
        """Return True when enough words sit on (almost) no speech."""
        score = self.score(row)
        return None if score is None else score >= self.config.min_words


class EmptyWithSpeechConfig(SignalConfig):
    """Settings of an `empty_with_speech` signal.

    Attributes:
        min_speech_ratio: At least this share of VAD speech counts as plenty.
    """

    type: Literal["empty_with_speech"] = "empty_with_speech"
    symptom: str = Field(default="high_error", pattern=r"^[a-z][a-z0-9_]*$")
    min_speech_ratio: float = Field(default=0.3, ge=0, le=1)


class EmptyWithSpeechSignal:
    """No text over speech; the score is the speech ratio of an empty output, else 0."""

    def __init__(self, config: EmptyWithSpeechConfig) -> None:
        """Keep the config."""
        self.config = config
        self._info = _info(config, f"empty output with speech_ratio >= {config.min_speech_ratio:g}")

    @property
    def info(self) -> SignalInfo:
        """Return the signal's info."""
        return self._info

    def score(self, row: SignalInput) -> float | None:
        """Return the speech ratio when the output is empty, 0 when there is text."""
        empty, ratio = number(row.values, "empty"), number(row.values, "speech_ratio")
        if empty is None or ratio is None:
            return None
        return ratio if empty else 0.0

    def flag(self, row: SignalInput) -> bool | None:
        """Return True when the output is empty over enough speech."""
        score = self.score(row)
        return None if score is None else score >= self.config.min_speech_ratio


class PhrasesConfig(SignalConfig):
    """Settings of a `phrases` signal.

    Attributes:
        phrases: Phrases a model is known to write over silence or music; compared
            after the same normalisation as WER (case, punctuation), as whole words.
    """

    type: Literal["phrases"] = "phrases"
    phrases: list[str] = Field(min_length=1)


class PhrasesSignal:
    """Known filler phrases in the text; the score is how many of them it holds."""

    def __init__(self, config: PhrasesConfig) -> None:
        """Normalise the phrases once."""
        self.config = config
        self._phrases = [f" {normalize(phrase)} " for phrase in config.phrases]
        self._info = _info(config, f"text holds one of {len(config.phrases)} known phrases")

    @property
    def info(self) -> SignalInfo:
        """Return the signal's info."""
        return self._info

    def score(self, row: SignalInput) -> float | None:
        """Return how many listed phrases occur in the text; None without text."""
        if row.text is None:
            return None
        text = f" {normalize(row.text)} "
        return float(sum(phrase in text for phrase in self._phrases))

    def flag(self, row: SignalInput) -> bool | None:
        """Return True when the text holds any listed phrase."""
        score = self.score(row)
        return None if score is None else score > 0


register_signal("threshold", ThresholdConfig, ThresholdSignal)
register_signal("text_without_speech", TextWithoutSpeechConfig, TextWithoutSpeechSignal)
register_signal("empty_with_speech", EmptyWithSpeechConfig, EmptyWithSpeechSignal)
register_signal("phrases", PhrasesConfig, PhrasesSignal)
