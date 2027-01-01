"""Tests for the `lid` node: the language the model is told, from a LID or from the record."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from paribus.components.lid import LIDS, LangScores, LidConfig, register_lid
from paribus.components.lid.node import LidNode, LidNodeConfig
from paribus.engine.audio import AudioData
from paribus.engine.nodes import Flow, Part
from paribus.engine.types import SampleRecord

_RATE = 1000


class _FakeLidConfig(LidConfig):
    """Settings of the fake LID.

    Attributes:
        answers: One answer per call, each a list of per-channel scores; the last repeats.
    """

    type: str = "fake-lid"
    answers: list[list[LangScores]]


class _FakeLid:
    """A LID that answers what it was configured to, whatever the audio."""

    languages = ("en", "es", "gl")

    def __init__(self, config: _FakeLidConfig) -> None:
        """Keep the answers and start at the first."""
        self.config = config
        self.calls = 0

    def scores(self, audio: AudioData) -> list[LangScores]:
        """Return the next configured answer (the last one again when they run out)."""
        answer = self.config.answers[min(self.calls, len(self.config.answers) - 1)]
        self.calls += 1
        return answer

    def window_scores(self, audio: AudioData) -> list[list[LangScores]]:
        """Return the scores as one window per channel."""
        return [[scores] for scores in self.scores(audio)]


@pytest.fixture(autouse=True)
def fake_type() -> Iterator[None]:
    """Register the fake LID for one test only."""
    with LIDS.restored():
        register_lid("fake-lid", _FakeLidConfig, _FakeLid)
        yield


def _flow(*seconds: float, language: str | None = None) -> Flow:
    """A flow of mono parts of the given lengths, for a record in `language`."""
    parts = tuple(
        Part(AudioData(np.zeros((1, int(_RATE * s)), dtype=np.float32), _RATE)) for s in seconds
    )
    record = SampleRecord(id="r", audio=Path("r.wav"), language=language)
    return Flow(record=record, parts=parts)


def _node(answers: list[list[LangScores]], **settings: object) -> LidNode:
    """A `forced-lid` node over the fake LID."""
    raw = {"type": "lid", "lid": {"type": "fake-lid", "answers": answers}, **settings}
    return LidNode(LidNodeConfig.model_validate(raw))


def test_the_best_language_is_told() -> None:
    """A confident LID decides the language."""
    node = _node([[{"en": 0.9, "es": 0.1}]])

    assert node.run(_flow(5.0)).language == "en"


def test_channels_count_equally_and_parts_by_their_length() -> None:
    """Two channels that disagree are averaged; a long part outvotes a short one."""
    channels = _node([[{"en": 0.8, "es": 0.2}, {"en": 0.2, "es": 0.8}]], min_probability=0.4)
    parts = _node([[{"en": 1.0, "es": 0.0}], [{"en": 0.0, "es": 1.0}]], min_probability=0.4)

    assert channels.run(_flow(5.0)).language == "en"  # 0.5 vs 0.5: the first wins the tie
    assert parts.run(_flow(1.0, 3.0)).language == "es"


def test_an_unsure_lid_leaves_the_language_to_the_model() -> None:
    """Below `min_probability` the LID abstains."""
    node = _node([[{"en": 0.45, "es": 0.35, "gl": 0.2}]], min_probability=0.5)

    assert node.run(_flow(5.0)).language is None


def test_the_closed_list_decides_between_its_own_languages() -> None:
    """A Spanish call is not answered with Galician when the traffic is English or Spanish."""
    scores = {"en": 0.1, "es": 0.4, "gl": 0.5}

    assert _node([[scores]], min_probability=0.4).run(_flow(5.0)).language == "gl"
    closed = _node([[scores]], allowed=["EN", "es"], min_probability=0.4)
    assert closed.run(_flow(5.0)).language == "es"


def test_a_typo_in_the_closed_list_is_an_error() -> None:
    """A language the LID does not know cannot pass for one with probability zero."""
    with pytest.raises(ValueError, match="does not know"):
        _node([[{"en": 0.6, "es": 0.4}]], allowed=["en", "xx"]).run(_flow(5.0))


def test_oracle_tells_the_record_language_without_a_model() -> None:
    """`oracle` needs no LID and gives None for a record with no language."""
    node = LidNode(LidNodeConfig(type="lid", mode="oracle"))

    assert node.run(_flow(5.0, language="es")).language == "es"
    assert node.run(_flow(5.0)).language is None


def test_the_mode_and_the_model_must_agree() -> None:
    """`forced-lid` needs a LID, `oracle` takes none."""
    with pytest.raises(ValueError, match="forced-lid needs a 'lid'"):
        LidNodeConfig(type="lid")
    with pytest.raises(ValueError, match="oracle reads"):
        LidNodeConfig(type="lid", mode="oracle", lid={"type": "fake-lid", "answers": [[]]})
