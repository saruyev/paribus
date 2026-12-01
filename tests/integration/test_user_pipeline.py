"""The example user pipeline end to end: imported as a plugin, built, run on a wav file."""

import sys
import wave
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from paribus.components.asr import ASRS, AsrConfig, register_asr
from paribus.components.asr.pipeline import PipelineConfig, build_pipeline
from paribus.engine.audio import AudioData
from paribus.engine.plugins import import_plugins
from paribus.engine.types import SampleRecord, Transcript

_EXAMPLE = Path(__file__).parents[2] / "examples" / "user_pipeline"
_RATE = 8000


class _Seen(AsrConfig):
    """Settings of the recording model; nothing beyond the common ones."""


class _SeeingAsr:
    """An inner model that keeps the last audio it was given."""

    last: AudioData | None = None

    def __init__(self, config: _Seen) -> None:
        """Keep the settings."""
        self.config = config

    @property
    def languages(self) -> Sequence[str]:
        """Return the languages from the config."""
        return self.config.languages

    @property
    def forces_language(self) -> bool:
        """Return False, so the pipeline must say the same."""
        return False

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """Remember the audio; one empty transcript per channel."""
        _SeeingAsr.last = audio
        return [Transcript(text="") for _ in range(audio.samples.shape[0])]

    def runtime(self) -> dict[str, str]:
        """Return a fixed runtime."""
        return {"framework": "seeing"}

    def settings(self) -> dict[str, Any]:
        """Return the config."""
        return self.config.model_dump()

    def close(self) -> None:
        """Nothing to free."""


@pytest.fixture
def plugin() -> Iterator[None]:
    """Import the example plugin with a recording inner type, and undo both afterwards."""
    with ASRS.restored():
        register_asr("seeing", _Seen, _SeeingAsr)
        import_plugins(["my_pipeline"], _EXAMPLE)
        yield
    sys.modules.pop("my_pipeline", None)


def _stereo(path: Path) -> SampleRecord:
    """A record on a stereo wav: a loud left side (peak 0.5) and a quiet right one (0.1)."""
    t = np.arange(_RATE) / _RATE
    tone = np.sin(2 * np.pi * 440 * t)
    frames = np.stack([0.5 * tone, 0.1 * tone], axis=1)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(_RATE)
        out.writeframes((frames * 32767).astype("<i2").tobytes())
    return SampleRecord(id="s", audio=path)


@pytest.mark.usefixtures("plugin")
def test_each_channel_normalized_on_its_own(tmp_path: Path) -> None:
    """The inner model gets both channels at the file's rate, each at the target peak."""
    pipeline = build_pipeline(
        {
            "name": "normalized",
            "asr": {
                "type": "my-pipeline",
                "languages": ["en"],
                "target_peak": 0.8,
                "inner": {"type": "seeing", "languages": ["en"]},
            },
        }
    )

    result = pipeline.transcribe(_stereo(tmp_path / "s.wav"))

    seen = _SeeingAsr.last
    assert seen is not None
    assert seen.sample_rate == _RATE
    assert np.abs(seen.samples).max(axis=1) == pytest.approx([0.8, 0.8], abs=1e-3)
    assert len(result.transcripts) == 2
    assert not pipeline.asr.forces_language
    assert pipeline.runtime()["my_pipeline"] == "1"


def test_example_yaml_is_a_valid_pipeline() -> None:
    """The shipped YAML validates as a pipeline config, signals included."""
    raw = yaml.safe_load((_EXAMPLE / "pipeline.yaml").read_text(encoding="utf-8"))

    config = PipelineConfig.model_validate(raw["pipeline"])

    assert raw["plugins"] == ["my_pipeline"]
    assert config.asr["type"] == "my-pipeline"
    assert len(config.signals) == 6
