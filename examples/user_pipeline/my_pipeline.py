"""An example user pipeline: its own preprocessing in front of any registered ASR model.

A real pipeline rarely sends raw audio to its model: it normalizes, filters or trims
first, and that preprocessing is part of what paribus investigates. To make such a
pipeline the system under test, register it as an ASR type from a module of your own
and name the module in `plugins:`; nothing in paribus is edited.

This example normalizes each channel's peak, then hands the audio to an inner model
built from its own YAML (`inner`), so the same preprocessing can sit in front of
faster-whisper, a sidecar or an HTTP server. It keeps the audio contract (architecture
section 5.1): each channel is scaled on its own, on a copy, at its own sample rate;
channels are never mixed.

If your pipeline is a service in another language, you do not need a plugin: reach it
with `openai-http` or the `sidecar` protocol instead.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from pydantic import Field

from paribus.components.asr import Asr, AsrConfig, build_asr, register_asr
from paribus.engine.audio import AudioData
from paribus.engine.types import Transcript


class MyPipelineConfig(AsrConfig):
    """Settings of the example pipeline.

    Attributes:
        inner: The model behind the preprocessing, as `build_asr` takes it.
        target_peak: The peak each channel is scaled to, in (0, 1].
    """

    inner: dict[str, Any]
    target_peak: float = Field(default=0.9, gt=0, le=1)


def peak_normalized(audio: AudioData, target_peak: float) -> AudioData:
    """Return a copy with each channel scaled so its peak is `target_peak`.

    Channels are scaled one by one, so a quiet side is not judged by a loud one. A
    silent channel stays silent.
    """
    peaks = np.abs(audio.samples).max(axis=1, keepdims=True)
    gains = np.divide(target_peak, peaks, out=np.ones_like(peaks), where=peaks > 0)
    return AudioData(
        samples=(audio.samples * gains).astype(np.float32), sample_rate=audio.sample_rate
    )


class MyPipelineAsr:
    """The preprocessing, then the inner model; everything else is the inner model's."""

    def __init__(self, config: MyPipelineConfig) -> None:
        """Build the inner model from its own settings."""
        self.config = config
        self.inner: Asr = build_asr(config.inner)

    @property
    def languages(self) -> Sequence[str]:
        """Return the languages this pipeline serves, as its config states them."""
        return self.config.languages

    @property
    def forces_language(self) -> bool:
        """Return whether the inner model can be told the language."""
        return self.inner.forces_language

    def transcribe(self, audio: AudioData, language: str | None = None) -> list[Transcript]:
        """Normalize each channel, then transcribe with the inner model."""
        return self.inner.transcribe(peak_normalized(audio, self.config.target_peak), language)

    def runtime(self) -> dict[str, str]:
        """Return the inner model's runtime and this pipeline's own version."""
        return {**self.inner.runtime(), "my_pipeline": "1"}

    def settings(self) -> dict[str, Any]:
        """Return the preprocessing settings and every setting the inner model applied."""
        return {"target_peak": self.config.target_peak, "inner": self.inner.settings()}

    def close(self) -> None:
        """Free the inner model."""
        self.inner.close()


register_asr("my-pipeline", MyPipelineConfig, MyPipelineAsr)
