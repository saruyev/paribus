"""Silero VAD behind the `Vad` protocol.

Silero is a small neural VAD (MIT license) whose weights ship inside the `silero-vad`
wheel, so nothing is downloaded at run time. It scores 32 ms windows (512 frames at
16 kHz) and `get_speech_timestamps` turns the scores into spans; this wrapper only
passes the settings through and converts the result.

The ONNX export is run with onnxruntime, not the TorchScript one: `torch.jit` is
deprecated on Python 3.14, and the ONNX model is the same network. onnxruntime is
pinned to one CPU thread by the package, so its speed is single-thread speed.
"""

import torch
from silero_vad import get_speech_timestamps, load_silero_vad

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.vad import SileroConfig, Span, frames_to_spans, per_channel


class SileroVad:
    """Silero VAD v6 (ONNX model) with the settings of one `SileroConfig`.

    The model is run at 16 kHz on each channel; other rates are resampled on a copy.

    Attributes:
        sample_rate: 16 kHz, the rate the model is run at here.
    """

    sample_rate = 16000

    def __init__(self, config: SileroConfig) -> None:
        """Load the model bundled with the package and keep the settings."""
        self._config = config
        self._model = load_silero_vad(onnx=True)

    def speech(self, audio: AudioData) -> list[list[Span]]:
        """Return the speech spans of every channel, in seconds."""
        return per_channel(audio, self.sample_rate, self._channel)

    def _channel(self, samples: Samples) -> list[Span]:
        """Return the speech spans of one 16 kHz channel."""
        stamps = get_speech_timestamps(
            torch.from_numpy(samples),
            self._model,
            threshold=self._config.threshold,
            sampling_rate=self.sample_rate,
            min_speech_duration_ms=self._config.min_speech_ms,
            min_silence_duration_ms=self._config.min_silence_ms,
            speech_pad_ms=self._config.speech_pad_ms,
        )
        return frames_to_spans(((s["start"], s["end"]) for s in stamps), self.sample_rate)
