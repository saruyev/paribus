"""The WebRTC VAD behind the `Vad` protocol: the baseline Silero has to beat.

The detector from Google's WebRTC (BSD license, via the `webrtcvad-wheels` build) judges
fixed frames of 16-bit PCM one by one as speech or not. It is used as it is, with no
smoothing, padding or minimum durations added, so the benchmark measures the detector
and not a tuning of it; adjacent speech frames are only joined into spans.
"""

from collections.abc import Sequence

import numpy as np
import webrtcvad

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.vad import Span, WebRtcConfig, frames_to_spans, per_channel

# int16 full scale, for turning float audio in [-1, 1] into the PCM the detector reads.
_INT16_MAX = 32767


class WebRtcVad:
    """The WebRTC VAD with the settings of one `WebRtcConfig`, run on each channel.

    Attributes:
        sample_rate: 16 kHz, one of the four rates the detector accepts.
    """

    sample_rate = 16000

    def __init__(self, config: WebRtcConfig) -> None:
        """Create the detector at the configured aggressiveness."""
        self._frame = self.sample_rate * config.frame_ms // 1000
        self._vad = webrtcvad.Vad(config.aggressiveness)

    def speech(self, audio: AudioData) -> list[list[Span]]:
        """Return the speech spans of every channel, in seconds."""
        return per_channel(audio, self.sample_rate, self._channel)

    def _channel(self, samples: Samples) -> list[Span]:
        """Return the speech spans of one 16 kHz channel; a last partial frame is skipped."""
        pcm = (np.clip(samples, -1.0, 1.0) * _INT16_MAX).astype("<i2")
        count = len(pcm) // self._frame
        flags = [
            self._vad.is_speech(
                pcm[i * self._frame : (i + 1) * self._frame].tobytes(), self.sample_rate
            )
            for i in range(count)
        ]
        runs = ((start * self._frame, end * self._frame) for start, end in _runs(flags))
        return frames_to_spans(runs, self.sample_rate)


def _runs(flags: Sequence[bool]) -> list[tuple[int, int]]:
    """Return the runs of True as (first index, index after the last), in order."""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, flag in enumerate(flags):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(flags)))
    return runs
