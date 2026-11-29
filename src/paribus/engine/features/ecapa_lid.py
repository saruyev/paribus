"""SpeechBrain's ECAPA-TDNN language ID (VoxLingua107) behind the `LanguageId` protocol.

The model embeds a window of 16 kHz audio with an ECAPA-TDNN and classifies the
embedding into 107 languages (Apache-2.0; the checkpoint on Hugging Face is published
by SpeechBrain). Its output is a log-softmax, so the probabilities of one window sum to
one. It takes relative lengths with a batch, so the zero padding of a short last window
is left out of its statistics.

`speechbrain` is in the `lid` extra and is imported only when the real checkpoint is
loaded; torch is chosen by the `cpu` extra, as for the VAD and taggers.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.lid import (
    EcapaConfig,
    LangScores,
    Lengths,
    Probs,
    language_channels,
    language_code,
    language_windows,
)


class EcapaModel(Protocol):
    """The part of SpeechBrain's `EncoderClassifier` used here, so tests can fake it."""

    def classify_batch(self, wavs: torch.Tensor, wav_lens: torch.Tensor) -> tuple[Any, ...]:
        """Return (log posteriors (batch, languages), best score, best index, best label)."""
        ...


class EcapaLid:
    """An ECAPA language ID with the settings of one `EcapaConfig`, on CPU at 16 kHz.

    It takes an already loaded model and its labels, so tests can hand it a fake one;
    `load_ecapa` is what downloads the real checkpoint.

    Attributes:
        sample_rate: 16 kHz, the rate the model was trained at.
    """

    sample_rate = 16000

    def __init__(self, config: EcapaConfig, model: EcapaModel, labels: Sequence[str]) -> None:
        """Keep the model and labels, and set torch's threads for the whole process."""
        self._config = config
        self._model = model
        self._labels = list(labels)
        self._languages = [language_code(label) for label in self._labels]
        torch.set_num_threads(config.threads)

    @property
    def languages(self) -> Sequence[str]:
        """Return the codes of the 107 languages, in the order of the model's outputs."""
        return self._languages

    def scores(self, audio: AudioData) -> list[LangScores]:
        """Return every channel's language probabilities, pooled over its windows."""
        return language_channels(
            audio, self.sample_rate, self._classify, self._labels, self._config
        )

    def window_scores(self, audio: AudioData) -> list[list[LangScores]]:
        """Return every channel's language probabilities per window."""
        return language_windows(audio, self.sample_rate, self._classify, self._labels, self._config)

    def _classify(self, windows: Samples, lengths: Lengths) -> Probs:
        """Score windows (windows, frames) at 16 kHz, `batch_size` at a time."""
        parts = []
        for start in range(0, len(windows), self._config.batch_size):
            stop = start + self._config.batch_size
            wavs = torch.from_numpy(windows[start:stop])
            wav_lens = torch.from_numpy(lengths[start:stop])
            with torch.inference_mode():
                log_probs = self._model.classify_batch(wavs, wav_lens)[0]
            parts.append(torch.exp(log_probs).numpy())
        return np.concatenate(parts).astype(np.float32)


def load_ecapa(config: EcapaConfig) -> EcapaLid:
    """Download (or take from the Hugging Face cache) the checkpoint and build the LID.

    Raises:
        ValueError: If the checkpoint has no label encoder, so its outputs are unnamed.
    """
    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.utils.fetching import FetchConfig

    savedir = Path(torch.hub.get_dir()) / "speechbrain" / config.model.replace("/", "--")
    model = EncoderClassifier.from_hparams(
        source=config.model,
        savedir=str(savedir / (config.revision or "main")),
        fetch_config=FetchConfig(revision=config.revision),
        run_opts={"device": "cpu"},
    )
    encoder = getattr(model.hparams, "label_encoder", None)
    if encoder is None or not encoder.ind2lab:
        raise ValueError(f"{config.model} has no label encoder, so its languages are unnamed")
    labels = [encoder.ind2lab[index] for index in range(len(encoder.ind2lab))]
    return EcapaLid(config, model, labels)
