"""AST (Audio Spectrogram Transformer) behind the `Tagger` protocol.

AST is a ViT over log-mel spectrograms, fine-tuned on AudioSet's 527 classes (BSD-3
code; the checkpoint on Hugging Face is published by its authors). It scores 10.24 s
windows at 16 kHz: the feature extractor turns each window into 1024 frames of 128 mel
bins, padding a shorter one. AudioSet is multi-label (a clip can be speech and music at
once), so class probabilities are a sigmoid of the logits, not a softmax.

The model and feature extractor come from `transformers`, which is in the `tagger`
extra; torch is chosen by the `cpu` extra, as for the VAD.
"""

from collections.abc import Sequence

import numpy as np
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.tagger import (
    AstConfig,
    Probs,
    Tags,
    WindowScores,
    tag_channels,
    window_channels,
)


class AstTagger:
    """AST with the settings of one `AstConfig`, run on CPU at 16 kHz.

    It takes an already loaded model and feature extractor, so tests can hand it a
    small random one; `load_ast` is what downloads the real checkpoint.

    Attributes:
        sample_rate: 16 kHz, the rate AST was trained at.
    """

    sample_rate = 16000

    def __init__(
        self, config: AstConfig, extractor: ASTFeatureExtractor, model: ASTForAudioClassification
    ) -> None:
        """Keep the parts, put the model in inference mode, and set torch's threads.

        `torch.set_num_threads` applies to the whole process, so the last tagger built
        decides it.
        """
        self._config = config
        self._extractor = extractor
        self._model = model
        model.eval()  # type: ignore[no-untyped-call]
        self._labels = _labels(model)
        torch.set_num_threads(config.threads)

    @property
    def labels(self) -> Sequence[str]:
        """Return the checkpoint's class names, in the order of its outputs."""
        return self._labels

    def tags(self, audio: AudioData) -> list[Tags]:
        """Return the group scores of every channel."""
        return tag_channels(audio, self.sample_rate, self._classify, self._labels, self._config)

    def window_scores(self, audio: AudioData) -> list[WindowScores]:
        """Return every channel's group scores per window, before pooling."""
        return window_channels(audio, self.sample_rate, self._classify, self._labels, self._config)

    def _classify(self, windows: Samples) -> Probs:
        """Score windows shaped (windows, frames) at 16 kHz, `batch_size` at a time."""
        parts = []
        for start in range(0, len(windows), self._config.batch_size):
            batch = list(windows[start : start + self._config.batch_size])
            inputs = self._extractor(batch, sampling_rate=self.sample_rate, return_tensors="pt")
            with torch.inference_mode():
                logits = self._model(**inputs).logits
            parts.append(torch.sigmoid(logits).numpy())
        return np.concatenate(parts).astype(np.float32)


def load_ast(config: AstConfig) -> AstTagger:
    """Download (or take from the Hugging Face cache) the checkpoint and build the tagger."""
    revision = config.revision or "main"
    extractor = ASTFeatureExtractor.from_pretrained(config.model, revision=revision)
    model = ASTForAudioClassification.from_pretrained(config.model, revision=revision)
    return AstTagger(config, extractor, model)


def _labels(model: ASTForAudioClassification) -> list[str]:
    """Return the model's class names in output order, from its `id2label`.

    Raises:
        ValueError: If the checkpoint has no labels, so its outputs cannot be named.
    """
    id2label = model.config.id2label
    if not id2label:
        raise ValueError("the AST checkpoint has no id2label, so its classes are unnamed")
    by_index = {int(index): label for index, label in id2label.items()}
    return [by_index[index] for index in range(len(by_index))]
