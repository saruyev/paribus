"""EfficientAT (MobileNetV3 distilled from transformers) behind the `Tagger` protocol.

EfficientAT's `mn*_as` models are CNNs trained on AudioSet by knowledge distillation
from an ensemble of transformers; `mn10_as` reaches 0.471 mAP, above AST, at a fraction
of its cost. They score 10 s windows at 32 kHz as log-mel spectrograms. The author
publishes no package, so the network and its input are an adapted copy in
`vendor/efficientat` (MIT; NOTICE.md there says what changed). The weights are
downloaded from the author's GitHub release and checked against a sha256.

The checkpoint has no class names; they are AudioSet's, in index order.
"""

import hashlib
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch

from paribus.engine.audio import AudioData, Samples
from paribus.engine.features.tagger import (
    EfficientAtConfig,
    Probs,
    Tags,
    WindowScores,
    audioset_labels,
    tag_channels,
    window_channels,
)
from paribus.engine.features.vendor.efficientat import MelSpectrogram, mobilenet
from paribus.engine.features.vendor.efficientat.mobilenet import MN


class EfficientAtTagger:
    """An EfficientAT network with the settings of one `EfficientAtConfig`, on CPU at 32 kHz.

    It takes an already built network, so tests can hand it a small random one;
    `load_efficientat` is what downloads the real weights.

    Attributes:
        sample_rate: 32 kHz, the rate the models were trained at.
    """

    sample_rate = 32000

    def __init__(self, config: EfficientAtConfig, model: MN) -> None:
        """Keep the network in inference mode, build its input, and set torch's threads.

        `torch.set_num_threads` applies to the whole process, so the last tagger built
        decides it.

        Raises:
            ValueError: If the network's outputs do not match AudioSet's 527 classes.
        """
        self._config = config
        self._model = model.eval()
        self._mel = MelSpectrogram(sample_rate=self.sample_rate).eval()
        self._labels = audioset_labels()
        outputs = model.classifier[-1].out_features
        if outputs != len(self._labels):
            raise ValueError(f"the network has {outputs} outputs, AudioSet has {len(self._labels)}")
        torch.set_num_threads(config.threads)

    @property
    def labels(self) -> Sequence[str]:
        """Return AudioSet's class names, in the order of the network's outputs."""
        return self._labels

    def tags(self, audio: AudioData) -> list[Tags]:
        """Return the group scores of every channel."""
        return tag_channels(audio, self.sample_rate, self._classify, self._labels, self._config)

    def window_scores(self, audio: AudioData) -> list[WindowScores]:
        """Return every channel's group scores per window, before pooling."""
        return window_channels(audio, self.sample_rate, self._classify, self._labels, self._config)

    def _classify(self, windows: Samples) -> Probs:
        """Score windows shaped (windows, frames) at 32 kHz, `batch_size` at a time."""
        parts = []
        for start in range(0, len(windows), self._config.batch_size):
            batch = torch.from_numpy(windows[start : start + self._config.batch_size])
            with torch.inference_mode():
                logits = self._model(self._mel(batch).unsqueeze(1))
            parts.append(torch.sigmoid(logits).numpy())
        return np.concatenate(parts).astype(np.float32)


def load_efficientat(config: EfficientAtConfig) -> EfficientAtTagger:
    """Download (or take from torch's cache) the checked weights and build the tagger."""
    model = mobilenet(width_mult=config.width)
    state = torch.load(_weights(config), map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return EfficientAtTagger(config, model)


def _weights(config: EfficientAtConfig) -> Path:
    """Return the cached weights file, downloading it first if needed; check its sha256.

    Raises:
        ValueError: If the file's sha256 is not `config.sha256`.
    """
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(config.weights_url).path).name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(config.weights_url, str(path), hash_prefix=config.sha256)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != config.sha256:
        raise ValueError(f"{path} has sha256 {digest}, expected {config.sha256}")
    return path
