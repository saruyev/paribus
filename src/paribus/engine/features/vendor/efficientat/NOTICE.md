# EfficientAT, adapted

Source: <https://github.com/fschmid56/EfficientAT>, commit
`a425fdce92572e602a1d5634799bd9f1f2efa806`, MIT license (see `LICENSE` here).
Paper: Schmid, Koutini, Widmer, "Efficient Large-Scale Audio Tagging via
Transformer-to-CNN Knowledge Distillation", ICASSP 2023.

Only what inference of the `mn*_as` models needs is kept:

| Here | Original | Changes |
|---|---|---|
| `mobilenet.py` | `models/mn/model.py`, `block_types.py`, `utils.py` | `torchvision.ops.misc.ConvNormActivation` replaced by `_conv_norm_act`, an `nn.Sequential` with the same layout, so the published weights load unchanged and torchvision is not needed. Only the `mlp` head and channel squeeze-excitation (the `mn*_as` defaults) are kept; downloading, the other heads, frequency/time SE and `print` calls are removed. |
| `mel.py` | `models/preprocess.py` | Only the evaluation path of `AugmentMelSTFT` is kept, without SpecAugment. `torchaudio.compliance.kaldi.get_mel_banks` is replaced by `_kaldi_mel_banks`, the same formula in torch, so torchaudio is not needed. `torch.stft` returns a complex tensor (the real-pair form is deprecated); the power is the same. |

The outputs were checked against the original code with the published `mn10_as`
weights before this copy was added: on the same audio, the mel spectrograms, logits and
probabilities were identical (maximum absolute difference 0.0).
Weights are not vendored: paribus downloads them from the author's GitHub release and
checks their sha256.
