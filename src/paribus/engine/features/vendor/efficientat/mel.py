"""Log-mel input of EfficientAT models: `AugmentMelSTFT` in evaluation mode (adapted, MIT).

From models/preprocess.py at commit a425fdce; see NOTICE.md. Training-time
augmentation is gone, and the Kaldi mel filter bank is computed here instead of by
torchaudio.
"""

import math

import torch
from torch import Tensor, nn


def _mel(freq: Tensor) -> Tensor:
    """Kaldi's mel scale: 1127 ln(1 + f / 700)."""
    return 1127.0 * torch.log(1.0 + freq / 700.0)


def _kaldi_mel_banks(
    num_bins: int, n_fft: int, sample_rate: float, low_freq: float, high_freq: float
) -> Tensor:
    """Triangular mel filters, shaped (num_bins, n_fft // 2), as Kaldi builds them.

    This is `torchaudio.compliance.kaldi.get_mel_banks` without vocal tract length
    warping, which EfficientAT turns off (warp factor 1.0).
    """
    fft_bin_width = sample_rate / n_fft
    mel_low = 1127.0 * math.log(1.0 + low_freq / 700.0)
    mel_high = 1127.0 * math.log(1.0 + high_freq / 700.0)
    delta = (mel_high - mel_low) / (num_bins + 1)
    bins = torch.arange(num_bins, dtype=torch.float32).unsqueeze(1)
    left = mel_low + bins * delta
    center = mel_low + (bins + 1.0) * delta
    right = mel_low + (bins + 2.0) * delta
    mel = _mel(fft_bin_width * torch.arange(n_fft // 2, dtype=torch.float32)).unsqueeze(0)
    up = (mel - left) / (center - left)
    down = (right - mel) / (right - center)
    return torch.clamp(torch.minimum(up, down), min=0.0)


class MelSpectrogram(nn.Module):
    """Waveforms at `sample_rate` -> normalized log-mel spectrograms, as the models expect.

    Defaults are the ones every `mn*_as` model was trained with: 32 kHz, 25 ms windows
    (800 frames), 10 ms hops (320), 1024-point FFT, 128 mel bands from 0 to 15 kHz.
    """

    window: Tensor
    preemphasis: Tensor
    mel_basis: Tensor

    def __init__(
        self,
        n_mels: int = 128,
        sample_rate: int = 32000,
        win_length: int = 800,
        hop_length: int = 320,
        n_fft: int = 1024,
        fmin: float = 0.0,
        fmax: float = 15000.0,
    ) -> None:
        """Precompute the window, the pre-emphasis filter and the mel filter bank."""
        super().__init__()
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length
        self.register_buffer(
            "window", torch.hann_window(win_length, periodic=False), persistent=False
        )
        self.register_buffer("preemphasis", torch.tensor([[[-0.97, 1.0]]]), persistent=False)
        banks = _kaldi_mel_banks(n_mels, n_fft, sample_rate, fmin, fmax)
        self.register_buffer("mel_basis", nn.functional.pad(banks, (0, 1)), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """Turn waveforms shaped (batch, frames) into (batch, mels, time)."""
        x = nn.functional.conv1d(x.unsqueeze(1), self.preemphasis).squeeze(1)
        spec = torch.stft(
            x,
            self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            center=True,
            normalized=False,
            window=self.window,
            return_complex=True,
        )
        power = spec.real**2 + spec.imag**2
        melspec = (torch.matmul(self.mel_basis, power) + 0.00001).log()
        return (melspec + 4.5) / 5.0
