"""MobileNetV3 for audio tagging, as in EfficientAT's `mn*_as` models (adapted, MIT).

Kept close to the original (models/mn/model.py, block_types.py, utils.py at commit
a425fdce) so it can be compared line by line; see NOTICE.md for what changed. The
module and parameter names match the original, so the published state dicts load as
they are.
"""

from collections.abc import Callable
from functools import partial

import torch
from torch import Tensor, nn


def make_divisible(v: float, divisor: int, min_value: int | None = None) -> int:
    """Round a channel count to a multiple of `divisor`, by at most 10% down."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def _conv_norm_act(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    norm_layer: Callable[..., nn.Module],
    activation_layer: Callable[..., nn.Module] | None,
    stride: int = 1,
    dilation: int = 1,
    groups: int = 1,
) -> nn.Sequential:
    """Conv2d, norm, activation: torchvision's `ConvNormActivation`, same layout."""
    padding = (kernel_size - 1) // 2 * dilation
    layers: list[nn.Module] = [
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            dilation=dilation,
            groups=groups,
            bias=False,
        ),
        norm_layer(out_channels),
    ]
    if activation_layer is not None:
        layers.append(activation_layer(inplace=True))
    return nn.Sequential(*layers)


class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation over channels (arXiv 1709.01507)."""

    def __init__(self, input_dim: int, squeeze_dim: int) -> None:
        """Build the two-layer bottleneck."""
        super().__init__()
        self.fc1 = nn.Linear(input_dim, squeeze_dim)
        self.fc2 = nn.Linear(squeeze_dim, input_dim)
        self.activation = nn.ReLU()
        self.scale_activation = nn.Sigmoid()

    def forward(self, x: Tensor) -> Tensor:
        """Scale every channel by a weight computed from its mean over frequency and time."""
        scale = torch.mean(x, [2, 3], keepdim=True)
        shape = scale.size()
        scale = self.fc2(self.activation(self.fc1(scale.squeeze(2).squeeze(2))))
        weights: Tensor = self.scale_activation(scale)
        return x * weights.view(shape)


class ConcurrentSEBlock(nn.Module):
    """The original's container of SE layers; `mn*_as` use one, over channels."""

    def __init__(self, channels: int, se_r: int) -> None:
        """Build one channel SE layer, named as in the original state dict."""
        super().__init__()
        squeeze = make_divisible(channels // se_r, 8)
        self.conc_se_layers = nn.ModuleList([SqueezeExcitation(channels, squeeze)])

    def forward(self, x: Tensor) -> Tensor:
        """Apply the SE layer (max over one layer is the layer itself)."""
        layer: nn.Module = self.conc_se_layers[0]
        out: Tensor = layer(x)
        return out


class InvertedResidualConfig:
    """One MobileNetV3 bottleneck, as in Tables 1 and 2 of the MobileNetV3 paper."""

    def __init__(
        self,
        input_channels: int,
        kernel: int,
        expanded_channels: int,
        out_channels: int,
        use_se: bool,
        activation: str,
        stride: int,
        width_mult: float,
    ) -> None:
        """Scale the channel counts by `width_mult`."""
        self.input_channels = make_divisible(input_channels * width_mult, 8)
        self.kernel = kernel
        self.expanded_channels = make_divisible(expanded_channels * width_mult, 8)
        self.out_channels = make_divisible(out_channels * width_mult, 8)
        self.use_se = use_se
        self.use_hs = activation == "HS"
        self.stride = stride


class InvertedResidual(nn.Module):
    """Expand, depthwise conv, optional SE, project; residual when shapes allow."""

    def __init__(self, cnf: InvertedResidualConfig, se_r: int, norm: Callable[..., nn.Module]):
        """Build the block's layers in the original order."""
        super().__init__()
        self.use_res_connect = cnf.stride == 1 and cnf.input_channels == cnf.out_channels
        activation = nn.Hardswish if cnf.use_hs else nn.ReLU
        layers: list[nn.Module] = []
        if cnf.expanded_channels != cnf.input_channels:
            layers.append(
                _conv_norm_act(cnf.input_channels, cnf.expanded_channels, 1, norm, activation)
            )
        layers.append(
            _conv_norm_act(
                cnf.expanded_channels,
                cnf.expanded_channels,
                cnf.kernel,
                norm,
                activation,
                stride=cnf.stride,
                groups=cnf.expanded_channels,
            )
        )
        if cnf.use_se:
            layers.append(ConcurrentSEBlock(cnf.expanded_channels, se_r))
        layers.append(_conv_norm_act(cnf.expanded_channels, cnf.out_channels, 1, norm, None))
        self.block = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        """Run the block, adding the input back when it is residual."""
        result: Tensor = self.block(x)
        if self.use_res_connect:
            result = result + x
        return result


class MN(nn.Module):
    """MobileNetV3 on one-channel mel spectrograms, with the `mlp` classification head."""

    def __init__(
        self,
        setting: list[InvertedResidualConfig],
        last_channel: int,
        num_classes: int,
        se_r: int = 4,
        dropout: float = 0.2,
    ) -> None:
        """Build the feature layers and the head, with the original's module names."""
        super().__init__()
        norm = partial(nn.BatchNorm2d, eps=0.001, momentum=0.01)
        layers: list[nn.Module] = [
            _conv_norm_act(1, setting[0].input_channels, 3, norm, nn.Hardswish, stride=2)
        ]
        layers += [InvertedResidual(cnf, se_r, norm) for cnf in setting]
        last_in = setting[-1].out_channels
        layers.append(_conv_norm_act(last_in, 6 * last_in, 1, norm, nn.Hardswish))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
            nn.Linear(6 * last_in, last_channel),
            nn.Hardswish(inplace=True),
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(last_channel, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return logits shaped (batch, classes) for mel input shaped (batch, 1, mels, frames)."""
        logits: Tensor = self.classifier(self.features(x))
        return logits


def mobilenet(width_mult: float = 1.0, num_classes: int = 527) -> MN:
    """Build an untrained `mn*_as` network; `width_mult` 1.0 is mn10, 0.1 is mn01."""
    conf = partial(InvertedResidualConfig, width_mult=width_mult)
    setting = [
        conf(16, 3, 16, 16, False, "RE", 1),
        conf(16, 3, 64, 24, False, "RE", 2),
        conf(24, 3, 72, 24, False, "RE", 1),
        conf(24, 5, 72, 40, True, "RE", 2),
        conf(40, 5, 120, 40, True, "RE", 1),
        conf(40, 5, 120, 40, True, "RE", 1),
        conf(40, 3, 240, 80, False, "HS", 2),
        conf(80, 3, 200, 80, False, "HS", 1),
        conf(80, 3, 184, 80, False, "HS", 1),
        conf(80, 3, 184, 80, False, "HS", 1),
        conf(80, 3, 480, 112, True, "HS", 1),
        conf(112, 3, 672, 112, True, "HS", 1),
        conf(112, 5, 672, 160, True, "HS", 2),
        conf(160, 5, 960, 160, True, "HS", 1),
        conf(160, 5, 960, 160, True, "HS", 1),
    ]
    return MN(setting, make_divisible(1280 * width_mult, 8), num_classes)
