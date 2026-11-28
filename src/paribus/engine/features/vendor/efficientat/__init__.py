"""EfficientAT MobileNetV3 audio taggers (MIT, Florian Schmid), adapted; see NOTICE.md."""

from paribus.engine.features.vendor.efficientat.mel import MelSpectrogram
from paribus.engine.features.vendor.efficientat.mobilenet import mobilenet

__all__ = ["MelSpectrogram", "mobilenet"]
