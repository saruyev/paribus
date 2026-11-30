"""EfficientAT MobileNetV3 audio taggers (MIT, Florian Schmid), adapted; see NOTICE.md."""

from paribus.components.tagger.vendor.efficientat.mel import MelSpectrogram
from paribus.components.tagger.vendor.efficientat.mobilenet import mobilenet

__all__ = ["MelSpectrogram", "mobilenet"]
