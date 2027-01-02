"""Whisper's text normalizers, vendored so scoring needs no torch (see NOTICE.md)."""

from .basic import BasicTextNormalizer as BasicTextNormalizer
from .english import EnglishTextNormalizer as EnglishTextNormalizer
