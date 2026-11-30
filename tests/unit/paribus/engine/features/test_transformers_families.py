"""Tests for the built-in prompted families, on fake processors."""

from typing import Any

import numpy as np

from paribus.engine.features.transformers_asr import FAMILIES, Ask
from paribus.engine.features.transformers_families import qwen3_code


class _Processor:
    """Logs what it is asked and decodes to a canned answer."""

    def __init__(self, decoded: Any = "") -> None:
        """Nothing asked yet."""
        self.decoded = decoded
        self.asked: list[dict[str, Any]] = []
        self.decoding: list[dict[str, Any]] = []

    def apply_transcription_request(self, **kwargs: Any) -> str:
        """Keep the request."""
        self.asked.append(kwargs)
        return "inputs"

    def decode(self, ids: Any, **kwargs: Any) -> Any:
        """The canned answer."""
        self.decoding.append(kwargs)
        return self.decoded


def _ask(language: str | None, **prompt: Any) -> Ask:
    """One second of silence to transcribe."""
    return Ask(np.zeros(16000, dtype=np.float32), 16000, language, "org/m", prompt)


def test_canary_is_asked_to_transcribe_in_the_language_given() -> None:
    """Source and target the same: transcription, not translation; prompt args pass on."""
    processor = _Processor()
    FAMILIES["canary"].ask(processor, _ask("de", punctuation=False))
    [asked] = processor.asked
    assert (asked["source_language"], asked["target_language"]) == ("de", "de")
    assert asked["punctuation"] is False


def test_canary_told_nothing_leaves_the_language_to_its_processor() -> None:
    """No language arguments at all: the processor's own default applies."""
    processor = _Processor()
    FAMILIES["canary"].ask(processor, _ask(None))
    assert set(processor.asked[0]) == {"audio"}


def test_canary_reads_back_text_only() -> None:
    """Special tokens dropped; Canary names no language."""
    processor = _Processor(" Hallo ")
    heard = FAMILIES["canary"].read(processor, [1, 2])
    assert (heard.text, heard.language) == (" Hallo ", None)
    assert processor.decoding == [{"skip_special_tokens": True}]


def test_qwen3_passes_the_language_and_reads_the_one_it_names() -> None:
    """Asked with a language or none; its parsed answer's language comes back in ISO."""
    processor = _Processor({"language": "Spanish", "transcription": "hola"})
    FAMILIES["qwen3_asr"].ask(processor, _ask(None, prompt="Paribus"))
    assert processor.asked[0]["language"] is None
    assert processor.asked[0]["prompt"] == "Paribus"
    heard = FAMILIES["qwen3_asr"].read(processor, [1])
    assert (heard.text, heard.language) == ("hola", "es")
    assert processor.decoding == [{"return_format": "parsed"}]


def test_qwen3_codes_are_iso_639_1_or_none() -> None:
    """A name maps back to its code; Cantonese (`yue`) and an empty answer give None."""
    assert qwen3_code("english") == "en"
    assert qwen3_code("Cantonese") is None
    assert qwen3_code(None) is None
    assert qwen3_code("Klingon") is None
