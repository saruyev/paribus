"""The prompted families `transformers-asr` knows out of the box: Canary and Qwen3-ASR.

Each family says how its processor is asked to transcribe one channel and how the
answer is read back, through transformers' own `apply_transcription_request` and
decoding; nothing here changes what the model wrote beyond what transformers' own
reading does. A family of your own is added the same way, from your plugin: build a
`Family` and `register_family` it under the model's `model_type`.
"""

from typing import Any

from paribus.engine.features.transformers_asr import Ask, Family, Heard, register_family


def _canary_ask(processor: Any, ask: Ask) -> Any:
    """Canary's request: source and target language the same, so it transcribes.

    Canary has no language detection; told nothing, its processor asks for English,
    and what the model makes of other speech is its result.
    """
    language = {}
    if ask.language is not None:
        language = {"source_language": ask.language, "target_language": ask.language}
    return processor.apply_transcription_request(audio=ask.samples, **language, **ask.prompt)


def _canary_read(processor: Any, ids: Any) -> Heard:
    """Canary's answer is the text alone; the language is the one it was asked for."""
    return Heard(str(processor.decode(ids, skip_special_tokens=True)))


def _qwen3_ask(processor: Any, ask: Ask) -> Any:
    """Qwen3-ASR's request.

    Told a language, the processor writes it into the answer's start
    ("language Spanish<asr_text>"), so the model only writes the text.
    """
    return processor.apply_transcription_request(
        audio=ask.samples, language=ask.language, **ask.prompt
    )


def _qwen3_read(processor: Any, ids: Any) -> Heard:
    """Qwen3-ASR's answer, parsed by its processor: "language English<asr_text>...".

    The parse is transformers' port of the original one, and like it, it trims runs of
    repeated characters and phrases from the text. A model that was told the language
    writes none, so it stays the one asked for.
    """
    parsed = processor.decode(ids, return_format="parsed")
    return Heard(str(parsed["transcription"]), qwen3_code(parsed["language"]))


def qwen3_code(name: str | None) -> str | None:
    """The ISO 639-1 code of a language Qwen3-ASR names ("English").

    None for one it names that has none (Cantonese, `yue`) or an empty answer.
    """
    from transformers.models.qwen3_asr.processing_qwen3_asr import LANGUAGE_CODE_TO_NAME

    if not name:
        return None
    codes = {full.lower(): code for code, full in LANGUAGE_CODE_TO_NAME.items()}
    code = codes.get(name.strip().lower())
    return code if code is not None and len(code) == 2 else None


register_family("canary", Family(ask=_canary_ask, read=_canary_read))
register_family("qwen3_asr", Family(ask=_qwen3_ask, read=_qwen3_read))
