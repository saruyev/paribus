"""What every Whisper runtime shares: its languages, its language codes and its signals."""

from paribus.components.asr.signals import SignalSpec

# Whisper's languages as ISO 639-1 codes. Whisper writes Javanese as `jw`; `haw` and
# `yue` have no two-letter code and are left out.
# fmt: off
WHISPER_LANGUAGES = [
    "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cs", "cy",
    "da", "de", "el", "en", "es", "et", "eu", "fa", "fi", "fo", "fr", "gl", "gu", "ha", "he",
    "hi", "hr", "ht", "hu", "hy", "id", "is", "it", "ja", "jv", "ka", "kk", "km", "kn", "ko",
    "la", "lb", "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my",
    "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru", "sa", "sd", "si", "sk",
    "sl", "sn", "so", "sq", "sr", "su", "sv", "sw", "ta", "te", "tg", "th", "tk", "tl", "tr",
    "tt", "uk", "ur", "uz", "vi", "yi", "yo", "zh",
]
# fmt: on
# Our code -> Whisper's, where they differ.
_WHISPER_CODE = {"jv": "jw"}


def whisper_code(language: str | None) -> str | None:
    """Return the code Whisper wants for an ISO 639-1 one; None stays None (detect)."""
    return _WHISPER_CODE.get(language, language) if language else None


def iso_code(code: str | None) -> str | None:
    """Return the ISO 639-1 code for one Whisper gave, or None if there is none (`haw`)."""
    iso = {whisper: ours for ours, whisper in _WHISPER_CODE.items()}.get(code or "", code)
    return iso if iso in WHISPER_LANGUAGES else None


# Whisper's English names of its languages, as OpenAI's API reports them ("english").
# fmt: off
WHISPER_LANGUAGE_NAMES = {
    "af": "afrikaans", "am": "amharic", "ar": "arabic", "as": "assamese",
    "az": "azerbaijani", "ba": "bashkir", "be": "belarusian", "bg": "bulgarian",
    "bn": "bengali", "bo": "tibetan", "br": "breton", "bs": "bosnian", "ca": "catalan",
    "cs": "czech", "cy": "welsh", "da": "danish", "de": "german", "el": "greek",
    "en": "english", "es": "spanish", "et": "estonian", "eu": "basque", "fa": "persian",
    "fi": "finnish", "fo": "faroese", "fr": "french", "gl": "galician", "gu": "gujarati",
    "ha": "hausa", "he": "hebrew", "hi": "hindi", "hr": "croatian", "ht": "haitian creole",
    "hu": "hungarian", "hy": "armenian", "id": "indonesian", "is": "icelandic",
    "it": "italian", "ja": "japanese", "jv": "javanese", "ka": "georgian", "kk": "kazakh",
    "km": "khmer", "kn": "kannada", "ko": "korean", "la": "latin", "lb": "luxembourgish",
    "ln": "lingala", "lo": "lao", "lt": "lithuanian", "lv": "latvian", "mg": "malagasy",
    "mi": "maori", "mk": "macedonian", "ml": "malayalam", "mn": "mongolian",
    "mr": "marathi", "ms": "malay", "mt": "maltese", "my": "myanmar", "ne": "nepali",
    "nl": "dutch", "nn": "nynorsk", "no": "norwegian", "oc": "occitan", "pa": "punjabi",
    "pl": "polish", "ps": "pashto", "pt": "portuguese", "ro": "romanian", "ru": "russian",
    "sa": "sanskrit", "sd": "sindhi", "si": "sinhala", "sk": "slovak", "sl": "slovenian",
    "sn": "shona", "so": "somali", "sq": "albanian", "sr": "serbian", "su": "sundanese",
    "sv": "swedish", "sw": "swahili", "ta": "tamil", "te": "telugu", "tg": "tajik",
    "th": "thai", "tk": "turkmen", "tl": "tagalog", "tr": "turkish", "tt": "tatar",
    "uk": "ukrainian", "ur": "urdu", "uz": "uzbek", "vi": "vietnamese", "yi": "yiddish",
    "yo": "yoruba", "zh": "chinese",
}
# fmt: on


def code_for_name(name: str | None) -> str | None:
    """Return the ISO 639-1 code for a language Whisper names ("english"), else None."""
    codes = {full: code for code, full in WHISPER_LANGUAGE_NAMES.items()}
    return codes.get((name or "").strip().lower())


# The detected language's probability, on the transcript (faster-whisper, transformers).
LANGUAGE_PROBABILITY = SignalSpec(
    name="language_probability",
    level="transcript",
    scale="probability",
    higher_is="better",
    means="how sure the model is of the language it detected or was told",
)

# Whisper's per-segment decoding signals, under Whisper's names. Runtimes that keep them
# (faster-whisper, an OpenAI-style verbose_json answer) declare these.
WHISPER_SEGMENT_SIGNALS = (
    SignalSpec(
        name="avg_logprob",
        level="segment",
        scale="logprob",
        higher_is="better",
        means="mean log-probability of the segment's tokens",
    ),
    SignalSpec(
        name="no_speech_prob",
        level="segment",
        scale="probability",
        higher_is="neutral",
        means="the model's belief that the window holds no speech; a fault only with text",
    ),
    SignalSpec(
        name="compression_ratio",
        level="segment",
        scale="ratio",
        higher_is="worse",
        means="gzip ratio of the segment's text; high means repeated text, a decoding loop",
    ),
    SignalSpec(
        name="temperature",
        level="segment",
        scale="value",
        higher_is="worse",
        means="sampling temperature of the accepted decode; above 0, fallback was needed",
    ),
)
