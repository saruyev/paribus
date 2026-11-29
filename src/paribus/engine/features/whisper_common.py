"""What every Whisper runtime shares: Whisper's languages and its own language codes."""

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
