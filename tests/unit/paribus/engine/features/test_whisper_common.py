"""Tests for what the Whisper runtimes share: language codes."""

from paribus.engine.features.whisper_common import iso_code, whisper_code


def test_codes_map_both_ways_and_codes_without_iso_form_are_none() -> None:
    """`jv` <-> `jw`; `haw` has no two-letter code; None stays None."""
    assert (whisper_code("jv"), whisper_code("en"), whisper_code(None)) == ("jw", "en", None)
    assert (iso_code("jw"), iso_code("es"), iso_code("haw"), iso_code(None)) == (
        "jv",
        "es",
        None,
        None,
    )
