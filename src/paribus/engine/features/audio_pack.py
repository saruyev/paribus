"""The `audio` feature pack: what a record's audio is, one row per channel.

Features (architecture section 6), each measured per channel at the audio's own rate:

- what the audio is: duration, sample rate, channel count, codec;
- its level: integrated loudness, peak, share of clipped samples (`signal.py`);
- its speech, from the shared VAD: share of speech, number of speech spans, the longest
  stretch without speech (leading and trailing silence included);
- music and noise, from the shared tagger's `music` and `noise` groups.

The tagger's noise score is weak (the T0 and T8 benchmarks found both shipped taggers
hear added noise with low confidence); its `means` says so, and a noise estimate from
SNR is a feature of its own.
A track with holes is measured on its decoded samples, the holes left out, the way a
pipeline that decodes the file sees it.

SNR, language and the near-duplicate fingerprint are features of later packs.
"""

from collections.abc import Sequence
from typing import Literal

from paribus.components.vad import Span
from paribus.engine.features import (
    FeatureRow,
    FeatureSpec,
    FeatureValue,
    PackConfig,
    RecordContext,
    register_pack,
)
from paribus.engine.features.signal import ChannelLevels

SPECS = (
    FeatureSpec(
        name="duration_s",
        across_channels="same",
        kind="float",
        unit="s",
        means="Length of the audio.",
    ),
    FeatureSpec(
        name="sample_rate",
        across_channels="same",
        kind="int",
        unit="Hz",
        means="The audio's own sample rate.",
    ),
    FeatureSpec(
        name="channels", across_channels="same", kind="int", means="Channels in the record's audio."
    ),
    FeatureSpec(
        name="codec",
        across_channels="same",
        kind="str",
        means="The track's codec, from the file header.",
    ),
    FeatureSpec(
        name="loudness_lufs",
        kind="float",
        across_channels="min",
        unit="LUFS",
        means="Integrated loudness (ITU-R BS.1770-4, gated); empty under 0.4 s or for silence.",
    ),
    FeatureSpec(
        name="peak_dbfs",
        kind="float",
        across_channels="max",
        unit="dBFS",
        means="Largest absolute sample; 0 is full scale, empty for digital silence.",
    ),
    FeatureSpec(
        name="clipping_ratio",
        kind="float",
        across_channels="max",
        means="Share of samples at full scale (magnitude >= 0.999): clipped audio.",
    ),
    FeatureSpec(
        name="speech_ratio",
        kind="float",
        means="Share of the audio the VAD calls speech; empty for empty audio.",
    ),
    FeatureSpec(name="speech_segments", kind="int", means="Number of speech spans the VAD found."),
    FeatureSpec(
        name="longest_gap_s",
        kind="float",
        unit="s",
        means="Longest stretch without speech, leading and trailing silence included.",
    ),
    FeatureSpec(
        name="music_prob",
        kind="float",
        means="Tagger's music score (pooled over windows as the tagger config says).",
    ),
    FeatureSpec(
        name="noise_prob",
        kind="float",
        means=(
            "Tagger's noise score; weak: the shipped taggers hear added noise with low "
            "confidence and miss about half of it (bench/tagger.md); prefer SNR."
        ),
    ),
    FeatureSpec(
        name="snr_db",
        kind="float",
        unit="dB",
        across_channels="min",
        means=(
            "Estimated SNR: power inside the VAD's speech over power outside it. Rough: "
            "speech power includes the noise under it, music in the pauses counts as noise; "
            "empty without speech or under 0.5 s of pause, 60 for digitally silent pauses."
        ),
    ),
)


class AudioPackConfig(PackConfig):
    """Settings of the `audio` pack; the VAD and tagger it uses are shared by all packs."""

    type: Literal["audio"] = "audio"


class AudioPack:
    """Computes the `audio` features of every channel of a record."""

    def __init__(self, config: AudioPackConfig) -> None:
        """Keep the config."""
        self.config = config

    @property
    def name(self) -> str:
        """Return the config's label."""
        return self.config.label

    @property
    def specs(self) -> Sequence[FeatureSpec]:
        """Return the features, in the order of a row's values."""
        return SPECS

    def compute(self, context: RecordContext) -> list[FeatureRow]:
        """Return one row per channel of the record's audio."""
        levels = context.levels()
        speech = context.speech()
        tags = context.tags()
        snr = context.snr()
        common: dict[str, FeatureValue] = {
            "duration_s": levels.duration_s,
            "sample_rate": levels.sample_rate,
            "channels": len(levels.channels),
            "codec": levels.codec,
        }
        rows = []
        for channel, channel_levels in enumerate(levels.channels):
            values = {
                **common,
                **_level_values(channel_levels),
                **speech_values(speech[channel], levels.duration_s),
                "music_prob": tags[channel].get("music"),
                "noise_prob": tags[channel].get("noise"),
                "snr_db": snr[channel],
            }
            rows.append(FeatureRow(context.record.id, channel, values))
        return rows


def _level_values(levels: ChannelLevels) -> dict[str, FeatureValue]:
    """Return a channel's level statistics under their feature names."""
    return {
        "loudness_lufs": levels.loudness_lufs,
        "peak_dbfs": levels.peak_dbfs,
        "clipping_ratio": levels.clipping_ratio,
    }


def speech_values(spans: Sequence[Span], duration: float) -> dict[str, FeatureValue]:
    """Return speech ratio, span count and longest gap of one channel's VAD spans.

    Spans are clipped to the audio first (`clip_spans`). The ratio of empty audio is
    None, not zero.
    """
    clipped = clip_spans(spans, duration)
    speech = sum(end - start for start, end in clipped)
    return {
        "speech_ratio": speech / duration if duration > 0 else None,
        "speech_segments": len(clipped),
        "longest_gap_s": longest_gap(clipped, duration),
    }


def clip_spans(spans: Sequence[Span], duration: float) -> list[Span]:
    """Return the spans cut to `[0, duration]`, dropping any left empty.

    A VAD pads its spans and may run a few milliseconds past either end of the audio;
    seconds of speech must not exceed seconds of audio.
    """
    clipped = [(max(0.0, start), min(duration, end)) for start, end in spans]
    return [(start, end) for start, end in clipped if end > start]


def longest_gap(spans: Sequence[Span], duration: float) -> float:
    """Return the longest stretch of `[0, duration]` no span covers.

    `spans` are sorted and do not overlap, as a VAD gives them. Without speech the
    whole audio is one gap.
    """
    edges = [0.0, *(edge for span in spans for edge in span), duration]
    return max(edges[i + 1] - edges[i] for i in range(0, len(edges), 2))


register_pack("audio", AudioPackConfig, AudioPack)
