"""Tests for testsets.ops, on synthetic tones instead of speech."""

import numpy as np
import pytest

from testsets import ops
from testsets.ops import Clip

_RATE = 16000


def _tone(seconds: float = 1.0, hz: float = 440, level: float = 0.1) -> np.ndarray:
    """A sine tone standing in for speech."""
    t = np.arange(int(_RATE * seconds)) / _RATE
    return (level * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def _speech(seconds: float = 1.0) -> Clip:
    """A clip that is speech from start to end."""
    return Clip(_tone(seconds)[None, :], _RATE, [[(0.0, seconds)]])


def _rms(samples: np.ndarray) -> float:
    """Root mean square of samples."""
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def _peak_hz(samples: np.ndarray, rate: int) -> float:
    """The frequency with the most energy."""
    spectrum = np.abs(np.fft.rfft(samples))
    return float(np.fft.rfftfreq(samples.size, 1 / rate)[spectrum.argmax()])


@pytest.mark.parametrize("snr_db", [0.0, 10.0])
def test_mix_sets_the_snr_against_speech(snr_db: float) -> None:
    """The added background is `snr_db` below the speech, by RMS."""
    clip = _speech()
    background = ops.noise_floor(clip.frames, -20, np.random.default_rng(0))

    mixed = ops.mix(clip, background, snr_db)

    added = mixed.samples - clip.samples
    assert 20 * np.log10(_rms(clip.samples) / _rms(added)) == pytest.approx(snr_db, abs=0.01)


def test_mix_measures_speech_only_inside_speech_spans() -> None:
    """Padding first must not make the background louder than the SNR says."""
    rng = np.random.default_rng(0)
    padded = ops.pad(_speech(), ops.zeros(3 * _RATE), ops.zeros(0))
    background = ops.noise_floor(padded.frames, -20, rng)

    mixed = ops.mix(padded, background, 0.0)

    speech = padded.samples[:, 3 * _RATE :]
    added = (mixed.samples - padded.samples)[:, 3 * _RATE :]
    assert _rms(added) == pytest.approx(_rms(speech), rel=0.05)


def test_mix_scales_down_instead_of_clipping() -> None:
    """A loud mix is scaled as a whole, so the SNR survives and nothing clips."""
    clip = Clip(_tone(level=0.95)[None, :], _RATE, [[(0.0, 1.0)]])
    background = _tone(hz=1000, level=0.95)

    mixed = ops.mix(clip, background, 0.0)

    assert np.abs(mixed.samples).max() == pytest.approx(0.98, abs=1e-4)


def test_mix_needs_speech_and_a_background_of_the_same_length() -> None:
    """Mistakes in the builder fail loudly instead of producing a wrong SNR."""
    with pytest.raises(ValueError, match="needs speech"):
        ops.mix(Clip(_tone()[None, :], _RATE, [[]]), _tone(), 0.0)
    with pytest.raises(ValueError, match="frames"):
        ops.mix(_speech(), _tone(seconds=0.5), 0.0)
    with pytest.raises(ValueError, match="silent"):
        ops.mix(_speech(), ops.zeros(_RATE), 0.0)


def test_pad_shifts_speech_by_what_is_added_in_front() -> None:
    """Speech spans move by the length of `before`; `after` only lengthens the clip."""
    padded = ops.pad(_speech(), ops.zeros(_RATE // 2), ops.zeros(_RATE))

    assert padded.frames == int(2.5 * _RATE)
    assert padded.speech == [[(0.5, 1.5)]]


def test_generate_makes_a_clip_without_speech() -> None:
    """A generated clip has no speech spans: any transcript of it is a hallucination."""
    clip = ops.generate(ops.zeros(_RATE), _RATE)

    assert clip.speech == [[]] and clip.frames == _RATE


def test_excerpt_is_reproducible_and_loops_short_sources() -> None:
    """The same seed gives the same stretch; a short source is looped to fill."""
    source = _tone(seconds=0.25)

    first = ops.excerpt(source, _RATE, np.random.default_rng(3))
    second = ops.excerpt(source, _RATE, np.random.default_rng(3))

    assert first.shape == (_RATE,)
    assert np.array_equal(first, second)


def test_noise_floor_has_the_requested_level() -> None:
    """White noise at -60 dBFS has an RMS of 0.001."""
    noise = ops.noise_floor(10 * _RATE, -60, np.random.default_rng(0))

    assert _rms(noise) == pytest.approx(0.001, rel=0.01)


def test_draw_takes_fixed_values_and_ranges() -> None:
    """A number is used as is; a range is sampled within its bounds."""
    rng = np.random.default_rng(0)

    assert ops.draw(5.0, rng) == 5.0
    assert all(2 <= ops.draw((2.0, 3.0), rng) <= 3 for _ in range(100))


def test_resample_keeps_duration_and_speech() -> None:
    """Narrowband 8 kHz halves the frames; spans in seconds do not change."""
    clip = ops.resample(_speech(), 8000)

    assert clip.sample_rate == 8000 and clip.frames == 8000
    assert clip.speech == [[(0.0, 1.0)]]
    assert _peak_hz(clip.samples[0], 8000) == pytest.approx(440, abs=2)


def test_gain_changes_level_and_clips_at_full_scale() -> None:
    """-6 dB halves the amplitude; +20 dB clips instead of being scaled back."""
    clip = Clip(_tone(level=0.5)[None, :], _RATE, [[(0.0, 1.0)]])
    quieter = ops.gain(clip, -6.0206)
    louder = ops.gain(clip, 20.0)

    assert np.abs(quieter.samples).max() == pytest.approx(0.25, abs=1e-3)
    assert np.abs(louder.samples).max() == 1.0


@pytest.mark.parametrize(("name", "bitrate"), [("pcm_mulaw", None), ("opus", 12000)])
def test_codec_round_trip_keeps_length_rate_and_pitch(name: str, bitrate: int | None) -> None:
    """The codec changes the samples but not their length, rate or content."""
    clip = _speech()

    coded = ops.codec(clip, name, bitrate)

    assert coded.sample_rate == _RATE and coded.frames == clip.frames
    assert not np.array_equal(coded.samples, clip.samples)
    assert _peak_hz(coded.samples[0], _RATE) == pytest.approx(440, abs=2)


def test_unknown_codec_is_an_error() -> None:
    """Only the codecs the recipe allows are accepted."""
    with pytest.raises(ValueError, match="unknown codec 'mp3'"):
        ops.codec(_speech(), "mp3")


def test_join_plays_both_clips_and_shifts_the_second_speech() -> None:
    """The second clip's speech moves by the first clip plus the silence; the first stays."""
    first = Clip(_tone(seconds=1.0)[None, :], _RATE, [[(0.25, 0.75)]])
    second = Clip(_tone(seconds=0.5)[None, :], _RATE, [[(0.0, 0.5)]])

    joined = ops.join(first, ops.zeros(_RATE // 4), second)

    assert joined.seconds == 1.75
    assert joined.speech == [[(0.25, 0.75), (1.25, 1.75)]]


def test_join_refuses_clips_of_different_rates() -> None:
    """Joining 16 kHz and 8 kHz audio would play one of them at the wrong speed."""
    with pytest.raises(ValueError, match="16000 Hz and 8000 Hz"):
        ops.join(_speech(), ops.zeros(0), ops.resample(_speech(), 8000))


def test_bounds_of_fixed_values_and_ranges() -> None:
    """A fixed value is a range of one point."""
    assert ops.bounds(3.0) == (3.0, 3.0)
    assert ops.bounds((1.0, 2.0)) == (1.0, 2.0)


def _stereo(seconds: float = 1.0) -> Clip:
    """A stereo clip: 440 Hz on the left, 880 Hz on the right, speech throughout."""
    samples = np.stack([_tone(seconds, 440), _tone(seconds, 880)])
    return Clip(samples, _RATE, [[(0.0, seconds)]])


def test_a_clip_must_be_channels_by_frames() -> None:
    """Forgetting the channel axis fails at once instead of mixing up frames and channels."""
    with pytest.raises(ValueError, match=r"\(channels, frames\)"):
        Clip(_tone(), _RATE, [[]])


def test_stereo_keeps_its_channels_through_every_operation() -> None:
    """Mix, pad, resample, gain and both codec kinds keep the two channels apart."""
    clip = _stereo()
    background = ops.noise_floor(clip.frames, -30, np.random.default_rng(0))
    clip = ops.mix(clip, background, 20.0)
    clip = ops.pad(clip, ops.zeros(_RATE // 2), ops.zeros(0))

    for out, rate in [
        (ops.resample(clip, 8000), 8000),
        (ops.gain(clip, -6.0), _RATE),
        (ops.codec(clip, "pcm_mulaw"), _RATE),
        (ops.codec(clip, "opus", 32000), _RATE),
    ]:
        assert out.channels == 2 and out.speech == [[(0.5, 1.5)]]
        speech = out.samples[:, rate // 2 :]
        assert _peak_hz(speech[0], rate) == pytest.approx(440, abs=2)
        assert _peak_hz(speech[1], rate) == pytest.approx(880, abs=2)


def test_mix_puts_the_same_background_on_every_channel() -> None:
    """What is added is the same on both channels, at the SNR of both channels together."""
    clip = _stereo()
    background = ops.noise_floor(clip.frames, -20, np.random.default_rng(0))

    added = ops.mix(clip, background, 10.0).samples - clip.samples

    assert np.allclose(added[0], added[1])
    assert 20 * np.log10(_rms(clip.samples) / _rms(added)) == pytest.approx(10.0, abs=0.01)


def test_join_refuses_clips_of_different_channel_counts() -> None:
    """Joining mono to stereo would have to invent or drop a channel."""
    with pytest.raises(ValueError, match="1 and 2 channels"):
        ops.join(_speech(), ops.zeros(0), _stereo())


def test_generate_puts_the_fill_on_every_channel() -> None:
    """A generated stereo clip has the fill on both channels and no speech."""
    clip = ops.generate(ops.noise_floor(_RATE, -40, np.random.default_rng(0)), _RATE, 2)

    assert clip.channels == 2 and np.array_equal(clip.samples[0], clip.samples[1])


def test_split_cuts_windows_and_makes_speech_local() -> None:
    """2.5 s in 1 s windows: three pieces, the last shorter; spans cut to each window."""
    clip = Clip(_tone(2.5)[None, :], _RATE, [[(0.5, 1.75)]])

    pieces = ops.split(clip, 1.0)

    assert [piece.frames for piece in pieces] == [_RATE, _RATE, _RATE // 2]
    assert [piece.offset for piece in pieces] == [0.0, 1.0, 2.0]
    assert [piece.speech for piece in pieces] == [[[(0.5, 1.0)]], [[(0.0, 0.75)]], [[]]]
    assert np.array_equal(np.concatenate([p.samples for p in pieces], axis=1), clip.samples)


def test_split_with_overlap_repeats_the_end_of_each_window() -> None:
    """With 0.5 s overlap, 1 s windows start every 0.5 s and stop once one reaches the end."""
    pieces = ops.split(_speech(2.0), 1.0, overlap=0.5)

    assert [piece.offset for piece in pieces] == [0.0, 0.5, 1.0]
    assert pieces[-1].frames == _RATE


def test_split_of_a_piece_adds_up_the_offsets() -> None:
    """Splitting a piece again keeps offsets on the timeline of the very first clip."""
    (_, second) = ops.split(_speech(2.0), 1.0)

    assert [piece.offset for piece in ops.split(second, 0.5)] == [1.0, 1.5]


def test_split_refuses_a_window_that_never_advances() -> None:
    """An overlap as long as the window would cut the same piece forever."""
    with pytest.raises(ValueError, match="overlap < seconds"):
        ops.split(_speech(), 1.0, overlap=1.0)


def _call() -> Clip:
    """Two seconds of stereo: the left speaker talks first, the right one second, louder."""
    samples = np.zeros((2, 2 * _RATE), dtype=np.float32)
    samples[0, :_RATE] = _tone(level=0.05)
    samples[1, _RATE:] = _tone(level=0.4)
    return Clip(samples, _RATE, [[(0.0, 1.0)], [(1.0, 2.0)]])


def test_clip_speech_is_one_list_or_one_per_channel() -> None:
    """A stereo clip takes one whole-clip list or two; three lists fit nothing."""
    samples = np.zeros((2, _RATE), dtype=np.float32)
    assert not Clip(samples, _RATE, [[(0.0, 1.0)]]).per_channel
    assert Clip(samples, _RATE, [[], [(0.0, 1.0)]]).per_channel
    with pytest.raises(ValueError, match="one list or one per channel"):
        Clip(samples, _RATE, [[], [], []])


def test_mix_sets_the_snr_per_channel_against_its_own_speaker() -> None:
    """The quiet and the loud side of a call both get 10 dB against their own speech."""
    clip = _call()
    background = ops.noise_floor(clip.frames, -20, np.random.default_rng(0))
    added = ops.mix(clip, background, 10.0).samples - clip.samples
    left = 20 * np.log10(_rms(clip.samples[0, :_RATE]) / _rms(added[0]))
    right = 20 * np.log10(_rms(clip.samples[1, _RATE:]) / _rms(added[1]))
    assert left == pytest.approx(10.0, abs=0.01)
    assert right == pytest.approx(10.0, abs=0.01)


def test_pad_and_split_keep_speech_per_channel() -> None:
    """Shifting and cutting act on each channel's spans apart."""
    padded = ops.pad(_call(), ops.zeros(_RATE // 2), ops.zeros(0))
    assert padded.speech == [[(0.5, 1.5)], [(1.5, 2.5)]]
    first, second = ops.split(padded, 1.25)
    assert first.speech == [[(0.5, 1.25)], []]
    assert second.speech == [[(0.0, 0.25)], [(0.25, 1.25)]]


def test_join_spreads_a_whole_clip_truth_over_channels() -> None:
    """Joining a per-channel clip with a whole-clip one keeps speech per channel."""
    shared = Clip(np.zeros((2, _RATE), dtype=np.float32), _RATE, [[(0.0, 1.0)]])
    joined = ops.join(_call(), ops.zeros(0), shared)
    assert joined.speech == [[(0.0, 1.0), (2.0, 3.0)], [(1.0, 2.0), (2.0, 3.0)]]


def test_union_is_speech_on_any_channel() -> None:
    """Overlapping and touching spans of different channels become one."""
    assert ops.union([[(0.0, 1.0), (3.0, 4.0)], [(0.5, 2.0), (4.0, 5.0)]]) == [
        (0.0, 2.0),
        (3.0, 5.0),
    ]


def test_lay_places_turns_on_their_channels() -> None:
    """Each turn plays on its channel from its start; the other channel stays silent."""
    turn = _speech(0.5)
    laid = ops.lay([(0, 0.0, turn), (1, 0.25, turn)], 2, _RATE)
    assert laid.samples.shape == (2, int(0.75 * _RATE))
    assert laid.speech == [[(0.0, 0.5)], [(0.25, 0.75)]]
    assert not laid.samples[0, int(0.5 * _RATE) :].any()
    assert not laid.samples[1, : int(0.25 * _RATE)].any()


def test_lay_needs_mono_turns() -> None:
    """A stereo turn has no single channel to go on."""
    stereo = Clip(np.zeros((2, _RATE), dtype=np.float32), _RATE, [[]])
    with pytest.raises(ValueError, match="mono turns"):
        ops.lay([(0, 0.0, stereo)], 2, _RATE)


def test_bleed_leaks_each_channel_into_the_other_at_db() -> None:
    """The right channel gets the left speaker 20 dB down, and the truth is unchanged."""
    clip = _call()
    bled = ops.bleed(clip, -20.0)
    leaked = bled.samples[1, :_RATE] - clip.samples[1, :_RATE]
    assert 20 * np.log10(_rms(leaked) / _rms(clip.samples[0, :_RATE])) == pytest.approx(
        -20.0, abs=0.01
    )
    assert bled.speech == clip.speech


def test_bleed_leaves_mono_alone() -> None:
    """A mono clip has no other channel to leak from."""
    clip = _speech()
    assert ops.bleed(clip, -10.0) is clip


def test_insert_in_the_middle_moves_the_rest_and_records_the_switch() -> None:
    """2 s of French, 1 s of English at 1 s with 0.5 s silence on both sides."""
    french, english = _speech(2.0), _speech(1.0)

    mixed = ops.insert(french, english, at=1.0, gaps=(0.5, 0.5), language="en")

    assert mixed.seconds == pytest.approx(4.0)
    assert mixed.speech == [[(0.0, 1.0), (1.5, 2.5), (3.0, 4.0)]]
    assert mixed.inserts == ((1.5, 2.5, "en"),)


def test_insert_at_the_start_and_end_keeps_the_clip_on_one_side() -> None:
    """At 0 only the gap after the phrase is used; at the end only the one before."""
    clip = _speech(2.0)

    first = ops.insert(clip, _speech(1.0), at=0.0, gaps=(0.0, 0.5), language="en")
    last = ops.insert(clip, _speech(1.0), at=clip.seconds, gaps=(0.5, 0.0), language="en")

    assert first.speech == [[(0.0, 1.0), (1.5, 3.5)]] and first.inserts == ((0.0, 1.0, "en"),)
    assert last.speech == [[(0.0, 2.0), (2.5, 3.5)]] and last.inserts == ((2.5, 3.5, "en"),)


def test_insert_brings_the_phrase_to_the_speech_level() -> None:
    """A phrase ten times louder comes out as loud as the speech around it."""
    loud = Clip(_tone(1.0, level=1.0)[None, :], _RATE, [[(0.0, 1.0)]])

    mixed = ops.insert(_speech(1.0), loud, at=1.0, gaps=(0.0, 0.0), language="en")

    assert _rms(mixed.samples[0, _RATE:]) == pytest.approx(_rms(mixed.samples[0, :_RATE]), rel=1e-3)


def test_inserts_move_with_pad_and_are_cut_by_split() -> None:
    """Padding shifts the English stretch; a 2 s window keeps its own part of it."""
    mixed = ops.insert(_speech(2.0), _speech(1.0), at=1.0, gaps=(0.0, 0.0), language="en")

    padded = ops.pad(mixed, ops.zeros(_RATE), ops.zeros(0))
    pieces = ops.split(padded, 2.0)

    assert padded.inserts == ((2.0, 3.0, "en"),)
    assert [piece.inserts for piece in pieces] == [(), ((0.0, 1.0, "en"),)]


def test_insert_refuses_a_stereo_phrase_and_a_point_outside_the_clip() -> None:
    """The phrase is mono like a fill; `at` must fall inside the clip."""
    stereo = Clip(np.zeros((2, _RATE), dtype=np.float32), _RATE, [[(0.0, 1.0)]])

    with pytest.raises(ValueError, match="mono phrase"):
        ops.insert(_speech(), stereo, at=0.5, gaps=(0.0, 0.0), language="en")
    with pytest.raises(ValueError, match="outside"):
        ops.insert(_speech(), _speech(), at=2.0, gaps=(0.0, 0.0), language="en")


def test_pause_near_middle_takes_the_longest_gap_between_words() -> None:
    """Aligned words: the cut goes in the middle of the widest pause in the middle third."""
    clip = Clip(np.zeros((1, 9 * _RATE), dtype=np.float32), _RATE, [[(0, 3), (3.2, 4), (5, 9)]])

    assert ops.pause_near_middle(clip) == pytest.approx(4.5)


def test_pause_near_middle_finds_the_quiet_stretch_without_alignment() -> None:
    """One span for the whole phrase: the cut goes where the audio is quietest."""
    samples = _tone(3.0)
    samples[int(1.6 * _RATE) : int(1.8 * _RATE)] = 0.0
    clip = Clip(samples[None, :], _RATE, [[(0.0, 3.0)]])

    assert ops.pause_near_middle(clip) == pytest.approx(1.7, abs=0.06)
