import numpy as np
import pytest

from voice_llm.sing import (
    BEAT_SECONDS,
    SAMPLE_RATE,
    Take,
    VoiceMixer,
    note_hz,
    synthesize_aligned,
    takes,
    voice_folded_hz,
)
from voice_llm.transport import (
    SongTransport,
    build_clip_meta,
    plan_bar_takes,
    truncate_played_clips,
)


def test_rest_takes_render_exact_zero_samples_and_ensemble_harmony_keeps_octave():
    planned = takes("[sing bar=1]_(R,1) la(C4,1)[/sing]")
    assert planned[0].style == "rest"
    assert planned[1].style == "sing"

    rest_audio, rest_spans = synthesize_aligned(planned[0], voice="Samantha")
    assert rest_audio.shape == (round(BEAT_SECONDS * SAMPLE_RATE),)
    assert float(np.max(np.abs(rest_audio))) == 0.0
    assert len(rest_spans) == 1 and rest_spans[0].viseme == "rest"

    # Default voice_folded_hz still folds C5 -> C4 for solo Samantha
    assert voice_folded_hz(note_hz("C5"), "Samantha") == pytest.approx(note_hz("C4"), rel=1e-5)
    # Ensemble harmony mode keeps warm chest/mix notes (D3..F#4) at written octave
    for chest_note in ("D3", "F3", "A3", "C4", "E4", "F4"):
        assert voice_folded_hz(note_hz(chest_note), "Samantha", ensemble=True) == pytest.approx(
            note_hz(chest_note), rel=1e-5
        )
    # Shrill G4..C5 notes fold down an exact octave into G3..C4 to prevent sine-wave beeps
    for high_note, folded_note in (("G4", "G3"), ("A4", "A3"), ("B4", "B3"), ("C5", "C4")):
        assert voice_folded_hz(note_hz(high_note), "Cori", ensemble=True) == pytest.approx(
            note_hz(folded_note), rel=1e-5
        )

    # Whole-bar octave guard keeps melodic step G4 -> F4 intact as G3 -> F3 instead of jumping G3 -> F4
    high_bar = plan_bar_takes("Up(G4,1) above(G4,1) the(F4,1) world(F4,1)")
    assert high_bar[0][0].pitch > high_bar[2][0].pitch


def test_plan_bar_takes_eliminates_drift_and_pads_short_bars():
    # 3.5 beats -> auto-padded to 4.0 beats with 0.5-beat rest, exact bar sample sum
    bar_items = plan_bar_takes("save(C4,1) me(D4,0.5) a(E4,0.5) slice(F4,1.5)")
    assert [tok for _take, tok in bar_items] == [
        "save(C4,1)",
        "me(D4,0.5)",
        "a(E4,0.5)",
        "slice(F4,1.5)",
        "_(R,0.5)",
    ]
    total_samples = sum(round((take.seconds or 0.0) * SAMPLE_RATE) for take, _tok in bar_items)
    expected_bar_samples = round(4.0 * BEAT_SECONDS * SAMPLE_RATE)
    assert total_samples == expected_bar_samples


def test_voice_mixer_start_sample_aligns_three_voices_to_exact_frame():
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], sample_rate=48000, open_stream=False)
    transport = SongTransport(beat_seconds=0.5, beats_per_bar=4.0, pre_roll_sec=0.01)

    _, ada_start = transport.schedule_bar("Ada", 1, mixer_frame=mixer.frame_clock, sample_rate=48000)
    _, bea_start = transport.schedule_bar("Bea", 1, mixer_frame=mixer.frame_clock + 80, sample_rate=48000)
    _, cal_start = transport.schedule_bar("Cal", 1, mixer_frame=mixer.frame_clock + 160, sample_rate=48000)
    assert ada_start == bea_start == cal_start == 480

    for ch in ("Ada", "Bea", "Cal"):
        mixer.enqueue(ch, np.full(200, 0.5, dtype=np.float32), start_sample=ada_start)

    # First 480 samples inside a 600-sample block are completely silent, then all 3 start at frame 480!
    block = mixer.mix_block(600)
    assert np.allclose(block[:480], 0.0)
    assert np.all(np.abs(block[480:]) > 0.3)


def test_drop_channel_fades_only_target_channel_and_truncates_playhead_words():
    mixer = VoiceMixer(["Ada", "Bea"], sample_rate=1000, open_stream=False)
    take1 = Take("Honestly nobody told me", None, None, style="speech")
    take2 = Take("we were supposed to bring cake.", None, None, style="speech")
    meta1 = build_clip_meta(take1, 1.0)
    meta2 = build_clip_meta(take2, 1.0)

    ev1 = mixer.enqueue("Ada", np.full(1000, 0.6, dtype=np.float32), meta=meta1)
    ev2 = mixer.enqueue("Ada", np.full(1000, 0.6, dtype=np.float32), meta=meta2)
    bea_ev = mixer.enqueue("Bea", np.full(1000, 0.6, dtype=np.float32))

    # Play 500ms (half of Ada's first sentence)
    mixer.mix_block(500)
    assert not ev1.is_set()
    report = mixer.drop_channel("Ada", fade_ms=30.0)
    assert ev2.is_set()
    assert not bea_ev.is_set()
    assert len(report) == 2
    assert report[0][1] == pytest.approx(0.5)
    assert report[1][1] == pytest.approx(0.0)

    # Drain the 30ms anti-click fade on Ada; Bea keeps playing untouched
    fade_block = mixer.mix_block(50)
    assert ev1.is_set()
    assert not bea_ev.is_set()
    assert float(np.max(np.abs(fade_block))) > 0.1

    text, was_cut = truncate_played_clips(report)  # type: ignore[arg-type]
    assert was_cut is True
    assert text.startswith("Honestly")
    assert "cake" not in text
    assert text.endswith("—")
