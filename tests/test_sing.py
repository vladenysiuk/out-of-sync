from threading import Event, Lock

import numpy as np
import pytest
from scipy import signal

from voice_llm.sing import (
    BASE_HZ,
    BEAT_SECONDS,
    SAMPLE_RATE,
    Take,
    VoiceMixer,
    collect,
    note_hz,
    perform,
    pitch_ratio,
    progress_line,
    render,
    samples_to_wav,
    spans,
    synthesize_samples,
    takes,
    voice_base_hz,
    voice_folded_hz,
    warmup_voices,
    wav_to_samples,
)

SCORE = """[emotion=happy] Hello.
[sing]hel(C4,1) lo(E4,1) world(G4,2)[/sing]
How are you?"""


def test_note_hz_uses_equal_temperament():
    assert note_hz("A4") == pytest.approx(440.0)
    assert note_hz("C4") == pytest.approx(261.6256, rel=1e-4)
    assert note_hz("c#5") == note_hz("Db5")
    assert note_hz("BB3") == pytest.approx(note_hz("Bb3"))
    assert note_hz("Cb4") == pytest.approx(note_hz("B3"))
    assert note_hz("E#4") == pytest.approx(note_hz("F4"))
    assert note_hz("B♭3") == pytest.approx(note_hz("Bb3"))


def test_spans_keep_speech_around_the_sung_line():
    assert spans(SCORE) == [
        ("speech", "Hello."),
        ("sing", "hel(C4,1) lo(E4,1) world(G4,2)"),
        ("speech", "How are you?"),
    ]


def test_spans_and_takes_support_speech_rap_and_sing():
    mixed = "Listen up. [rap]Check the mic / Drop the beat[/rap] [sing]yeah(A3,1)[/sing]"
    assert spans(mixed) == [
        ("speech", "Listen up."),
        ("rap", "Check the mic / Drop the beat"),
        ("sing", "yeah(A3,1)"),
    ]
    planned = takes(mixed)
    assert [(t.text, t.style, t.pitch is not None) for t in planned] == [
        ("Listen up.", "speech", False),
        ("Check the mic", "rap", False),
        ("Drop the beat", "rap", False),
        ("yeah", "sing", True),
    ]


def test_sung_syllable_requests_pitch_ratio_and_duration():
    calls: list[tuple[str, float | None, float | None]] = []

    def speaker(text: str, pitch: float | None, seconds: float | None) -> None:
        calls.append((text, pitch, seconds))

    perform(SCORE, speaker)

    assert calls[0] == ("Hello.", None, None)
    assert calls[1] == ("hel", pytest.approx(note_hz("C4") / BASE_HZ), pytest.approx(BEAT_SECONDS))
    assert calls[2] == ("lo", pytest.approx(note_hz("E4") / BASE_HZ), pytest.approx(BEAT_SECONDS))
    assert calls[3] == ("world", pytest.approx(note_hz("G4") / BASE_HZ), pytest.approx(2 * BEAT_SECONDS))
    assert calls[4] == ("How are you?", None, None)


def test_takes_run_together_and_stay_in_order():
    started: list[int] = []
    lock = Lock()
    both_started = Event()

    def worker(index: int, take: Take):
        with lock:
            started.append(index)
            if len(started) == 2:
                both_started.set()
        assert both_started.wait(timeout=2)
        return take.text

    clips = collect(
        [Take("hel", 1.0, 0.5), Take("lo", 1.2, 0.5)],
        worker,
        workers=2,
    )
    assert clips == ["hel", "lo"]
    assert sorted(started) == [0, 1]


def test_progress_line_is_a_count():
    assert progress_line(0, 98) == "0/98"
    assert progress_line(2, 98) == "2/98"


def test_wav_roundtrip_stays_in_memory():
    src = 0.5 * np.sin(2.0 * np.pi * 440.0 * np.arange(4410, dtype=np.float32) / SAMPLE_RATE)
    wav = samples_to_wav(src, SAMPLE_RATE)
    assert wav[:4] == b"RIFF"
    decoded, rate = wav_to_samples(wav)
    assert rate == SAMPLE_RATE
    assert decoded.shape == src.shape
    assert np.max(np.abs(decoded - src)) < 1e-3


def test_voice_mixer_stitches_gaplessly_and_pans_three_simultaneous_voices():
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)

    ev1 = mixer.enqueue("Bea", np.full(300, 0.4, dtype=np.float32))
    ev2 = mixer.enqueue("Bea", np.full(300, 0.4, dtype=np.float32))
    block = mixer.mix_block(512)
    assert ev1.is_set()
    assert not ev2.is_set()
    assert np.allclose(block[:, 0], block[:, 1], atol=1e-6)
    assert np.all(block[:, 0] > 0.25)
    rest = mixer.mix_block(128)
    assert ev2.is_set()
    assert np.all(rest[:88, 0] > 0.25)
    assert np.allclose(rest[88:], 0.0)

    mixer.enqueue("Ada", np.full(256, 0.9, dtype=np.float32))
    ada_only = mixer.mix_block(256)
    assert np.mean(ada_only[:, 0]) > np.mean(ada_only[:, 1])

    mixer.enqueue("Cal", np.full(256, 0.9, dtype=np.float32))
    cal_only = mixer.mix_block(256)
    assert np.mean(cal_only[:, 1]) > np.mean(cal_only[:, 0])

    for name in ("Ada", "Bea", "Cal"):
        mixer.enqueue(name, np.full(256, 0.95, dtype=np.float32))
    trio = mixer.mix_block(256)
    assert np.max(np.abs(trio)) <= 1.0
    assert np.mean(np.abs(trio)) > 0.5

    # Enqueue with explicit source sample_rate resamples cleanly to mixer's active rate
    mixer_48k = VoiceMixer(["Ada"], sample_rate=48000, open_stream=False)
    mixer_48k.enqueue("Ada", np.full(4410, 0.4, dtype=np.float32), sample_rate=44100)
    assert mixer_48k.queued_seconds("Ada") == pytest.approx(0.10, abs=0.005)


def test_pause_holds_the_sample_and_resume_continues():
    mixer = VoiceMixer(["Ada"], sample_rate=1000, open_stream=False)
    samples = np.linspace(0.2, 0.8, 1000, dtype=np.float32)
    mixer.enqueue("Ada", samples)
    first = mixer.mix_block(100)
    clock = mixer.frame_clock
    queued = mixer.queued_seconds("Ada")
    mixer.pause()
    assert mixer.paused is True
    assert mixer.is_playing() is True
    held = mixer.mix_block(250)
    assert np.all(held == 0.0)
    assert mixer.frame_clock == clock
    assert mixer.queued_seconds("Ada") == pytest.approx(queued)
    mixer.resume()
    assert mixer.paused is False
    second = mixer.mix_block(100)
    assert mixer.frame_clock == clock + 100
    scale = first[0, 0] / samples[0]
    assert np.allclose(second[:, 0], samples[100:200] * scale, atol=1e-5)


def test_three_voices_fold_into_chest_register_and_render_rap_and_speech():
    warmup_voices(["Samantha", "Cori", "Moira", "Daniel"])

    # Treble chorus voices keep the A3..F4 singing range at exact 1:1 equal-temperament pitch
    for treble in ("Samantha", "Cori", "Moira"):
        assert voice_base_hz(treble) > 155.0
        for note in ("A3", "B3", "C4", "D4", "E4", "F4"):
            assert voice_folded_hz(note_hz(note), treble) == pytest.approx(note_hz(note), rel=1e-5)

    # Baritone Daniel folds treble notes by one exact octave into chest range (< 170 Hz) without detuning
    assert voice_base_hz("Daniel") < 135.0
    assert voice_folded_hz(note_hz("D4"), "Daniel") == pytest.approx(note_hz("D3"), rel=1e-5)
    assert voice_folded_hz(note_hz("E4"), "Daniel") == pytest.approx(note_hz("E3"), rel=1e-5)
    assert voice_folded_hz(note_hz("E4"), "Daniel") < 170.0
    assert voice_folded_hz(note_hz("C5"), "Samantha") == pytest.approx(note_hz("C4"), rel=1e-5)

    notes = [
        ("Samantha", "la", "C4", 1.0),
        ("Cori", "la", "D4", 1.0),
        ("Moira", "la", "E4", 1.0),
        ("Daniel", "la", "C4", 1.0),
    ]
    for voice, text, note, beats in notes:
        raw_hz = note_hz(note)
        expected_hz = voice_folded_hz(raw_hz, voice)
        dur = beats * BEAT_SECONDS
        take = Take(text, pitch_ratio(raw_hz), dur, style="sing")
        audio = synthesize_samples(take, voice=voice)
        assert audio.shape == (round(dur * SAMPLE_RATE),)
        mid = audio[audio.size // 4 : (3 * audio.size) // 4]
        corr = signal.correlate(mid, mid, mode="full")[mid.size - 1 :]
        lo, hi = int(SAMPLE_RATE / 450), int(SAMPLE_RATE / 65)
        est_hz = SAMPLE_RATE / (lo + int(np.argmax(corr[lo:hi])))
        assert est_hz == pytest.approx(expected_hz, rel=0.05)

    # Full mixed score (normal talk + rap + sing) renders cleanly in memory
    wav = render("Hey wait up. [rap]Check the calendar / Pick a date[/rap] [sing]now(C4,1)[/sing]")
    samples, sr = wav_to_samples(wav)
    assert sr == SAMPLE_RATE
    assert samples.size > SAMPLE_RATE


def test_speech_trims_dead_padding_and_sung_notes_hold_steady_pitch(monkeypatch: pytest.MonkeyPatch):
    warmup_voices(["Samantha", "Cori", "Moira", "Daniel"])

    # Short spoken clauses trim Piper's ~450ms dead tail so conversation flows briskly
    clause = synthesize_samples(Take("Fine,", None, None), voice="Moira")
    assert 0.15 < (clause.size / SAMPLE_RATE) < 0.55

    # Extreme score notes fold by exact octaves into each voice's singing register
    for voice in ("Samantha", "Cori", "Moira", "Daniel"):
        base = voice_base_hz(voice)
        for extreme in ("E2", "E3", "C4", "C5", "C6"):
            raw = note_hz(extreme)
            folded = voice_folded_hz(raw, voice)
            assert base * 0.76 <= folded <= base * 2.05
            octaves = np.log2(folded / raw)
            assert abs(octaves - round(octaves)) < 1e-6

    # Held CVC words sustain vowels smoothly without mid-note dropouts or vocal-fry pitch collapse
    cvc_cases = [
        ("Cori", "scone", "E4"),
        ("Samantha", "toast", "C4"),
        ("Moira", "seat", "D4"),
        ("Daniel", "closed", "C4"),
    ]
    lo, hi = int(SAMPLE_RATE / 450), int(SAMPLE_RATE / 65)
    for voice, word, note in cvc_cases:
        dur = 2.0 * BEAT_SECONDS
        target = voice_folded_hz(note_hz(note), voice)
        sung = synthesize_samples(
            Take(word, pitch_ratio(note_hz(note)), dur, style="sing"),
            voice=voice,
        )
        assert sung.shape == (round(dur * SAMPLE_RATE),)
        win = int(0.010 * SAMPLE_RATE)
        env = np.convolve(np.abs(sung), np.full(win, 1.0 / win, dtype=np.float32), mode="same")
        mid_env = env[int(0.18 * sung.size) : int(0.76 * sung.size)]
        assert float(np.mean(mid_env < 0.015)) < 0.02

        for frac_lo, frac_hi in ((0.22, 0.48), (0.52, 0.78)):
            seg = sung[int(frac_lo * sung.size) : int(frac_hi * sung.size)]
            corr = signal.correlate(seg, seg, mode="full")[seg.size - 1 :]
            seg_hz = SAMPLE_RATE / (lo + int(np.argmax(corr[lo:hi])))
            assert seg_hz == pytest.approx(target, rel=0.06)

    # Multi-syllable words ("coconuts") also hold musical pitch instead of dropping into speech fry
    poly = synthesize_samples(
        Take("coconuts", pitch_ratio(note_hz("C4")), 2.0 * BEAT_SECONDS, style="sing"),
        voice="Samantha",
    )
    for frac_lo, frac_hi in ((0.18, 0.45), (0.55, 0.82)):
        seg = poly[int(frac_lo * poly.size) : int(frac_hi * poly.size)]
        corr = signal.correlate(seg, seg, mode="full")[seg.size - 1 :]
        seg_hz = SAMPLE_RATE / (lo + int(np.argmax(corr[lo:hi])))
        assert seg_hz == pytest.approx(note_hz("C4"), rel=0.06)

    # Pure-NumPy PSOLA fallback also renders on pitch when native librubberband is absent
    monkeypatch.setattr("voice_llm.sing._rubberband_offline_stretch", lambda *a, **kw: None)
    fb = synthesize_samples(
        Take("row", pitch_ratio(note_hz("C4")), BEAT_SECONDS, style="sing"),
        voice="Cori",
    )
    mid_fb = fb[fb.size // 4 : (3 * fb.size) // 4]
    corr_fb = signal.correlate(mid_fb, mid_fb, mode="full")[mid_fb.size - 1 :]
    lo, hi = int(SAMPLE_RATE / 450), int(SAMPLE_RATE / 65)
    fb_hz = SAMPLE_RATE / (lo + int(np.argmax(corr_fb[lo:hi])))
    assert fb_hz == pytest.approx(note_hz("C4"), rel=0.06)


def test_cori_closed_stop_cvc_syllables_sustain_clean_harmonic_pitch():
    """Regression: Cori CVC words with stop/fricative edges ('back', 'Clap', 'shake', 'That') stay periodic and on-pitch."""
    warmup_voices(["Cori"])
    cases = [
        ("back", "C4", 1.0),
        ("Clap", "C4", 1.0),
        ("shake", "A3", 1.0),
        ("That", "Bb3", 1.0),
        ("two", "E4", 2.0),
    ]
    win = int(0.036 * SAMPLE_RATE)
    hop = int(0.012 * SAMPLE_RATE)
    hann = np.hanning(win).astype(np.float32)
    w_spec = np.fft.rfft(hann, n=2 * win)
    w_corr = np.maximum(np.fft.irfft(w_spec * np.conj(w_spec), n=2 * win)[:win], 1e-4)
    w_corr /= w_corr[0]

    for word, note, beats in cases:
        target_hz = note_hz(note)
        dur = beats * BEAT_SECONDS
        audio = synthesize_samples(
            Take(word, pitch_ratio(target_hz), dur, style="sing", ensemble=False),
            voice="Cori",
        )
        mid = audio[int(0.22 * audio.size) : int(0.78 * audio.size)]
        lo_lag = int(SAMPLE_RATE / (target_hz * 1.45))
        hi_lag = int(SAMPLE_RATE / (target_hz * 0.68))

        frame_cents: list[float] = []
        frame_corrs: list[float] = []
        for st in range(0, mid.size - win, hop):
            seg = mid[st : st + win]
            if float(np.sqrt(np.mean(seg * seg))) < 0.025:
                continue
            sp = np.fft.rfft(seg * hann, n=2 * win)
            corr = np.fft.irfft(sp * np.conj(sp), n=2 * win)[:win]
            norm_corr = (corr / (corr[0] + 1e-9)) / w_corr
            lag = lo_lag + int(np.argmax(norm_corr[lo_lag:hi_lag]))
            frame_corrs.append(float(norm_corr[lag]))
            frame_cents.append(1200.0 * np.log2((SAMPLE_RATE / lag) / target_hz))

        assert len(frame_corrs) >= 8
        assert float(np.mean(frame_corrs)) > 0.94
        assert abs(float(np.median(frame_cents))) < 25.0
        assert float(np.std(frame_cents)) < 25.0


