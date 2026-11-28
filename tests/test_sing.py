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
    samples_to_wav,
    spans,
    synthesize_samples,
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


def test_spans_keep_speech_around_the_sung_line():
    assert spans(SCORE) == [
        ("speech", "Hello."),
        ("sing", "hel(C4,1) lo(E4,1) world(G4,2)"),
        ("speech", "How are you?"),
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

    # Gapless stitching on a single channel across clip boundaries
    ev1 = mixer.enqueue("Bea", np.full(300, 0.4, dtype=np.float32))
    ev2 = mixer.enqueue("Bea", np.full(300, 0.4, dtype=np.float32))
    block = mixer.mix_block(512)
    assert ev1.is_set()
    assert not ev2.is_set()
    # Center-panned Bea has equal left/right gain and zero gap at sample 300
    assert np.allclose(block[:, 0], block[:, 1], atol=1e-6)
    assert np.all(block[:, 0] > 0.25)
    rest = mixer.mix_block(128)
    assert ev2.is_set()
    assert np.all(rest[:88, 0] > 0.25)
    assert np.allclose(rest[88:], 0.0)

    # Simultaneous 3 voices: stereo separation + soft limiting within [-1, 1]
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


def test_three_voices_synthesize_and_lock_pitch_in_memory():
    warmup_voices(["Samantha", "Daniel", "Moira"])
    notes = [
        ("Samantha", "la", "C4", 0.5),
        ("Daniel", "la", "E4", 0.5),
        ("Moira", "la", "G4", 0.5),
    ]
    for voice, text, note, beats in notes:
        hz = note_hz(note)
        dur = beats * BEAT_SECONDS
        take = Take(text, pitch_ratio(hz), dur)
        audio = synthesize_samples(take, voice=voice)
        assert audio.shape == (round(dur * SAMPLE_RATE),)
        mid = audio[audio.size // 4 : (3 * audio.size) // 4]
        corr = signal.correlate(mid, mid, mode="full")[mid.size - 1 :]
        lo, hi = int(SAMPLE_RATE / 600), int(SAMPLE_RATE / 100)
        est_hz = SAMPLE_RATE / (lo + int(np.argmax(corr[lo:hi])))
        assert est_hz == pytest.approx(hz, rel=0.03)
