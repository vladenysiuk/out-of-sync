"""In-memory speech and singing synthesizer with multi-voice real-time mixing."""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import threading
import wave
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock
from typing import TypeVar

import numpy as np
import onnxruntime
from piper.config import PiperConfig
from piper.download_voices import download_voice
from piper.voice import ESPEAK_DATA_DIR, PiperVoice
from scipy import signal

from voice_llm.markup import TAG_RE, parse_sing

BPM = 80
BASE_HZ = 220
VOICE = "Samantha"
WORKERS = 4
BEAT_SECONDS = 60 / BPM
SAMPLE_RATE = 44100

VOICE_MODELS: dict[str, str] = {
    "Samantha": "en_US-lessac-medium",
    "Daniel": "en_GB-alan-medium",
    "Moira": "en_GB-alba-medium",
}

SING_RE = re.compile(r"\[sing\](.*?)\[/sing\]", re.IGNORECASE | re.DOTALL)
NOTE_NAME = re.compile(r"([A-G])([#B]?)(\d+)$")
STEPS = {
    "C": 0,
    "C#": 1,
    "DB": 1,
    "D": 2,
    "D#": 3,
    "EB": 3,
    "E": 4,
    "F": 5,
    "F#": 6,
    "GB": 6,
    "G": 7,
    "G#": 8,
    "AB": 8,
    "A": 9,
    "A#": 10,
    "BB": 10,
    "B": 11,
}

Speaker = Callable[[str, float | None, float | None], None]
Clip = TypeVar("Clip")

_N_FFT = 1024
_HOP = 256
_WAVETABLE_SIZE = 4096

_VOICE_CACHE: dict[str, PiperVoice] = {}
_VOICE_LOCK = Lock()


def _build_cepstral_lifter(n_fft: int = _N_FFT, q_cut: int = 110, taper: int = 24) -> np.ndarray:
    lifter = np.zeros(n_fft, dtype=np.float32)
    lifter[0] = 1.0
    lifter[1 : q_cut - taper] = 1.0
    ramp = 0.5 * (1.0 + np.cos(np.pi * np.arange(taper, dtype=np.float32) / taper))
    lifter[q_cut - taper : q_cut] = ramp
    lifter[n_fft - q_cut + 1 : n_fft] = lifter[1:q_cut][::-1]
    return lifter


_CEPSTRAL_LIFTER = _build_cepstral_lifter()


@dataclass(frozen=True)
class Take:
    """One spoken line, or one sung syllable placed on a pitch."""

    text: str
    pitch: float | None
    seconds: float | None


def note_hz(name: str) -> float:
    """Return the frequency of a note name such as ``C4`` or ``Eb3``."""
    match = NOTE_NAME.fullmatch(name.upper())
    if not match:
        raise ValueError(f"unknown note {name}")
    letter, accidental, octave = match.group(1), match.group(2), int(match.group(3))
    midi = (octave + 1) * 12 + STEPS[letter + accidental]
    return 440.0 * (2 ** ((midi - 69) / 12))


def pitch_ratio(hz: float) -> float:
    return hz / BASE_HZ


def target_seconds(beats: float) -> float:
    if beats <= 0:
        raise ValueError(f"beats must be positive, got {beats}")
    return beats * BEAT_SECONDS


def spans(text: str) -> list[tuple[str, str]]:
    """Split markup into ``("speech", line)`` and ``("sing", body)`` spans."""
    pieces: list[tuple[str, str]] = []
    cursor = 0
    for match in SING_RE.finditer(text):
        spoken = _plain(text[cursor : match.start()])
        if spoken:
            pieces.append(("speech", spoken))
        body = match.group(1).strip()
        if body:
            pieces.append(("sing", body))
        cursor = match.end()
    tail = _plain(text[cursor:])
    if tail:
        pieces.append(("speech", tail))
    return pieces


def takes(text: str) -> list[Take]:
    """Plan each spoken line and each sung syllable."""
    planned: list[Take] = []
    for kind, body in spans(text):
        if kind == "speech":
            planned.append(Take(body, None, None))
            continue
        for syllable, note, beats in parse_sing(body):
            planned.append(Take(syllable, pitch_ratio(note_hz(note)), target_seconds(beats)))
    return planned


def perform(text: str, speaker: Speaker) -> None:
    """Hand each take to ``speaker`` as ``(text, pitch_ratio, seconds)``."""
    for take in takes(text):
        speaker(take.text, take.pitch, take.seconds)


def collect(
    items: list[Take],
    worker: Callable[[int, Take], Clip],
    workers: int = WORKERS,
) -> list[Clip]:
    """Run ``worker`` on each take and return the clips in take order."""
    if not items:
        return []
    results: list[Clip | None] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        futures = {pool.submit(worker, index, take): index for index, take in enumerate(items)}
        for future in as_completed(futures):
            index = futures[future]
            results[index] = future.result()
    return [clip for clip in results if clip is not None]


def progress_line(done: int, total: int) -> str:
    """The ``done/total`` counter shown while clips render."""
    return f"{done}/{total}"


def _show_progress(done: int, total: int) -> None:
    print(progress_line(done, total), file=sys.stderr, end="\r", flush=True)


def _voice_cache_dir() -> Path:
    override = os.environ.get("VOICE_LLM_VOICE_DIR")
    if override:
        folder = Path(override).expanduser()
    else:
        folder = Path.home() / ".cache" / "voice_llm" / "piper"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def resolve_voice_model(voice: str) -> str:
    """Map a friendly voice alias such as ``Samantha`` to a Piper model id or path."""
    return VOICE_MODELS.get(voice, voice)


def load_voice(voice: str = VOICE) -> PiperVoice:
    """Return a cached in-memory ``PiperVoice``, downloading its ONNX model once if needed."""
    model_spec = resolve_voice_model(voice)
    with _VOICE_LOCK:
        cached = _VOICE_CACHE.get(model_spec)
        if cached is not None:
            return cached

    direct = Path(model_spec).expanduser()
    if direct.is_file():
        model_path = direct
    else:
        cache_dir = _voice_cache_dir()
        model_path = cache_dir / f"{model_spec}.onnx"
        config_path = cache_dir / f"{model_spec}.onnx.json"
        if not model_path.is_file() or not config_path.is_file():
            download_voice(model_spec, cache_dir)

    with open(f"{model_path}.json", encoding="utf-8") as handle:
        config = PiperConfig.from_dict(json.load(handle))

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    loaded = PiperVoice(
        session=session,
        config=config,
        espeak_data_dir=Path(ESPEAK_DATA_DIR),
        download_dir=model_path.parent,
    )
    # Prime EspeakPhonemizer and ONNX execution arena once at load time.
    list(loaded.synthesize("hi"))

    with _VOICE_LOCK:
        existing = _VOICE_CACHE.get(model_spec)
        if existing is not None:
            return existing
        _VOICE_CACHE[model_spec] = loaded
        return loaded


def warmup_voices(voices: Iterable[str] = (VOICE,)) -> None:
    """Load and warm up every voice in ``voices`` in parallel."""
    unique = list(dict.fromkeys(voices))
    if not unique:
        return
    with ThreadPoolExecutor(max_workers=len(unique)) as pool:
        futures = [pool.submit(load_voice, name) for name in unique]
        for future in futures:
            future.result()


def _normalize_sing_text(text: str) -> str:
    cleaned = text.strip()
    if len(cleaned) >= 2 and cleaned.isalpha() and cleaned.isupper():
        return cleaned.lower()
    return cleaned


def _raw_tts(text: str, voice: str) -> tuple[np.ndarray, int]:
    piper_voice = load_voice(voice)
    chunks = list(piper_voice.synthesize(text))
    sr = piper_voice.config.sample_rate
    if not chunks:
        return np.zeros(0, dtype=np.float32), sr
    if len(chunks) == 1:
        return chunks[0].audio_float_array.astype(np.float32, copy=False), sr
    return np.concatenate([chunk.audio_float_array for chunk in chunks]).astype(np.float32), sr


def _resample(audio: np.ndarray, sr_in: int, sr_out: int = SAMPLE_RATE) -> np.ndarray:
    if audio.size == 0 or sr_in == sr_out:
        return audio.astype(np.float32, copy=False)
    divisor = math.gcd(sr_out, sr_in)
    return signal.resample_poly(audio, sr_out // divisor, sr_in // divisor).astype(np.float32)


def _trim_silence(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-5:
        return np.zeros(0, dtype=np.float32)
    win = max(1, int(0.010 * sample_rate))
    energy = np.convolve(audio * audio, np.full(win, 1.0 / win, dtype=np.float32), mode="same")
    active = np.flatnonzero(energy > (peak * 0.025) ** 2)
    if active.size == 0:
        return audio
    pad = int(0.014 * sample_rate)
    start = max(0, int(active[0]) - pad)
    end = min(audio.size, int(active[-1]) + pad)
    return audio[start:end]


def _glottal_excitation(n_samples: int, hz: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Synthesize a flat-spectrum bandlimited vocal pulse train at ``hz`` with subtle vibrato."""
    t = np.arange(n_samples, dtype=np.float32) / sample_rate
    scoop = -0.45 * np.exp(-t / 0.020)
    vib_gate = np.clip((t - 0.18) / 0.15, 0.0, 1.0)
    vibrato = 0.14 * vib_gate * np.sin(2.0 * np.pi * 5.5 * t)
    f0 = np.float32(hz) * np.power(np.float32(2.0), (scoop + vibrato) / np.float32(12.0))
    phase_norm = np.mod(np.cumsum(f0, dtype=np.float64) / sample_rate, 1.0).astype(np.float32)

    max_h = max(1, min(80, int((sample_rate * 0.45) / max(hz, 40.0))))
    ks = np.arange(1, max_h + 1, dtype=np.float64)
    schroeder_phase = -np.pi * ks * (ks - 1.0) / max_h
    spectrum = np.zeros(_WAVETABLE_SIZE // 2 + 1, dtype=np.complex128)
    spectrum[1 : max_h + 1] = np.exp(1j * schroeder_phase)

    cycle = np.fft.irfft(spectrum, n=_WAVETABLE_SIZE).astype(np.float32)
    cycle /= max(float(np.std(cycle)), 1e-6)
    cycle = np.append(cycle, cycle[0])

    pos = phase_norm * _WAVETABLE_SIZE
    idx = pos.astype(np.int32)
    frac = pos - idx
    return cycle[idx] * (1.0 - frac) + cycle[idx + 1] * frac


def _sing_note(raw_audio: np.ndarray, sr_in: int, hz: float, seconds: float) -> np.ndarray:
    """Lock ``raw_audio`` onto ``hz`` for ``seconds`` using cepstral formant vocoding."""
    n_out = max(256, int(round(seconds * SAMPLE_RATE)))
    trimmed = _trim_silence(raw_audio, sr_in)
    if trimmed.size == 0:
        return np.zeros(n_out, dtype=np.float32)

    speech = _resample(trimmed, sr_in, SAMPLE_RATE)
    freqs, _, stft_in = signal.stft(
        speech,
        fs=SAMPLE_RATE,
        nperseg=_N_FFT,
        noverlap=_N_FFT - _HOP,
        padded=True,
    )
    mag = np.abs(stft_in)
    log_mag = np.log(np.maximum(mag, 1e-6))
    cepstrum = np.fft.irfft(log_mag, n=_N_FFT, axis=0)
    envelope = np.exp(
        np.fft.rfft(cepstrum * _CEPSTRAL_LIFTER[:, None], n=_N_FFT, axis=0).real
    ).astype(np.float32)

    low_bins = (freqs >= 90.0) & (freqs <= 1800.0)
    high_bins = (freqs >= 2800.0) & (freqs <= 10000.0)
    e_low = np.sum(mag[low_bins] ** 2, axis=0) + 1e-9
    e_high = np.sum(mag[high_bins] ** 2, axis=0) + 1e-9
    voicing = np.clip((np.log10(e_low / e_high) + 0.3) / 1.5, 0.0, 1.0).astype(np.float32)

    harm = _glottal_excitation(n_out, hz, SAMPLE_RATE)
    seed = (int(round(hz * 100)) ^ (n_out << 3) ^ speech.size) & 0xFFFFFFFF
    noise = np.random.default_rng(seed).standard_normal(n_out, dtype=np.float32)

    _, _, z_harm = signal.stft(harm, fs=SAMPLE_RATE, nperseg=_N_FFT, noverlap=_N_FFT - _HOP, padded=True)
    _, _, z_noise = signal.stft(noise, fs=SAMPLE_RATE, nperseg=_N_FFT, noverlap=_N_FFT - _HOP, padded=True)
    t_out_len = z_harm.shape[1]
    t_in_len = envelope.shape[1]

    if t_in_len <= 1:
        env_w = np.repeat(envelope, t_out_len, axis=1)
        v_w = np.repeat(voicing, t_out_len)
    else:
        stretch = n_out / max(1, speech.size)
        weights = (0.15 + 0.85 * (voicing * voicing)) if stretch > 1.05 else np.ones_like(voicing)
        cum = np.concatenate(([0.0], np.cumsum(weights[:-1], dtype=np.float64)))
        if cum[-1] > 1e-6:
            cum = cum / cum[-1] * (t_in_len - 1)
        else:
            cum = np.linspace(0.0, t_in_len - 1, t_in_len)
        src_idx = np.interp(np.linspace(0.0, t_in_len - 1, t_out_len), cum, np.arange(t_in_len))
        i0 = np.floor(src_idx).astype(np.int32)
        i1 = np.minimum(i0 + 1, t_in_len - 1)
        frac = (src_idx - i0).astype(np.float32)
        env_w = envelope[:, i0] * (1.0 - frac) + envelope[:, i1] * frac
        v_w = voicing[i0] * (1.0 - frac) + voicing[i1] * frac

    # Sustain vowel support across held notes so long beats don't trail off like spoken endings.
    voiced_mask = v_w > 0.45
    if np.any(voiced_mask):
        frame_rms = np.sqrt(np.mean(env_w * env_w, axis=0) + 1e-9)
        target_rms = float(np.percentile(frame_rms[voiced_mask], 85))
        release = np.ones(t_out_len, dtype=np.float32)
        tail = max(1, int(0.12 * t_out_len))
        release[-tail:] = np.linspace(1.0, 0.35, tail, dtype=np.float32)
        floor_rms = 0.72 * target_rms * v_w * release
        boost = np.clip(np.maximum(frame_rms, floor_rms) / frame_rms, 1.0, 2.8)
        env_w = env_w * boost[None, :]

    h_scale = float(np.sqrt(np.mean(np.abs(z_harm) ** 2) + 1e-8))
    n_scale = float(np.sqrt(np.mean(np.abs(z_noise) ** 2) + 1e-8))
    v_row = v_w[None, :]
    noise_gain = np.sqrt(np.maximum(0.025, 1.0 - 0.96 * (v_row * v_row)))
    z_out = env_w * (v_row * (z_harm / h_scale) + noise_gain * (z_noise / n_scale))

    _, rendered = signal.istft(z_out, fs=SAMPLE_RATE, nperseg=_N_FFT, noverlap=_N_FFT - _HOP)
    out = rendered[:n_out].astype(np.float32, copy=True)
    if out.size < n_out:
        out = np.pad(out, (0, n_out - out.size))

    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out *= 0.82 / peak
    _apply_edges(out, attack_sec=0.006, release_sec=0.010)
    return out


def _apply_edges(samples: np.ndarray, *, attack_sec: float = 0.004, release_sec: float = 0.006) -> None:
    n = samples.size
    if n < 4:
        return
    fade_in = min(int(attack_sec * SAMPLE_RATE), n // 4)
    fade_out = min(int(release_sec * SAMPLE_RATE), n // 4)
    if fade_in > 1:
        samples[:fade_in] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_in, dtype=np.float32) / fade_in))
    if fade_out > 1:
        samples[-fade_out:] *= 0.5 * (
            1.0 + np.cos(np.pi * np.arange(fade_out, dtype=np.float32) / fade_out)
        )


def synthesize_samples(take: Take, voice: str = VOICE) -> np.ndarray:
    """Render one take in memory and return mono float32 PCM at ``SAMPLE_RATE``."""
    if take.pitch is None or take.seconds is None:
        raw, sr = _raw_tts(take.text, voice)
        spoken = _resample(raw, sr, SAMPLE_RATE).copy()
        peak = float(np.max(np.abs(spoken))) if spoken.size else 0.0
        if peak > 1e-6:
            spoken *= 0.82 / peak
        _apply_edges(spoken)
        return spoken

    hz = float(np.clip(take.pitch * BASE_HZ, 55.0, 1760.0))
    raw, sr = _raw_tts(_normalize_sing_text(take.text), voice)
    return _sing_note(raw, sr, hz, take.seconds)


def samples_to_wav(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Pack 1D float32 samples in ``[-1, 1]`` into mono 16-bit PCM WAV bytes."""
    pcm = np.clip(samples * 32767.0, -32767.0, 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return buf.getvalue()


def wav_to_samples(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode PCM WAV bytes into mono float32 samples and sample rate."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        raw = handle.readframes(handle.getnframes())
    if width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {width}")
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


def synthesize_take(take: Take, voice: str = VOICE) -> bytes:
    """Render one take with ``voice`` in memory and return a 44.1 kHz mono wav."""
    return samples_to_wav(synthesize_samples(take, voice), SAMPLE_RATE)


def render(text: str, voice: str = VOICE) -> bytes:
    """Synthesize ``text`` in memory and return a 44.1 kHz mono wav."""
    planned = takes(text)
    if not planned:
        raise ValueError("nothing to render")
    total = len(planned)
    load_voice(voice)

    finished = 0
    lock = Lock()
    _show_progress(0, total)

    def worker(_index: int, take: Take) -> np.ndarray:
        nonlocal finished
        clip = synthesize_samples(take, voice)
        with lock:
            finished += 1
            _show_progress(finished, total)
        return clip

    try:
        clips = collect(planned, worker)
        joined = np.concatenate(clips) if clips else np.zeros(0, dtype=np.float32)
        return samples_to_wav(joined, SAMPLE_RATE)
    finally:
        print(file=sys.stderr)


def play_samples(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Play mono or stereo float32 samples directly through CoreAudio / PortAudio."""
    if samples.size == 0:
        return
    import sounddevice as sd

    sd.play(samples, samplerate=sample_rate, blocking=True)


def play_wav(wav: bytes) -> None:
    """Decode wav bytes in memory and play directly without temp files or subprocesses."""
    samples, rate = wav_to_samples(wav)
    play_samples(samples, rate)


@dataclass
class _QueuedClip:
    samples: np.ndarray
    offset: int
    done: Event


class VoiceMixer:
    """Real-time stereo mixer supporting simultaneous gapless voice channels."""

    def __init__(
        self,
        channels: Sequence[str],
        *,
        sample_rate: int = SAMPLE_RATE,
        blocksize: int = 512,
        open_stream: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self._lock = Lock()
        self._queues: dict[str, deque[_QueuedClip]] = {}
        self._gains: dict[str, tuple[float, float]] = {}
        self._stream: object | None = None
        self._open_stream = open_stream

        names = list(dict.fromkeys(channels)) or [VOICE]
        count = len(names)
        for index, name in enumerate(names):
            pan = 0.0 if count == 1 else -0.45 + 0.90 * (index / (count - 1))
            self._register(name, pan)

    def _register(self, channel: str, pan: float = 0.0) -> None:
        clamped = max(-1.0, min(1.0, pan))
        angle = (clamped + 1.0) * (math.pi / 4.0)
        self._queues.setdefault(channel, deque())
        self._gains[channel] = (math.cos(angle), math.sin(angle))

    def start(self) -> None:
        if not self._open_stream or self._stream is not None:
            return
        import sounddevice as sd

        stream = sd.OutputStream(
            samplerate=self.sample_rate,
            channels=2,
            dtype="float32",
            blocksize=self.blocksize,
            callback=self._callback,
        )
        stream.start()
        self._stream = stream

    def close(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None:
            stream.stop()
            stream.close()
        with self._lock:
            for queue in self._queues.values():
                while queue:
                    queue.popleft().done.set()

    def __enter__(self) -> VoiceMixer:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def enqueue(self, channel: str, samples: np.ndarray) -> Event:
        """Queue mono float32 ``samples`` on ``channel`` and return an Event set when played."""
        done = Event()
        mono = np.asarray(samples, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            done.set()
            return done
        with self._lock:
            if channel not in self._queues:
                self._register(channel, 0.0)
            self._queues[channel].append(_QueuedClip(mono, 0, done))
        return done

    def enqueue_wav(self, channel: str, wav: bytes) -> Event:
        """Decode ``wav`` in memory and queue it onto ``channel``."""
        samples, rate = wav_to_samples(wav)
        if rate != self.sample_rate:
            samples = _resample(samples, rate, self.sample_rate)
        return self.enqueue(channel, samples)

    def mix_block(self, frames: int) -> np.ndarray:
        """Pull ``frames`` stereo samples across all active channels without gaps."""
        out = np.zeros((frames, 2), dtype=np.float32)
        completed: list[Event] = []
        active_voices = 0

        with self._lock:
            for channel, queue in self._queues.items():
                if not queue:
                    continue
                gain_l, gain_r = self._gains[channel]
                cursor = 0
                wrote_any = False
                while cursor < frames and queue:
                    clip = queue[0]
                    avail = clip.samples.size - clip.offset
                    step = min(frames - cursor, avail)
                    if step > 0:
                        segment = clip.samples[clip.offset : clip.offset + step]
                        out[cursor : cursor + step, 0] += segment * gain_l
                        out[cursor : cursor + step, 1] += segment * gain_r
                        clip.offset += step
                        cursor += step
                        wrote_any = True
                    if clip.offset >= clip.samples.size:
                        completed.append(queue.popleft().done)
                if wrote_any:
                    active_voices += 1

        if active_voices > 1:
            # Soft-limit simultaneous voices while preserving single-voice dynamics.
            np.tanh(out * 0.85, out=out)
        else:
            np.clip(out, -1.0, 1.0, out=out)

        for event in completed:
            event.set()
        return out

    def _callback(self, outdata: np.ndarray, frames: int, _time: object, _status: object) -> None:
        outdata[:] = self.mix_block(frames)


def _plain(text: str) -> str:
    return " ".join(TAG_RE.sub("", text).split())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render speech and sung syllables to a wav.")
    parser.add_argument("score", nargs="?", help="Markup file. Reads stdin when omitted.")
    parser.add_argument("-o", "--output", default="out.wav", type=Path)
    parser.add_argument("-v", "--voice", default=VOICE, help="Voice alias or Piper model name.")
    parser.add_argument("--play", action="store_true", help="Play the rendered audio.")
    args = parser.parse_args(argv)
    if args.score:
        text = Path(args.score).read_text()
    else:
        text = sys.stdin.read()
    wav = render(text, voice=args.voice)
    args.output.write_bytes(wav)
    if args.play:
        play_wav(wav)


if __name__ == "__main__":
    main()
