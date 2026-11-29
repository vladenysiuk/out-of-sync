"""In-memory speech, rap, and singing synthesizer with multi-voice real-time mixing."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import io
import json
import math
import os
import re
import sys
import time
import wave
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, get_ident
from typing import TypeVar

import numpy as np
import onnxruntime
from piper.config import PiperConfig, SynthesisConfig
from piper.download_voices import download_voice
from piper.voice import ESPEAK_DATA_DIR, PiperVoice
from scipy import signal

from voice_llm.markup import TAG_RE, parse_rap, parse_sing

BPM = 108
RAP_BPM = 100
BASE_HZ = 220
VOICE = "Samantha"
WORKERS = 4
BEAT_SECONDS = 60 / BPM
RAP_BEAT_SECONDS = 60 / RAP_BPM
SAMPLE_RATE = 44100

VOICE_MODELS: dict[str, str] = {
    "Samantha": "en_US-lessac-high",
    "Cori": "en_GB-cori-high",
    "Daniel": "en_GB-alan-medium",
    "Moira": "en_GB-alba-medium",
}

BLOCK_RE = re.compile(r"\[(sing|rap)(?:\s+[^\]]*)?\](.*?)\[/\1\]", re.IGNORECASE | re.DOTALL)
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

_SPEECH_SYNTH_CONFIG = SynthesisConfig(length_scale=0.85, noise_scale=0.60, noise_w_scale=0.65)
_RAP_SYNTH_CONFIG = SynthesisConfig(length_scale=0.78, noise_scale=0.55, noise_w_scale=0.60)
_SING_SYNTH_CONFIG = SynthesisConfig(length_scale=1.08, noise_scale=0.42, noise_w_scale=0.38)
_UNSTRESSED_SING_WORDS = frozenset(
    {"a", "an", "the", "to", "of", "in", "on", "at", "for", "and", "or", "by", "as"}
)
_VOWEL_HEADS = frozenset("aɑæʌɒɐeɛəɜiɪoɔuʊyœø")
_OFFGLIDE_HEADS = frozenset("ɪʊ")
_STRESS_TOKENS = frozenset({"ˈ", "ˌ", "'"})
_LENGTH_TOKENS = frozenset({"ː", "ˑ"})
_VOICE_CACHE: dict[str, PiperVoice] = {}
_VOICE_BASE_HZ: dict[str, float] = {}
_VOICE_LOCK = Lock()
_RB_LOCK = Lock()
_RB_LIB: ctypes.CDLL | None = None
_RB_PROBED = False

_RB_OPT_OFFLINE = 0x00000000
_RB_OPT_THREADING_NEVER = 0x00010000
_RB_OPT_FORMANT_PRESERVED = 0x01000000
_RB_OPT_PITCH_HQ = 0x02000000
_RB_OPT_ENGINE_FINER = 0x20000000


@dataclass(frozen=True)
class Take:
    """One spoken line, one rapped bar/token, one sung syllable, or one rest."""

    text: str
    pitch: float | None
    seconds: float | None
    style: str = "speech"
    ensemble: bool = False


@dataclass(frozen=True)
class VisemeSpan:
    """One mouth shape on the finished clip's clock."""

    viseme: str
    start: float
    duration: float
    weight: float = 1.0


@dataclass(frozen=True)
class MouthPlan:
    """Phoneme spans that should move a mouth while one wav plays."""

    emotion: str | None
    pitch: float | None
    spans: tuple[VisemeSpan, ...]


_MIN_VISEME_SECONDS = 0.03


def fit_viseme_spans(
    alignments: Sequence[object],
    *,
    sample_rate: int,
    trim_start: int = 0,
    trim_end: int | None = None,
    stretched_seconds: float,
    total_seconds: float,
) -> list[VisemeSpan]:
    """Place phoneme alignments on a trimmed, time-stretched clip.

    ``alignments`` items are ``(phoneme, num_samples)`` or objects with those
    attributes, counted at ``sample_rate``. Samples before ``trim_start`` and
    after ``trim_end`` are dropped. The kept region is scaled to
    ``stretched_seconds``, and anything past ``total_seconds`` is clipped.
    """
    from voice_llm.faces import viseme_for_phoneme

    pairs: list[tuple[str, int]] = []
    for item in alignments:
        if isinstance(item, tuple):
            phoneme, count = item
        else:
            phoneme = item.phoneme
            count = item.num_samples
        pairs.append((str(phoneme), max(0, int(count))))
    aligned = sum(count for _phoneme, count in pairs)
    if trim_end is None:
        trim_end = aligned
    trim_start = max(0, trim_start)
    trim_end = max(trim_start, trim_end)
    content = trim_end - trim_start
    if content <= 0 or sample_rate <= 0 or stretched_seconds <= 0:
        return []
    scale = stretched_seconds / (content / sample_rate)
    cursor = 0
    pieces: list[tuple[str, float, float, float]] = []
    for phoneme, count in pairs:
        start_sample = cursor
        cursor += count
        mapped = viseme_for_phoneme(phoneme)
        if mapped is None:
            continue
        viseme, weight = mapped
        lo = max(start_sample, trim_start)
        hi = min(cursor, trim_end)
        if hi <= lo:
            continue
        start = (lo - trim_start) / sample_rate * scale
        end = (hi - trim_start) / sample_rate * scale
        if start >= total_seconds:
            continue
        end = min(end, total_seconds)
        if end <= start:
            continue
        pieces.append((viseme, start, end - start, weight))
    return _compact_viseme_spans(pieces)


def _compact_viseme_spans(
    pieces: Sequence[tuple[str, float, float, float]],
) -> list[VisemeSpan]:
    merged: list[VisemeSpan] = []
    for viseme, start, duration, weight in pieces:
        if duration < _MIN_VISEME_SECONDS and viseme != "mm":
            continue
        if merged:
            previous = merged[-1]
            gap = start - (previous.start + previous.duration)
            if previous.viseme == viseme and abs(previous.weight - weight) < 1e-6 and gap <= 0.02:
                merged[-1] = VisemeSpan(
                    viseme,
                    previous.start,
                    start + duration - previous.start,
                    weight,
                )
                continue
        merged.append(VisemeSpan(viseme, start, duration, weight))
    return merged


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
    """Split markup into ``("speech", line)``, ``("rap", body)``, and ``("sing", body)`` spans."""
    pieces: list[tuple[str, str]] = []
    cursor = 0
    for match in BLOCK_RE.finditer(text):
        spoken = _plain(text[cursor : match.start()])
        if spoken:
            pieces.append(("speech", spoken))
        kind = match.group(1).lower()
        body = match.group(2).strip()
        if body:
            pieces.append((kind, body))
        cursor = match.end()
    tail = _plain(text[cursor:])
    if tail:
        pieces.append(("speech", tail))
    return pieces


def takes(text: str) -> list[Take]:
    """Plan each spoken line, rapped bar, sung syllable, and rest."""
    planned: list[Take] = []
    for kind, body in spans(text):
        if kind == "speech":
            planned.append(Take(body, None, None))
            continue
        if kind == "rap":
            for bar, beats in parse_rap(body):
                dur = beats * RAP_BEAT_SECONDS if beats is not None else None
                planned.append(Take(bar, None, dur, style="rap"))
            continue
        for syllable, note, beats in parse_sing(body):
            if note == "R":
                planned.append(Take("_", None, target_seconds(beats), style="rest"))
            else:
                planned.append(
                    Take(syllable, pitch_ratio(note_hz(note)), target_seconds(beats), style="sing")
                )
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


def _first_peak_lag(norm_corr: np.ndarray, lo: int, hi: int) -> tuple[int, float]:
    """Pick the first strong autocorrelation peak (McLeod key-maximum rule) to avoid subharmonics."""
    sub = norm_corr[lo:hi]
    if sub.size == 0:
        return max(1, lo), 0.0
    if sub.size < 3:
        idx = lo + int(np.argmax(sub))
        return idx, float(norm_corr[idx])
    best_val = float(np.max(sub))
    thresh = max(0.50, 0.72 * best_val)
    peaks = (
        np.where((sub[1:-1] >= sub[:-2]) & (sub[1:-1] >= sub[2:]) & (sub[1:-1] >= thresh))[0] + 1
    )
    if peaks.size > 0:
        idx = lo + int(peaks[0])
        return idx, float(norm_corr[idx])
    idx = lo + int(np.argmax(sub))
    return idx, float(norm_corr[idx])


def _window_norm_autocorr(win: int) -> tuple[np.ndarray, np.ndarray]:
    hann = np.hanning(win).astype(np.float32)
    w_spec = np.fft.rfft(hann, n=2 * win)
    w_corr = np.maximum(np.fft.irfft(w_spec * np.conj(w_spec), n=2 * win)[:win], 1e-4)
    w_corr /= w_corr[0]
    return hann, w_corr


def _estimate_median_f0(audio: np.ndarray, sample_rate: int) -> float:
    win = int(0.036 * sample_rate)
    hop = int(0.010 * sample_rate)
    if audio.size < win:
        return 175.0
    sos = signal.butter(4, min(480.0, 0.45 * sample_rate) / (0.5 * sample_rate), btype="low", output="sos")
    lp = signal.sosfiltfilt(sos, audio).astype(np.float32) if audio.size > 32 else audio
    hann, w_corr = _window_norm_autocorr(win)
    lo = max(1, int(sample_rate / 360.0))
    hi = min(win - 2, int(sample_rate / 72.0))
    peak_rms = float(np.sqrt(np.mean(lp * lp) + 1e-9))
    estimates: list[float] = []
    for start in range(0, lp.size - win, hop):
        seg = lp[start : start + win]
        if float(np.sqrt(np.mean(seg * seg))) < peak_rms * 0.16:
            continue
        spec = np.fft.rfft(seg * hann, n=2 * win)
        corr = np.fft.irfft(spec * np.conj(spec), n=2 * win)[:win]
        if corr[0] <= 1e-9:
            continue
        norm_corr = (corr / corr[0]) / w_corr
        lag, strength = _first_peak_lag(norm_corr, lo, hi)
        if strength >= 0.55:
            estimates.append(sample_rate / lag)
    return float(np.median(estimates)) if estimates else 175.0


def _ensure_voice_downloaded(model_spec: str, cache_dir: Path) -> None:
    """Download ``model_spec`` into ``cache_dir`` atomically if missing or empty."""
    model_path = cache_dir / f"{model_spec}.onnx"
    config_path = cache_dir / f"{model_spec}.onnx.json"
    if (
        model_path.is_file()
        and model_path.stat().st_size > 0
        and config_path.is_file()
        and config_path.stat().st_size > 0
    ):
        return
    match = re.match(
        r"^(?P<lang_family>[^-]+)_(?P<lang_region>[^-]+)-(?P<voice_name>[^-]+)-(?P<voice_quality>.+)$",
        model_spec,
    )
    if match is not None:
        try:
            import shutil
            from huggingface_hub import hf_hub_download

            parts = match.groupdict()
            lang_code = f"{parts['lang_family']}_{parts['lang_region']}"
            subpath = (
                f"{parts['lang_family']}/{lang_code}/{parts['voice_name']}/{parts['voice_quality']}"
            )
            tag = f"{os.getpid()}.{get_ident()}"
            for ext, dst in ((".onnx", model_path), (".onnx.json", config_path)):
                if dst.is_file() and dst.stat().st_size > 0:
                    continue
                src = hf_hub_download("rhasspy/piper-voices", f"{subpath}/{model_spec}{ext}")
                tmp = dst.with_name(f"{dst.name}.{tag}.tmp")
                try:
                    shutil.copyfile(src, tmp)
                    tmp.replace(dst)
                finally:
                    tmp.unlink(missing_ok=True)
            return
        except Exception:
            pass
    download_voice(model_spec, cache_dir)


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
        _ensure_voice_downloaded(model_spec, cache_dir)

    with open(f"{model_path}.json", encoding="utf-8") as handle:
        config = PiperConfig.from_dict(json.load(handle))

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    model_or_path: str | bytes = str(model_path)
    try:
        import onnx
        from piper.patch_voice_with_alignment import add_alignment_output

        patched = onnx.load(str(model_path))
        add_alignment_output(patched)
        model_or_path = patched.SerializeToString()
    except (ImportError, ValueError):
        model_or_path = str(model_path)
    session = onnxruntime.InferenceSession(
        model_or_path,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    loaded = PiperVoice(
        session=session,
        config=config,
        espeak_data_dir=Path(ESPEAK_DATA_DIR),
        download_dir=model_path.parent,
    )
    # Prime EspeakPhonemizer + ONNX arena and deterministically calibrate the speaker's chest F0.
    cal_cfg = SynthesisConfig(length_scale=1.0, noise_scale=0.40, noise_w_scale=0.0)
    warmup_chunks = list(
        loaded.synthesize("Hello there my friend, good to see you.", syn_config=cal_cfg)
    )
    warmup_audio = (
        np.concatenate([chunk.audio_float_array for chunk in warmup_chunks])
        if warmup_chunks
        else np.zeros(0, dtype=np.float32)
    )
    base_f0 = _estimate_median_f0(warmup_audio, config.sample_rate)

    with _VOICE_LOCK:
        existing = _VOICE_CACHE.get(model_spec)
        if existing is not None:
            return existing
        _VOICE_CACHE[model_spec] = loaded
        _VOICE_BASE_HZ[model_spec] = base_f0
        return loaded


def voice_base_hz(voice: str = VOICE) -> float:
    """Return the calibrated natural speaking F0 (in Hz) of ``voice``."""
    load_voice(voice)
    model_spec = resolve_voice_model(voice)
    return _VOICE_BASE_HZ.get(model_spec, 175.0)


def voice_folded_hz(hz: float, voice: str = VOICE, *, ensemble: bool = False) -> float:
    """Fold ``hz`` by octaves into ``voice``'s natural singing register without detuning.

    When ``ensemble`` is True, treble voices keep notes across the shared harmony
    span (``G3``..``C5``) at written octave so multi-part chords do not invert.
    """
    base = voice_base_hz(voice)
    folded = float(np.clip(hz, 45.0, 1760.0))
    if ensemble and base >= 150.0:
        low = max(60.0, min(base * 0.77, 190.0))
        high = min(880.0, max(base * 2.04, 530.0))
    else:
        low = max(60.0, base * 0.77)
        high = min(880.0, base * 2.04)
    while folded > high and folded * 0.5 >= 55.0:
        folded *= 0.5
    while folded < low and folded * 2.0 <= 880.0:
        folded *= 2.0
    return folded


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
    if cleaned.lower() != "i" and any(ch.isalpha() for ch in cleaned):
        return cleaned.lower()
    return cleaned


def _raw_tts(
    text: str,
    voice: str,
    syn_config: SynthesisConfig | None = None,
) -> tuple[np.ndarray, int, list[object]]:
    piper_voice = load_voice(voice)
    chunks = list(piper_voice.synthesize(text, syn_config=syn_config, include_alignments=True))
    sr = piper_voice.config.sample_rate
    if not chunks:
        return np.zeros(0, dtype=np.float32), sr, []
    alignments: list[object] = []
    complete = True
    for chunk in chunks:
        if not chunk.phoneme_alignments:
            complete = False
            break
        alignments.extend(chunk.phoneme_alignments)
    if not complete:
        alignments = []
    audio = (
        chunks[0].audio_float_array.astype(np.float32, copy=False)
        if len(chunks) == 1
        else np.concatenate([chunk.audio_float_array for chunk in chunks]).astype(np.float32)
    )
    return audio, sr, alignments


def _resample(audio: np.ndarray, sr_in: int, sr_out: int = SAMPLE_RATE) -> np.ndarray:
    if audio.size == 0 or sr_in == sr_out:
        return audio.astype(np.float32, copy=False)
    divisor = math.gcd(sr_out, sr_in)
    return signal.resample_poly(audio, sr_out // divisor, sr_in // divisor).astype(np.float32)


def _active_bounds(audio: np.ndarray, sample_rate: int, *, pad_sec: float = 0.014) -> tuple[int, int]:
    """Sample range kept by silence trimming, including the edge pad."""
    if audio.size == 0:
        return 0, 0
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-5:
        return 0, 0
    win = max(1, int(0.010 * sample_rate))
    energy = np.convolve(audio * audio, np.full(win, 1.0 / win, dtype=np.float32), mode="same")
    active = np.flatnonzero(energy > (peak * 0.025) ** 2)
    if active.size == 0:
        return 0, audio.size
    pad = int(pad_sec * sample_rate)
    start = max(0, int(active[0]) - pad)
    end = min(audio.size, int(active[-1]) + pad)
    return start, end


def _trim_silence(audio: np.ndarray, sample_rate: int, *, pad_sec: float = 0.014) -> np.ndarray:
    start, end = _active_bounds(audio, sample_rate, pad_sec=pad_sec)
    if end <= start:
        return np.zeros(0, dtype=np.float32)
    return audio[start:end]


def _spans_for_render(
    alignments: Sequence[object],
    sample_rate: int,
    *,
    trim_start: int,
    trim_end: int,
    stretched_seconds: float,
    total_seconds: float,
) -> list[VisemeSpan]:
    if not alignments or total_seconds <= 0:
        return []
    return fit_viseme_spans(
        alignments,
        sample_rate=sample_rate,
        trim_start=trim_start,
        trim_end=trim_end,
        stretched_seconds=stretched_seconds,
        total_seconds=total_seconds,
    )


def _load_rubberband() -> ctypes.CDLL | None:
    """Load native ``librubberband`` once for studio-grade R3 Finer in-memory pitch/time DSP."""
    global _RB_LIB, _RB_PROBED
    if _RB_PROBED:
        return _RB_LIB
    with _RB_LOCK:
        if _RB_PROBED:
            return _RB_LIB
        candidates: list[str] = []
        env_path = os.environ.get("VOICE_LLM_RUBBERBAND_LIB")
        if env_path:
            candidates.append(env_path)
        candidates.extend(
            [
                "/opt/homebrew/lib/librubberband.dylib",
                "/usr/local/lib/librubberband.dylib",
                "librubberband.2.dylib",
                "librubberband.so.2",
            ]
        )
        found = ctypes.util.find_library("rubberband")
        if found:
            candidates.append(found)
        for path in candidates:
            try:
                lib = ctypes.CDLL(path)
                lib.rubberband_new.argtypes = [
                    ctypes.c_uint,
                    ctypes.c_uint,
                    ctypes.c_int,
                    ctypes.c_double,
                    ctypes.c_double,
                ]
                lib.rubberband_new.restype = ctypes.c_void_p
                lib.rubberband_delete.argtypes = [ctypes.c_void_p]
                lib.rubberband_set_expected_input_duration.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_uint,
                ]
                lib.rubberband_study.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_uint,
                    ctypes.c_int,
                ]
                lib.rubberband_process.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_uint,
                    ctypes.c_int,
                ]
                lib.rubberband_available.argtypes = [ctypes.c_void_p]
                lib.rubberband_available.restype = ctypes.c_int
                lib.rubberband_retrieve.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
                    ctypes.c_uint,
                ]
                lib.rubberband_retrieve.restype = ctypes.c_uint
                _RB_LIB = lib
                break
            except OSError:
                continue
        _RB_PROBED = True
        return _RB_LIB


def _rubberband_offline_stretch(
    audio: np.ndarray,
    sample_rate: int,
    n_out: int,
    pitch_scale: float,
) -> np.ndarray | None:
    """Two-pass offline Rubber Band R3 Finer stretch + formant-preserving pitch shift in memory."""
    rb_lib = _load_rubberband()
    if rb_lib is None:
        return None
    n_in = audio.size
    if n_in < 32 or n_out < 32:
        return np.zeros(max(1, n_out), dtype=np.float32)

    time_ratio = float(np.clip(n_out / n_in, 0.15, 8.0))
    clamped_pitch = float(np.clip(pitch_scale, 0.4, 2.8))
    opts = (
        _RB_OPT_OFFLINE
        | _RB_OPT_THREADING_NEVER
        | _RB_OPT_ENGINE_FINER
        | _RB_OPT_FORMANT_PRESERVED
        | _RB_OPT_PITCH_HQ
    )
    state = rb_lib.rubberband_new(sample_rate, 1, opts, time_ratio, clamped_pitch)
    if not state:
        return None
    try:
        rb_lib.rubberband_set_expected_input_duration(state, n_in)
        src = np.ascontiguousarray(audio, dtype=np.float32)
        p_all = src.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        rb_lib.rubberband_study(state, ctypes.pointer(p_all), n_in, 1)

        out_chunks: list[np.ndarray] = []
        recv_buf = np.zeros(8192, dtype=np.float32)
        p_recv = recv_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        ch_recv = ctypes.pointer(p_recv)

        block = 2048
        pos = 0
        while pos < n_in:
            end = min(n_in, pos + block)
            chunk = np.ascontiguousarray(src[pos:end], dtype=np.float32)
            p_in = chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            rb_lib.rubberband_process(
                state,
                ctypes.pointer(p_in),
                chunk.size,
                1 if end >= n_in else 0,
            )
            pos = end
            while True:
                avail = rb_lib.rubberband_available(state)
                if avail <= 0:
                    break
                got = rb_lib.rubberband_retrieve(state, ch_recv, min(avail, recv_buf.size))
                if got == 0:
                    break
                out_chunks.append(recv_buf[:got].copy())
    finally:
        rb_lib.rubberband_delete(state)

    y = np.concatenate(out_chunks) if out_chunks else np.zeros(0, dtype=np.float32)
    if y.size > n_out:
        return y[:n_out]
    if y.size < n_out:
        return np.pad(y, (0, n_out - y.size))
    return y


def _pitch_marks(
    audio: np.ndarray,
    sample_rate: int,
    fallback_f0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Locate low-pass glottal epochs with window-normalized F0 tracking."""
    hop = max(1, int(0.008 * sample_rate))
    win = max(64, int(0.036 * sample_rate))
    sos = signal.butter(
        4,
        min(580.0, 0.45 * sample_rate) / (0.5 * sample_rate),
        btype="low",
        output="sos",
    )
    lp = signal.sosfiltfilt(sos, audio).astype(np.float32) if audio.size > 32 else audio

    n_frames = max(1, (lp.size - win) // hop + 1)
    f0_frames = np.zeros(n_frames, dtype=np.float32)
    voiced = np.zeros(n_frames, dtype=bool)
    lo = max(1, int(sample_rate / max(fallback_f0 * 2.25, 280.0)))
    hi = min(win - 2, int(sample_rate / max(fallback_f0 * 0.56, 65.0)))
    hann, w_corr = _window_norm_autocorr(win)
    peak_rms = float(np.sqrt(np.mean(lp * lp) + 1e-9))

    for idx in range(n_frames):
        seg = lp[idx * hop : idx * hop + win]
        if seg.size < win:
            seg = np.pad(seg, (0, win - seg.size))
        if float(np.sqrt(np.mean(seg * seg))) < peak_rms * 0.12:
            continue
        spec = np.fft.rfft(seg * hann, n=2 * win)
        corr = np.fft.irfft(spec * np.conj(spec), n=2 * win)[:win]
        if corr[0] <= 1e-9:
            continue
        norm_corr = (corr / corr[0]) / w_corr
        lag, strength = _first_peak_lag(norm_corr, lo, hi)
        if strength >= 0.50:
            voiced[idx] = True
            f0_frames[idx] = sample_rate / lag

    v_indices = np.flatnonzero(voiced)
    if v_indices.size >= 3:
        raw_v = f0_frames[v_indices]
        smoothed_v = signal.medfilt(raw_v, kernel_size=3).astype(np.float32)
        f0_frames[v_indices] = smoothed_v

    med_f0 = float(np.median(f0_frames[voiced])) if np.any(voiced) else fallback_f0
    marks: list[int] = []
    mark_v: list[bool] = []
    mark_f0: list[float] = []

    pos = max(8, int(sample_rate / med_f0) // 2)
    while pos < audio.size:
        frame_idx = min(n_frames - 1, max(0, (pos - win // 2) // hop))
        is_voiced = bool(voiced[frame_idx])
        local_f0 = float(f0_frames[frame_idx]) if is_voiced else med_f0
        period = max(20, int(round(sample_rate / local_f0)))
        if is_voiced:
            s_lo = max(0, pos - int(0.35 * period))
            s_hi = min(lp.size, pos + int(0.45 * period))
            if s_hi > s_lo:
                snapped = s_lo + int(np.argmax(lp[s_lo:s_hi]))
                if not marks or snapped > marks[-1] + period // 2:
                    pos = snapped
        marks.append(pos)
        mark_v.append(is_voiced)
        mark_f0.append(local_f0)
        pos += period

    return (
        np.asarray(marks, dtype=np.int32),
        np.asarray(mark_v, dtype=bool),
        np.asarray(mark_f0, dtype=np.float32),
        med_f0,
    )


def _psola_transform(
    audio: np.ndarray,
    sample_rate: int,
    *,
    target_seconds_val: float,
    target_hz: float | None,
    fallback_f0: float,
) -> np.ndarray:
    """Pure-NumPy fallback TD-PSOLA when native ``librubberband`` is unavailable."""
    n_out = max(256, int(round(target_seconds_val * sample_rate)))
    if audio.size < 64:
        return np.zeros(n_out, dtype=np.float32)

    marks, is_voiced, local_f0, med_f0 = _pitch_marks(audio, sample_rate, fallback_f0)
    if marks.size < 3:
        return _resample(audio, audio.size, n_out)

    out = np.zeros(n_out, dtype=np.float32)
    weight_sum = np.zeros(n_out, dtype=np.float32)

    seg_lens = np.diff(np.concatenate(([0], marks, [audio.size]))).astype(np.float64)
    seg_voiced = np.concatenate(([False], is_voiced)).astype(np.float64)
    stretch = n_out / max(1, audio.size)
    if stretch > 1.05:
        elasticity = np.where(seg_voiced > 0.5, stretch, min(1.15, stretch))
    else:
        elasticity = np.full_like(seg_lens, stretch)

    out_seg_lens = seg_lens * elasticity
    out_seg_lens *= n_out / max(float(np.sum(out_seg_lens)), 1e-6)
    src_knots = np.concatenate(([0.0], np.cumsum(seg_lens)))
    dst_knots = np.concatenate(([0.0], np.cumsum(out_seg_lens)))

    out_pos = float(marks[0]) * (dst_knots[1] / max(src_knots[1], 1.0))
    while out_pos < n_out - 8:
        src_pos = float(np.interp(out_pos, dst_knots, src_knots))
        k = int(np.argmin(np.abs(marks - src_pos)))
        center = int(marks[k])
        voiced_mark = bool(is_voiced[k])

        default_p = int(round(sample_rate / med_f0))
        p_left = center - (int(marks[k - 1]) if k > 0 else max(0, center - default_p))
        p_right = (int(marks[k + 1]) if k + 1 < marks.size else min(audio.size, center + default_p)) - center
        p_ana = max(20, int(round(0.5 * (p_left + p_right))))

        if voiced_mark and target_hz is not None:
            micro = (float(local_f0[k]) / max(med_f0, 50.0)) ** 0.08
            inst_hz = target_hz * micro
            p_syn = max(20, int(round(sample_rate / inst_hz)))
        else:
            p_syn = p_ana

        # Expand grain half-width to cover p_syn when pitching down so vowels never get energy holes.
        half = max(p_ana, p_syn) if voiced_mark else p_ana
        s0 = center - half
        d0 = int(round(out_pos)) - half
        v_lo = max(0, -s0, -d0)
        v_hi = min(2 * half, audio.size - s0, n_out - d0)
        if v_hi > v_lo:
            win = np.hanning(2 * half).astype(np.float32)[v_lo:v_hi]
            grain = audio[s0 + v_lo : s0 + v_hi] * win
            out[d0 + v_lo : d0 + v_hi] += grain
            weight_sum[d0 + v_lo : d0 + v_hi] += win

        out_pos += p_syn

    mask = weight_sum > 1e-3
    out[mask] /= np.maximum(weight_sum[mask], 0.35)
    return out


def _stretch_segment(
    audio: np.ndarray,
    sample_rate: int,
    n_out: int,
    *,
    pitch_scale: float,
    target_hz: float | None,
    fallback_f0: float,
) -> np.ndarray:
    rb = _rubberband_offline_stretch(audio, sample_rate, n_out, pitch_scale)
    if rb is not None:
        return rb
    return _psola_transform(
        audio,
        sample_rate,
        target_seconds_val=n_out / sample_rate,
        target_hz=target_hz,
        fallback_f0=fallback_f0,
    )


def _alignment_pairs(alignments: Sequence[object]) -> list[tuple[str, int]]:
    pairs: list[tuple[str, int]] = []
    for item in alignments:
        if isinstance(item, tuple):
            phoneme, count = item
        else:
            phoneme = item.phoneme
            count = item.num_samples
        pairs.append((str(phoneme), max(0, int(count))))
    return pairs


def _raw_sing_tts(text: str, voice: str) -> tuple[np.ndarray, int, list[tuple[str, int]]]:
    """Synthesize a sung word in non-final prosodic context to prevent sentence-final vocal fry."""
    cleaned = _normalize_sing_text(text)
    words = cleaned.split()
    if len(words) == 1 and any(ch.isalpha() for ch in cleaned) and "[" not in cleaned:
        alpha = "".join(ch for ch in cleaned.lower() if ch.isalpha())
        carrier = "ta" if alpha and alpha[-1] in "pbm" else "pa"
        raw, sr, raw_aligns = _raw_tts(f"{cleaned} {carrier}", voice, syn_config=_SING_SYNTH_CONFIG)
        pairs = _alignment_pairs(raw_aligns)
        spaces = [idx for idx, (ph, _cnt) in enumerate(pairs) if ph == " "]
        if spaces and spaces[-1] > 0 and raw.size > 0:
            sp_idx = spaces[-1]
            word_pairs = list(pairs[:sp_idx])
            s_word_end = sum(cnt for _ph, cnt in word_pairs)
            s_space_end = s_word_end + pairs[sp_idx][1]
            lo = max(0, min(raw.size, s_word_end - int(0.004 * sr)))
            hi = max(lo, min(raw.size, s_space_end + int(0.012 * sr)))
            win = max(16, int(0.005 * sr))
            cut = min(raw.size, s_word_end)
            if hi - lo > win:
                sq = raw[lo:hi] * raw[lo:hi]
                env = np.convolve(sq, np.full(win, 1.0 / win, dtype=np.float32), mode="valid")
                cut = lo + int(np.argmin(env)) + win // 2
            cut = max(int(0.02 * sr), min(raw.size, cut))
            word_audio = raw[:cut].copy()
            diff = cut - s_word_end
            if diff > 0:
                word_pairs.append(("$", diff))
            elif diff < 0:
                trim_rem = -diff
                while word_pairs and trim_rem > 0:
                    ph, cnt = word_pairs[-1]
                    if cnt <= trim_rem:
                        trim_rem -= cnt
                        word_pairs.pop()
                    else:
                        word_pairs[-1] = (ph, cnt - trim_rem)
                        trim_rem = 0
            return word_audio, sr, word_pairs

    raw, sr, raw_aligns = _raw_tts(cleaned, voice, syn_config=_SING_SYNTH_CONFIG)
    return raw, sr, _alignment_pairs(raw_aligns)


def _band_envelopes(
    audio: np.ndarray,
    sample_rate: int,
    *,
    lo_hz: float = 2600.0,
    hi_hz: float = 3200.0,
    win_sec: float = 0.007,
) -> tuple[np.ndarray, np.ndarray]:
    """Return smooth RMS envelopes ``(env_lo, env_hi)`` separating voiced formants from sibilance."""
    n = audio.size
    if n < 32:
        zeros = np.zeros(n, dtype=np.float32)
        return zeros, zeros
    nyq = 0.5 * sample_rate
    sos_lo = signal.butter(2, min(lo_hz, 0.45 * sample_rate) / nyq, btype="low", output="sos")
    sos_hi = signal.butter(2, min(hi_hz, 0.47 * sample_rate) / nyq, btype="high", output="sos")
    lo_sig = signal.sosfiltfilt(sos_lo, audio).astype(np.float32)
    hi_sig = signal.sosfiltfilt(sos_hi, audio).astype(np.float32)
    win = max(16, int(win_sec * sample_rate))
    kern = np.full(win, 1.0 / win, dtype=np.float32)
    env_lo = np.sqrt(np.convolve(lo_sig * lo_sig, kern, mode="same") + 1e-12).astype(np.float32)
    env_hi = np.sqrt(np.convolve(hi_sig * hi_sig, kern, mode="same") + 1e-12).astype(np.float32)
    return env_lo, env_hi


def _flatten_pitch_contour_with_gate(
    audio: np.ndarray,
    sample_rate: int,
    base_f0: float,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Flatten spoken intra-word pitch glides onto steady ``ref_f0`` and return ``voiced_gate``."""
    n = audio.size
    if n < 128:
        return audio, base_f0, np.zeros(n, dtype=np.float32)

    marks, is_voiced, local_f0, _med_f0 = _pitch_marks(audio, sample_rate, base_f0)
    voiced_idx = np.flatnonzero(is_voiced)
    if marks.size < 3 or voiced_idx.size < 3:
        return audio, base_f0, np.zeros(n, dtype=np.float32)

    v_f0 = local_f0[voiced_idx]
    upper_q = float(np.percentile(v_f0, 75))
    steady_v = v_f0[v_f0 >= upper_q * 0.78]
    ref_f0 = float(np.median(steady_v if steady_v.size >= 3 else v_f0))
    ref_f0 = float(np.clip(ref_f0, base_f0 * 0.65, base_f0 * 1.85))

    psola = np.zeros(n, dtype=np.float32)
    weight_sum = np.zeros(n, dtype=np.float32)
    first_voiced_pos = float(marks[int(voiced_idx[0])])
    scoop_samples = 0.028 * sample_rate
    default_p = max(20, int(round(sample_rate / ref_f0)))

    out_pos = float(marks[0])
    while out_pos < n - 8:
        k = int(np.argmin(np.abs(marks - out_pos)))
        center = int(marks[k])
        voiced_mark = bool(is_voiced[k])

        p_left = center - (int(marks[k - 1]) if k > 0 else max(0, center - default_p))
        p_right = (int(marks[k + 1]) if k + 1 < marks.size else min(n, center + default_p)) - center
        p_ana = max(20, int(round(0.5 * (p_left + p_right))))

        if voiced_mark:
            scoop_cents = 0.0
            if out_pos >= first_voiced_pos and scoop_samples > 1.0:
                prog = (out_pos - first_voiced_pos) / scoop_samples
                if prog < 1.0:
                    scoop_cents = -18.0 * 0.5 * (1.0 + math.cos(math.pi * prog))
            micro = (float(local_f0[k]) / max(ref_f0, 50.0)) ** 0.03
            inst_hz = ref_f0 * (2.0 ** (scoop_cents / 1200.0)) * micro
            p_syn = max(20, int(round(sample_rate / inst_hz)))
        else:
            p_syn = p_ana

        half = max(p_ana, p_syn) if voiced_mark else p_ana
        s0 = center - half
        d0 = int(round(out_pos)) - half
        v_lo = max(0, -s0, -d0)
        v_hi = min(2 * half, n - s0, n - d0)
        if v_hi > v_lo:
            win = np.hanning(2 * half).astype(np.float32)[v_lo:v_hi]
            psola[d0 + v_lo : d0 + v_hi] += audio[s0 + v_lo : s0 + v_hi] * win
            weight_sum[d0 + v_lo : d0 + v_hi] += win

        out_pos += p_syn

    mask = weight_sum > 1e-3
    psola[mask] /= np.maximum(weight_sum[mask], 0.35)

    # Preserve crisp neural transients/fricatives in unvoiced or sibilant-dominated frames.
    voiced_gate = np.zeros(n, dtype=np.float32)
    for idx_m in voiced_idx:
        c = int(marks[int(idx_m)])
        lo_g = max(0, int(marks[int(idx_m) - 1]) if idx_m > 0 else c - default_p)
        hi_g = min(n, int(marks[int(idx_m) + 1]) if idx_m + 1 < marks.size else c + default_p)
        voiced_gate[lo_g:hi_g] = 1.0

    env_lo, env_hi = _band_envelopes(audio, sample_rate)
    voiced_gate[env_hi > env_lo * 0.55] = 0.0

    smooth_len = max(16, int(0.010 * sample_rate))
    kern = np.hanning(smooth_len).astype(np.float32)
    kern_sum = float(np.sum(kern))
    if kern_sum > 0 and n > smooth_len:
        voiced_gate = np.convolve(voiced_gate, kern / kern_sum, mode="same").astype(np.float32)
    voiced_gate = np.clip(voiced_gate, 0.0, 1.0)
    blended = (voiced_gate * psola + (1.0 - voiced_gate) * audio).astype(np.float32)
    return blended, ref_f0, voiced_gate


def _flatten_pitch_contour(
    audio: np.ndarray,
    sample_rate: int,
    base_f0: float,
) -> tuple[np.ndarray, float]:
    """Flatten spoken intra-word pitch glides onto steady ``ref_f0`` at 1.0x duration."""
    blended, ref_f0, _gate = _flatten_pitch_contour_with_gate(audio, sample_rate, base_f0)
    return blended, ref_f0


def _scaled_trimmed_alignments(
    pairs: Sequence[tuple[str, int]],
    *,
    sr_in: int,
    trim_start: int,
    trim_end: int,
    n_in_44k: int,
) -> list[tuple[str, int, int]]:
    """Map native-rate ``(phoneme, count)`` pairs into ``[0, n_in_44k]`` sample spans."""
    content = trim_end - trim_start
    if not pairs or content <= 0 or sr_in <= 0 or n_in_44k <= 0:
        return []
    scale = n_in_44k / float(content)
    cursor = 0
    spans: list[tuple[str, int, int]] = []
    for phoneme, count in pairs:
        s0 = cursor
        cursor += count
        lo = max(s0, trim_start)
        hi = min(cursor, trim_end)
        if hi <= lo:
            continue
        lo_44 = max(0, min(n_in_44k, int(round((lo - trim_start) * scale))))
        hi_44 = max(lo_44, min(n_in_44k, int(round((hi - trim_start) * scale))))
        if hi_44 > lo_44:
            spans.append((phoneme, lo_44, hi_44))
    return spans


def _is_vowel_token(token: str) -> bool:
    stripped = token.strip()
    return bool(stripped) and stripped[0] in _VOWEL_HEADS


def _vowel_spans_from_alignments(
    spans_44k: Sequence[tuple[str, int, int]],
    sample_rate: int,
) -> list[tuple[int, int, float]]:
    """Extract primary stretchable vowel nuclei ``(start, end, weight)`` from phoneme spans."""
    if not spans_44k:
        return []
    min_primary = int(0.018 * sample_rate)
    nuclei: list[tuple[int, int, float]] = []
    idx = 0
    n_tok = len(spans_44k)

    while idx < n_tok:
        tok, lo, hi = spans_44k[idx]
        stress_weight = 0.85
        start_lo = lo
        if tok in _STRESS_TOKENS and idx + 1 < n_tok and _is_vowel_token(spans_44k[idx + 1][0]):
            stress_weight = 1.45 if tok == "ˈ" else 1.15
            idx += 1
            tok, _v_lo, hi = spans_44k[idx]
        elif not _is_vowel_token(tok):
            idx += 1
            continue

        primary_head = tok.strip()[0]
        end_hi = hi
        idx += 1

        while idx < n_tok and spans_44k[idx][0] in _LENGTH_TOKENS:
            end_hi = spans_44k[idx][2]
            idx += 1

        # Keep closing diphthong offglides ('oʊ', 'eɪ', 'aɪ', 'aʊ', 'ɔɪ') brief unless primary core is tiny.
        if idx < n_tok and _is_vowel_token(spans_44k[idx][0]):
            next_head = spans_44k[idx][0].strip()[0]
            if next_head in _OFFGLIDE_HEADS and next_head != primary_head:
                if (end_hi - start_lo) < min_primary:
                    end_hi = spans_44k[idx][2]
                idx += 1
                while idx < n_tok and spans_44k[idx][0] in _LENGTH_TOKENS:
                    idx += 1

        if end_hi > start_lo:
            nuclei.append((start_lo, end_hi, stress_weight))

    if not nuclei:
        return []

    # Singers naturally hold the final or primary-stressed syllable longest on multi-syllable words.
    last_lo, last_hi, last_w = nuclei[-1]
    nuclei[-1] = (last_lo, last_hi, last_w * 1.35)
    return nuclei


def _acoustic_vowel_spans(
    audio: np.ndarray,
    sample_rate: int,
    ref_f0: float,
) -> list[tuple[int, int, float]]:
    """Fallback vowel core detector when ONNX phoneme alignments are unavailable."""
    marks, is_voiced, _f0, _med = _pitch_marks(audio, sample_rate, ref_f0)
    v_idx = np.flatnonzero(is_voiced)
    if v_idx.size < 3:
        return []
    # Find longest contiguous run of voiced pitch marks.
    best_lo = int(v_idx[0])
    best_hi = int(v_idx[0])
    cur_lo = int(v_idx[0])
    prev = int(v_idx[0])
    for m_i in v_idx[1:]:
        idx_int = int(m_i)
        if idx_int <= prev + 2:
            prev = idx_int
        else:
            if prev - cur_lo > best_hi - best_lo:
                best_lo, best_hi = cur_lo, prev
            cur_lo = prev = idx_int
    if prev - cur_lo > best_hi - best_lo:
        best_lo, best_hi = cur_lo, prev
    s0 = max(0, int(marks[best_lo]))
    s1 = min(audio.size, int(marks[best_hi]))
    if s1 - s0 < int(0.024 * sample_rate):
        return []
    return [(s0, s1, 1.0)]


def _refine_vowel_core(
    audio: np.ndarray,
    lo: int,
    hi: int,
    sample_rate: int,
) -> tuple[int, int]:
    """Trim quiet closures and sibilant/aspirated edges off ``audio[lo:hi]`` so only pure vowel sustains."""
    if hi - lo < int(0.024 * sample_rate):
        return lo, hi
    seg = audio[lo:hi]
    min_core = int(0.020 * sample_rate)
    env_lo, env_hi = _band_envelopes(seg, sample_rate, lo_hz=2600.0, hi_hz=3200.0, win_sec=0.007)
    peak_lo = float(np.max(env_lo))
    if peak_lo < 1e-5:
        return lo, hi

    pure = (env_lo >= peak_lo * 0.34) & (env_hi <= env_lo * 0.42)
    if np.any(pure):
        padded = np.concatenate(([False], pure, [False]))
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        starts = edges[0::2]
        ends = edges[1::2]
        lengths = ends - starts
        best_idx = int(np.argmax(lengths))
        best_a = int(starts[best_idx])
        best_b = int(ends[best_idx])
        if best_b - best_a >= min_core:
            if best_a > 0 and env_hi[best_a - 1] > env_lo[best_a - 1] * 0.42:
                best_a += min(int(0.003 * sample_rate), (best_b - best_a - min_core) // 2)
            if best_b < seg.size and env_hi[best_b] > env_lo[best_b] * 0.42:
                best_b -= min(int(0.004 * sample_rate), (best_b - best_a - min_core) // 2)
            if best_b - best_a >= min_core:
                return lo + best_a, lo + best_b

    active = np.flatnonzero(env_lo >= peak_lo * 0.34)
    if active.size < min_core:
        return lo, hi
    r_lo = lo + int(active[0])
    r_hi = lo + int(active[-1]) + 1
    if r_hi - r_lo < min_core:
        return lo, hi
    return r_lo, r_hi


def _align_splice_offset(ref_tail: np.ndarray, cand: np.ndarray, need_len: int) -> np.ndarray:
    """Pick the sub-period offset in ``cand`` that phase-locks onto ``ref_tail`` at the crossfade."""
    if cand.size < need_len:
        return np.pad(cand, (0, need_len - cand.size))
    max_off = cand.size - need_len
    fade_n = min(ref_tail.size, need_len)
    if max_off <= 0 or fade_n < 8:
        return cand[:need_len].copy()
    ref = ref_tail[:fade_n]
    if float(np.dot(ref, ref)) < 1e-9:
        return cand[:need_len].copy()

    step = max(1, max_off // 24)
    best_off = 0
    best_score = -1e18
    for off in range(0, max_off + 1, step):
        seg = cand[off : off + fade_n]
        score = float(np.dot(ref, seg))
        if score > best_score:
            best_score = score
            best_off = off
    if step > 1:
        fine_lo = max(0, best_off - step)
        fine_hi = min(max_off, best_off + step)
        for off in range(fine_lo, fine_hi + 1):
            seg = cand[off : off + fade_n]
            score = float(np.dot(ref, seg))
            if score > best_score:
                best_score = score
                best_off = off
    return cand[best_off : best_off + need_len].copy()


def _blend_consonant_aperiodic(
    voiced_chunk: np.ndarray,
    raw_chunk: np.ndarray,
    g_seg: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    """Keep pitched voicing below 3 kHz while taking unvoiced/fricative air above 3 kHz from ``raw_chunk``."""
    n = voiced_chunk.size
    if n < 32:
        return (g_seg * voiced_chunk + (1.0 - g_seg) * raw_chunk).astype(np.float32)
    cutoff = min(3000.0, 0.45 * sample_rate) / (0.5 * sample_rate)
    sos = signal.butter(2, cutoff, btype="low", output="sos")
    lo_voiced = signal.sosfiltfilt(sos, voiced_chunk).astype(np.float32)
    lo_raw = signal.sosfiltfilt(sos, raw_chunk).astype(np.float32)
    hi_raw = raw_chunk - lo_raw
    lo_mix = g_seg * lo_voiced + (1.0 - g_seg) * lo_raw
    return (lo_mix + hi_raw).astype(np.float32)


def _phase_locked_presustain(
    vowel_chunk: np.ndarray,
    sample_rate: int,
    min_samples: int,
    target_hz: float,
) -> np.ndarray:
    """Extend a short vowel chunk with phase-aligned interior loops so stretch stays <= 4.5x."""
    if vowel_chunk.size >= min_samples:
        return vowel_chunk
    period = max(24, int(round(sample_rate / max(target_hz, 55.0))))
    margin = min(vowel_chunk.size // 5, max(period, int(0.008 * sample_rate)))
    core = vowel_chunk[margin : vowel_chunk.size - margin] if vowel_chunk.size > 4 * margin else vowel_chunk
    xfade = min(core.size // 3, max(period * 2, int(0.014 * sample_rate)))
    if core.size < max(64, xfade * 2 + period):
        return vowel_chunk

    head = vowel_chunk[: vowel_chunk.size - margin] if vowel_chunk.size > 4 * margin else core.copy()
    tail_piece = vowel_chunk[vowel_chunk.size - margin :] if vowel_chunk.size > 4 * margin else np.zeros(0, dtype=np.float32)

    fade_in = (0.5 * (1.0 - np.cos(np.pi * np.arange(xfade, dtype=np.float32) / xfade))).astype(np.float32)
    fade_out = 1.0 - fade_in

    acc = head.copy()
    # Align loop start to maximize waveform correlation over one pitch period at the splice.
    search = min(period * 2, core.size - xfade - 1)
    while acc.size + tail_piece.size < min_samples:
        ref = acc[-xfade:]
        best_off = 0
        if search > 4:
            best_score = -1e18
            step = max(1, period // 16)
            for off in range(0, search, step):
                cand = core[off : off + xfade]
                score = float(np.dot(ref, cand))
                if score > best_score:
                    best_score = score
                    best_off = off
        body = core[best_off:]
        if body.size <= xfade:
            break
        blended = acc[-xfade:] * fade_out + body[:xfade] * fade_in
        acc = np.concatenate((acc[:-xfade], blended, body[xfade:]))

    return np.concatenate((acc, tail_piece)) if tail_piece.size > 0 else acc


def _sing_stretch_word(
    flattened: np.ndarray,
    sample_rate: int,
    *,
    n_out: int,
    target_hz: float,
    ref_f0: float,
    vowel_spans: Sequence[tuple[int, int, float]],
    unshifted: np.ndarray | None = None,
    voiced_gate: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass formant-preserving vowel sustain with unshifted unvoiced consonants.

    Returns ``(audio_out, src_knots, dst_knots)`` at ``sample_rate``.
    """
    n_in = flattened.size
    if n_in < 64:
        return (
            np.zeros(n_out, dtype=np.float32),
            np.array([0.0, float(max(1, n_in))], dtype=np.float64),
            np.array([0.0, float(n_out)], dtype=np.float64),
        )

    raw_src = unshifted if (unshifted is not None and unshifted.size == n_in) else flattened
    v_gate = (
        voiced_gate
        if (voiced_gate is not None and voiced_gate.size == n_in)
        else np.ones(n_in, dtype=np.float32)
    )

    pitch_scale = float(np.clip(target_hz / max(ref_f0, 45.0), 0.4, 2.8))
    min_span = int(0.020 * sample_rate)
    min_gap = int(0.018 * sample_rate)

    if n_out <= int(n_in * 1.12) or not vowel_spans:
        warped = _stretch_segment(
            flattened,
            sample_rate,
            n_out,
            pitch_scale=pitch_scale,
            target_hz=target_hz,
            fallback_f0=ref_f0,
        )
        raw_rs = _resample(raw_src, n_in, n_out)
        gate_rs = np.clip(_resample(v_gate, n_in, n_out), 0.0, 1.0)
        blended = _blend_consonant_aperiodic(warped, raw_rs, gate_rs, sample_rate)
        out_short = (gate_rs * warped + (1.0 - gate_rs) * blended).astype(np.float32)
        return (
            out_short,
            np.array([0.0, float(n_in)], dtype=np.float64),
            np.array([0.0, float(n_out)], dtype=np.float64),
        )

    usable: list[tuple[int, int, float]] = []
    for lo, hi, weight in vowel_spans:
        lo_c = max(0, min(n_in, int(lo)))
        hi_c = max(lo_c, min(n_in, int(hi)))
        lo_c, hi_c = _refine_vowel_core(flattened, lo_c, hi_c, sample_rate)
        if hi_c - lo_c < min_span:
            continue
        if usable and lo_c - usable[-1][1] < min_gap:
            p_lo, _p_hi, p_w = usable[-1]
            usable[-1] = (p_lo, hi_c, max(p_w, weight))
        else:
            usable.append((lo_c, hi_c, float(weight)))

    if not usable:
        fallback_spans = _acoustic_vowel_spans(flattened, sample_rate, ref_f0)
        for lo, hi, weight in fallback_spans:
            lo_r, hi_r = _refine_vowel_core(flattened, lo, hi, sample_rate)
            if hi_r - lo_r >= min_span:
                usable.append((lo_r, hi_r, weight))

    if not usable:
        warped = _stretch_segment(
            flattened,
            sample_rate,
            n_out,
            pitch_scale=pitch_scale,
            target_hz=target_hz,
            fallback_f0=ref_f0,
        )
        raw_rs = _resample(raw_src, n_in, n_out)
        gate_rs = np.clip(_resample(v_gate, n_in, n_out), 0.0, 1.0)
        out_fb = (gate_rs * warped + (1.0 - gate_rs) * raw_rs).astype(np.float32)
        return (
            out_fb,
            np.array([0.0, float(n_in)], dtype=np.float64),
            np.array([0.0, float(n_out)], dtype=np.float64),
        )

    # Partition into consonant (1.0x) and vowel (sustained) intervals and render each in one pass.
    extra_total = n_out - n_in
    scores = np.array([(hi - lo) * max(w, 0.1) for lo, hi, w in usable], dtype=np.float64)
    alloc_float = extra_total * (scores / max(float(np.sum(scores)), 1e-9))
    alloc = np.floor(alloc_float).astype(int)
    rem = int(extra_total - int(np.sum(alloc)))
    if rem > 0:
        order = np.argsort(-(alloc_float - alloc))
        for idx_r in order[:rem]:
            alloc[int(idx_r)] += 1

    segments: list[tuple[int, int, int, int, bool]] = []
    src_cur = 0
    dst_cur = 0
    for (v_lo, v_hi, _w), add_len in zip(usable, alloc, strict=True):
        if v_lo > src_cur:
            c_len = v_lo - src_cur
            segments.append((src_cur, v_lo, dst_cur, dst_cur + c_len, False))
            src_cur = v_lo
            dst_cur += c_len
        v_dst_len = (v_hi - v_lo) + int(add_len)
        segments.append((v_lo, v_hi, dst_cur, dst_cur + v_dst_len, True))
        src_cur = v_hi
        dst_cur += v_dst_len
    if src_cur < n_in:
        segments.append((src_cur, n_in, dst_cur, n_out, False))

    out = np.zeros(n_out, dtype=np.float32)
    w_sum = np.zeros(n_out, dtype=np.float32)
    half_xfade = max(16, int(0.008 * sample_rate))
    target_period = max(24, min(int(0.016 * sample_rate), int(round(sample_rate / max(target_hz, 55.0)))))
    src_period = max(24, min(int(0.016 * sample_rate), int(round(sample_rate / max(ref_f0, 55.0)))))

    src_knots = [0.0]
    dst_knots = [0.0]

    for seg_idx, (s0, s1, d0, d1, is_vowel) in enumerate(segments):
        src_knots.append(float(s1))
        dst_knots.append(float(d1))
        if d1 <= d0 or s1 <= s0:
            continue
        pad_l = min(half_xfade, s0, d0, (s1 - s0) // 2, (d1 - d0) // 2) if seg_idx > 0 else 0
        pad_r = (
            min(half_xfade, n_in - s1, n_out - d1, (s1 - s0) // 2, (d1 - d0) // 2)
            if seg_idx + 1 < len(segments)
            else 0
        )
        ext_s0 = s0 - pad_l
        ext_s1 = s1 + pad_r
        ext_d0 = d0 - pad_l
        ext_d1 = d1 + pad_r
        need_len = ext_d1 - ext_d0

        fade_l = 0
        if seg_idx > 0 and pad_l > 0:
            prev_s0, prev_s1, prev_d0, prev_d1, _pv = segments[seg_idx - 1]
            fade_l = 2 * min(
                half_xfade,
                s0,
                d0,
                (prev_s1 - prev_s0) // 2,
                (prev_d1 - prev_d0) // 2,
                (s1 - s0) // 2,
                (d1 - d0) // 2,
            )
            if fade_l > need_len:
                fade_l = 0

        fade_r = 0
        if seg_idx + 1 < len(segments) and pad_r > 0:
            nxt_s0, nxt_s1, nxt_d0, nxt_d1, _nv = segments[seg_idx + 1]
            fade_r = 2 * min(
                half_xfade,
                n_in - s1,
                n_out - d1,
                (s1 - s0) // 2,
                (d1 - d0) // 2,
                (nxt_s1 - nxt_s0) // 2,
                (nxt_d1 - nxt_d0) // 2,
            )
            if fade_r > need_len:
                fade_r = 0

        boundary_voiced = (
            fade_l > 8
            and float(np.mean(v_gate[max(0, s0 - pad_l) : min(n_in, s0 + pad_l + 1)])) > 0.28
        )

        if is_vowel:
            chunk_in = flattened[ext_s0:ext_s1]
            extra_out = target_period if boundary_voiced else 0
            ask_len = need_len + extra_out
            if ask_len > int(chunk_in.size * 4.5):
                chunk_in = _phase_locked_presustain(
                    chunk_in,
                    sample_rate,
                    max(chunk_in.size, int(math.ceil(ask_len / 3.8))),
                    ref_f0,
                )
            cand = _stretch_segment(
                chunk_in,
                sample_rate,
                ask_len,
                pitch_scale=pitch_scale,
                target_hz=target_hz,
                fallback_f0=ref_f0,
            )
            if extra_out > 0:
                chunk_out = _align_splice_offset(out[ext_d0 : ext_d0 + fade_l], cand, need_len)
            else:
                chunk_out = cand[:need_len] if cand.size >= need_len else np.pad(cand, (0, need_len - cand.size))
        else:
            raw_seg = raw_src[ext_s0:ext_s1]
            g_seg = v_gate[ext_s0:ext_s1]
            if raw_seg.size != need_len:
                raw_seg = _resample(raw_seg, raw_seg.size, need_len)
                g_seg = np.clip(_resample(g_seg, g_seg.size, need_len), 0.0, 1.0)

            if float(np.max(g_seg)) < 0.12:
                # Purely unvoiced consonant (/s, ʃ, f, t, k, p/): keep untouched neural audio.
                chunk_out = raw_seg.copy()
            else:
                extra_src = min(src_period, ext_s0) if boundary_voiced else 0
                c_src = flattened[ext_s0 - extra_src : ext_s1]
                ask_c = need_len + extra_src
                pitched_c = _stretch_segment(
                    c_src,
                    sample_rate,
                    ask_c,
                    pitch_scale=pitch_scale,
                    target_hz=target_hz,
                    fallback_f0=ref_f0,
                )
                if extra_src > 0:
                    voiced_c = _align_splice_offset(out[ext_d0 : ext_d0 + fade_l], pitched_c, need_len)
                else:
                    voiced_c = (
                        pitched_c[:need_len]
                        if pitched_c.size >= need_len
                        else np.pad(pitched_c, (0, need_len - pitched_c.size))
                    )
                chunk_out = _blend_consonant_aperiodic(voiced_c, raw_seg, g_seg, sample_rate)

        win = np.ones(need_len, dtype=np.float32)
        if fade_l > 1:
            win[:fade_l] = 0.5 * (
                1.0 - np.cos(np.pi * np.arange(fade_l, dtype=np.float32) / fade_l)
            )
        if fade_r > 1:
            win[-fade_r:] *= 0.5 * (
                1.0 + np.cos(np.pi * np.arange(fade_r, dtype=np.float32) / fade_r)
            )

        out[ext_d0:ext_d1] += chunk_out * win
        w_sum[ext_d0:ext_d1] += win

    valid = w_sum > 1e-4
    out[valid] /= w_sum[valid]
    return (
        out,
        np.asarray(src_knots, dtype=np.float64),
        np.asarray(dst_knots, dtype=np.float64),
    )


def _spans_for_piecewise_render(
    spans_44k: Sequence[tuple[str, int, int]],
    src_knots: np.ndarray,
    dst_knots: np.ndarray,
    *,
    sample_rate: int,
    total_seconds: float,
) -> list[VisemeSpan]:
    """Map trimmed 44.1 kHz phoneme spans onto the piecewise-stretched note clock."""
    if not spans_44k or total_seconds <= 0 or sample_rate <= 0:
        return []
    from voice_llm.faces import viseme_for_phoneme

    pieces: list[tuple[str, float, float, float]] = []
    for phoneme, lo_44, hi_44 in spans_44k:
        mapped = viseme_for_phoneme(phoneme)
        if mapped is None:
            continue
        viseme, weight = mapped
        d_lo = float(np.interp(float(lo_44), src_knots, dst_knots)) / sample_rate
        d_hi = float(np.interp(float(hi_44), src_knots, dst_knots)) / sample_rate
        if d_lo >= total_seconds:
            continue
        d_hi = min(d_hi, total_seconds)
        if d_hi > d_lo:
            pieces.append((viseme, d_lo, d_hi - d_lo, weight))
    return _compact_viseme_spans(pieces)


def _map_voiced_envelope(
    voiced_gate: np.ndarray,
    src_knots: np.ndarray,
    dst_knots: np.ndarray,
    n_out: int,
) -> np.ndarray:
    """Project source ``voiced_gate`` onto the stretched note clock ``[0, n_out]``."""
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    if voiced_gate.size == 0 or src_knots.size < 2 or dst_knots.size < 2:
        return np.ones(n_out, dtype=np.float32)
    dst_idx = np.arange(n_out, dtype=np.float64)
    src_pos = np.clip(
        np.interp(dst_idx, dst_knots, src_knots),
        0.0,
        float(max(0, voiced_gate.size - 1)),
    )
    src_idx = np.arange(voiced_gate.size, dtype=np.float64)
    mapped = np.interp(src_pos, src_idx, voiced_gate.astype(np.float64)).astype(np.float32)
    # Mark interior stretched vowel regions (>1.15x local slope) as fully voiced.
    for k in range(len(src_knots) - 1):
        ds = float(src_knots[k + 1] - src_knots[k])
        dd = float(dst_knots[k + 1] - dst_knots[k])
        if ds > 0 and dd > ds * 1.15:
            d0 = max(0, min(n_out, int(round(dst_knots[k]))))
            d1 = max(d0, min(n_out, int(round(dst_knots[k + 1]))))
            mapped[d0:d1] = 1.0
    return np.clip(mapped, 0.0, 1.0)


def _apply_sing_vibrato(
    audio: np.ndarray,
    sample_rate: int,
    *,
    voiced_env: np.ndarray | None = None,
    rate_hz: float = 5.2,
    depth_cents: float = 20.0,
    delay_sec: float = 0.14,
    ramp_sec: float = 0.16,
) -> np.ndarray:
    """Apply subtle delayed singing vibrato on voiced frames only with zero unvoiced drift."""
    n = audio.size
    if n < int(0.36 * sample_rate):
        return audio
    idx = np.arange(n, dtype=np.float64)
    t = idx / float(sample_rate)
    total_sec = n / float(sample_rate)

    env = np.zeros(n, dtype=np.float64)
    active = t >= delay_sec
    if not np.any(active):
        return audio
    ramp_prog = np.clip((t[active] - delay_sec) / max(ramp_sec, 1e-3), 0.0, 1.0)
    env[active] = 0.5 * (1.0 - np.cos(np.pi * ramp_prog))

    tail_sec = 0.035
    tail_mask = t > (total_sec - tail_sec)
    if np.any(tail_mask):
        tail_prog = np.clip((total_sec - t[tail_mask]) / tail_sec, 0.0, 1.0)
        env[tail_mask] *= 0.5 * (1.0 - np.cos(np.pi * tail_prog))

    if voiced_env is not None and voiced_env.size == n:
        v_mask = np.clip(voiced_env.astype(np.float64), 0.0, 1.0)
        smooth_n = max(16, int(0.022 * sample_rate))
        if n > smooth_n:
            kern = np.hanning(smooth_n)
            kern /= max(float(np.sum(kern)), 1e-9)
            v_mask = np.convolve(v_mask, kern, mode="same")
        env *= np.clip(v_mask, 0.0, 1.0)

    if float(np.max(env)) < 1e-4:
        return audio

    max_disp = (sample_rate * (math.log(2.0) / 1200.0) * depth_cents) / (2.0 * math.pi * rate_hz)
    offset = -max_disp * env * np.cos(2.0 * math.pi * rate_hz * (t - delay_sec))
    read_pos = np.clip(idx + offset, 0.0, float(n - 1))
    return np.interp(read_pos, idx, audio).astype(np.float32)


def _deess_and_normalize_sing(
    audio: np.ndarray,
    voiced_env: np.ndarray,
    sample_rate: int,
    *,
    target_peak: float,
) -> np.ndarray:
    """Tame harsh sibilance (>3.8 kHz) and normalize note loudness by voiced body rather than spikes."""
    n = audio.size
    if n < 32:
        return audio
    out = audio.astype(np.float32, copy=True)

    # Gently tuck overly long unvoiced trailing hiss (>50 ms coda) so sung syllables release cleanly.
    voiced_idx = np.flatnonzero(voiced_env > 0.20)
    if voiced_idx.size > 0:
        coda_start = int(voiced_idx[-1]) + 1
        coda_len = n - coda_start
        keep_coda = int(0.048 * sample_rate)
        if coda_len > keep_coda + int(0.012 * sample_rate):
            taper_start = coda_start + keep_coda
            taper_len = n - taper_start
            prog = np.arange(taper_len, dtype=np.float32) / float(max(1, taper_len))
            taper = 0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * prog))
            out[taper_start:] *= taper

    # Perfect-reconstruction split-band dynamic de-esser above 3.8 kHz.
    cutoff = min(3800.0, 0.45 * sample_rate) / (0.5 * sample_rate)
    sos = signal.butter(2, cutoff, btype="low", output="sos")
    lo_band = signal.sosfiltfilt(sos, out).astype(np.float32)
    hi_band = out - lo_band

    v_mask = voiced_env > 0.45
    vowel_rms = (
        float(np.sqrt(np.mean(lo_band[v_mask] * lo_band[v_mask]) + 1e-12))
        if np.any(v_mask)
        else float(np.sqrt(np.mean(lo_band * lo_band) + 1e-12))
    )
    win = max(16, int(0.006 * sample_rate))
    kern = np.full(win, 1.0 / win, dtype=np.float32)
    env_lo = np.sqrt(np.convolve(lo_band * lo_band, kern, mode="same") + 1e-12)
    env_hi = np.sqrt(np.convolve(hi_band * hi_band, kern, mode="same") + 1e-12)

    cap = np.maximum(vowel_rms * 0.18, env_lo * 0.38)
    if np.any(env_hi > cap):
        gain_hi = np.clip(cap / np.maximum(env_hi, 1e-7), 0.16, 1.0).astype(np.float32)
        smooth_g = max(8, int(0.004 * sample_rate))
        if n > smooth_g:
            gk = np.hanning(smooth_g).astype(np.float32)
            gk /= max(float(np.sum(gk)), 1e-9)
            gain_hi = np.convolve(gain_hi, gk, mode="same").astype(np.float32)
        out = lo_band + hi_band * np.clip(gain_hi, 0.16, 1.0)

    voiced_peak = float(np.max(np.abs(out[v_mask]))) if np.any(v_mask) else 0.0
    full_peak = float(np.max(np.abs(out)))
    ref_peak = max(voiced_peak, full_peak * 0.72)
    if ref_peak > 1e-6:
        out *= target_peak / ref_peak
    new_peak = float(np.max(np.abs(out)))
    if new_peak > target_peak:
        knee = 0.90 * target_peak
        excess = np.abs(out) > knee
        if np.any(excess):
            sign = np.sign(out[excess])
            over = (np.abs(out[excess]) - knee) / max(target_peak - knee, 1e-6)
            out[excess] = sign * (knee + (target_peak - knee) * np.tanh(over))
    return out.astype(np.float32, copy=False)


def _speech_pause_seconds(text: str) -> float:
    stripped = text.rstrip()
    if not stripped:
        return 0.025
    last = stripped[-1]
    if last in ".?!":
        return 0.075
    if last in ",;:":
        return 0.045
    return 0.025


def _synthesize_speech(text: str, voice: str) -> tuple[np.ndarray, list[VisemeSpan]]:
    raw, sr, alignments = _raw_tts(text, voice, syn_config=_SPEECH_SYNTH_CONFIG)
    trim_start, trim_end = _active_bounds(raw, sr, pad_sec=0.024)
    trimmed = raw[trim_start:trim_end]
    if trimmed.size == 0:
        return np.zeros(int(0.05 * SAMPLE_RATE), dtype=np.float32), []

    spoken = _resample(trimmed, sr, SAMPLE_RATE).copy()
    peak = float(np.max(np.abs(spoken)))
    if peak > 1e-6:
        spoken *= 0.80 / peak
    _apply_edges(spoken)

    spoken_seconds = spoken.size / SAMPLE_RATE
    pause_samples = int(round(_speech_pause_seconds(text) * SAMPLE_RATE))
    out = np.pad(spoken, (0, pause_samples)) if pause_samples > 0 else spoken
    total = out.size / SAMPLE_RATE
    spans = _spans_for_render(
        alignments,
        sr,
        trim_start=trim_start,
        trim_end=trim_end,
        stretched_seconds=spoken_seconds,
        total_seconds=total,
    )
    return out, spans


def _synthesize_rap(text: str, voice: str, explicit_seconds: float | None) -> tuple[np.ndarray, list[VisemeSpan]]:
    """Render a rhythmic rap bar or beat token in the speaker's natural speaking register."""
    raw, sr, alignments = _raw_tts(text, voice, syn_config=_RAP_SYNTH_CONFIG)
    trim_start, trim_end = _active_bounds(raw, sr, pad_sec=0.010)
    trimmed = raw[trim_start:trim_end]
    if trimmed.size == 0:
        dur = explicit_seconds if explicit_seconds is not None else 0.25
        return np.zeros(max(256, int(round(dur * SAMPLE_RATE))), dtype=np.float32), []

    base_f0 = voice_base_hz(voice)
    natural_sec = trimmed.size / sr

    if explicit_seconds is not None:
        pocket_rest = min(0.030, explicit_seconds * 0.12)
        active_sec = max(0.06, explicit_seconds - pocket_rest)
        warped = _stretch_segment(
            trimmed,
            sr,
            max(64, int(round(active_sec * sr))),
            pitch_scale=1.0,
            target_hz=None,
            fallback_f0=base_f0,
        )
        out = _resample(warped, sr, SAMPLE_RATE)
        target_len = max(256, int(round(explicit_seconds * SAMPLE_RATE)))
        if out.size < target_len:
            out = np.pad(out, (0, target_len - out.size))
        else:
            out = out[:target_len]
    else:
        # Snap multi-word rap bars gently onto half-beat subdivisions at RAP_BPM for rhythmic groove.
        half_beat = RAP_BEAT_SECONDS * 0.5
        snapped_units = max(2, round((natural_sec + 0.050) / half_beat))
        bar_total_sec = snapped_units * half_beat
        ratio = bar_total_sec / max(natural_sec + 0.050, 0.1)
        if 0.78 <= ratio <= 1.25:
            active_sec = max(0.10, bar_total_sec - 0.050)
            warped = _stretch_segment(
                trimmed,
                sr,
                max(64, int(round(active_sec * sr))),
                pitch_scale=1.0,
                target_hz=None,
                fallback_f0=base_f0,
            )
            spoken = _resample(warped, sr, SAMPLE_RATE)
            rest_samples = int(round(0.050 * SAMPLE_RATE))
            out = np.pad(spoken, (0, rest_samples))
        else:
            spoken = _resample(trimmed, sr, SAMPLE_RATE)
            out = np.pad(spoken, (0, int(round(0.045 * SAMPLE_RATE))))

    # Subtle punchy transient compression so rap consonants cut clearly without musical pitch.
    peak = float(np.max(np.abs(out)))
    if peak > 1e-6:
        out = np.tanh((out / peak) * 1.35).astype(np.float32) * 0.84
    _apply_edges(out, attack_sec=0.004, release_sec=0.008)
    total = out.size / SAMPLE_RATE
    spoken_seconds = min(total, max(natural_sec, total - 0.055))
    if explicit_seconds is not None:
        spoken_seconds = min(total, max(0.06, explicit_seconds - min(0.030, explicit_seconds * 0.12)))
    spans = _spans_for_render(
        alignments,
        sr,
        trim_start=trim_start,
        trim_end=trim_end,
        stretched_seconds=spoken_seconds,
        total_seconds=total,
    )
    return out, spans


def _synthesize_sing(
    text: str,
    voice: str,
    raw_hz: float,
    seconds: float,
    *,
    ensemble: bool = False,
) -> tuple[np.ndarray, list[VisemeSpan]]:
    """Render a sung word with non-final prosody, F0 flattening, formant-preserved vowel sustain, and vibrato."""
    n_out_44k = max(256, int(round(seconds * SAMPLE_RATE)))
    raw, sr, pairs = _raw_sing_tts(text, voice)
    trim_start, trim_end = _active_bounds(raw, sr, pad_sec=0.010)
    trimmed = raw[trim_start:trim_end]
    if trimmed.size == 0:
        return np.zeros(n_out_44k, dtype=np.float32), []

    source_44k = _resample(trimmed, sr, SAMPLE_RATE)
    if source_44k.size == 0:
        return np.zeros(n_out_44k, dtype=np.float32), []

    folded_hz = voice_folded_hz(raw_hz, voice, ensemble=ensemble)
    base_f0 = voice_base_hz(voice)
    flattened, ref_f0, voiced_gate = _flatten_pitch_contour_with_gate(source_44k, SAMPLE_RATE, base_f0)

    spans_44k = _scaled_trimmed_alignments(
        pairs,
        sr_in=sr,
        trim_start=trim_start,
        trim_end=trim_end,
        n_in_44k=flattened.size,
    )
    vowel_spans = _vowel_spans_from_alignments(spans_44k, SAMPLE_RATE)
    if not vowel_spans:
        vowel_spans = _acoustic_vowel_spans(flattened, SAMPLE_RATE, ref_f0)

    out, src_knots, dst_knots = _sing_stretch_word(
        flattened,
        SAMPLE_RATE,
        n_out=n_out_44k,
        target_hz=folded_hz,
        ref_f0=ref_f0,
        vowel_spans=vowel_spans,
        unshifted=source_44k,
        voiced_gate=voiced_gate,
    )
    if out.size < n_out_44k:
        out = np.pad(out, (0, n_out_44k - out.size))
    elif out.size > n_out_44k:
        out = out[:n_out_44k].copy()
    else:
        out = out.copy()

    out_voiced = _map_voiced_envelope(voiced_gate, src_knots, dst_knots, n_out_44k)
    out = _apply_sing_vibrato(out, SAMPLE_RATE, voiced_env=out_voiced)

    alpha = "".join(ch for ch in text.lower() if ch.isalpha())
    target_peak = 0.64 if (alpha in _UNSTRESSED_SING_WORDS and seconds <= 0.42) else 0.80
    out = _deess_and_normalize_sing(out, out_voiced, SAMPLE_RATE, target_peak=target_peak)
    _apply_edges(out, attack_sec=0.008, release_sec=0.012)

    total = out.size / SAMPLE_RATE
    spans = _spans_for_piecewise_render(
        spans_44k,
        src_knots,
        dst_knots,
        sample_rate=SAMPLE_RATE,
        total_seconds=total,
    )
    if not spans:
        spans = _spans_for_render(
            pairs,
            sr,
            trim_start=trim_start,
            trim_end=trim_end,
            stretched_seconds=min(total, seconds),
            total_seconds=total,
        )
    return out, spans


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


def _render_take(take: Take, voice: str) -> tuple[np.ndarray, list[VisemeSpan]]:
    if take.style == "rest":
        dur = max(0.0, float(take.seconds or 0.0))
        n_samples = max(1, int(round(dur * SAMPLE_RATE))) if dur > 0 else 0
        spans = [VisemeSpan("rest", 0.0, dur, 0.0)] if dur > 0 else []
        return np.zeros(n_samples, dtype=np.float32), spans
    if take.style == "rap" and take.pitch is None:
        return _synthesize_rap(take.text, voice, take.seconds)
    if take.pitch is None or take.seconds is None:
        return _synthesize_speech(take.text, voice)
    hz = float(np.clip(take.pitch * BASE_HZ, 55.0, 1760.0))
    return _synthesize_sing(take.text, voice, hz, take.seconds, ensemble=take.ensemble)


def synthesize_samples(take: Take, voice: str = VOICE) -> np.ndarray:
    """Render one take in memory and return mono float32 PCM at ``SAMPLE_RATE``."""
    audio, _spans = _render_take(take, voice)
    return audio


def synthesize_aligned(take: Take, voice: str = VOICE) -> tuple[np.ndarray, list[VisemeSpan]]:
    """Render one take and the viseme spans aligned to that audio."""
    return _render_take(take, voice)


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


def wav_seconds(wav: bytes) -> float:
    """Duration of a WAV payload in seconds. Unreadable audio is ``0``."""
    try:
        samples, rate = wav_to_samples(wav)
    except (wave.Error, EOFError, ValueError):
        return 0.0
    if rate <= 0 or samples.size == 0:
        return 0.0
    return float(samples.size) / float(rate)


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


class _AudioObjectPropertyAddress(ctypes.Structure):
    _fields_ = [
        ("mSelector", ctypes.c_uint32),
        ("mScope", ctypes.c_uint32),
        ("mElement", ctypes.c_uint32),
    ]


_CA_LIB: ctypes.CDLL | None = None
_CF_LIB: ctypes.CDLL | None = None
_CA_PROBED = False


def _fourcc(code: str) -> int:
    raw = code.encode("ascii")
    return (raw[0] << 24) | (raw[1] << 16) | (raw[2] << 8) | raw[3]


def _macos_default_output() -> tuple[int, str] | None:
    """Return ``(AudioDeviceID, name)`` of macOS's live Default Output Device via CoreAudio."""
    global _CA_LIB, _CF_LIB, _CA_PROBED
    if sys.platform != "darwin":
        return None
    if not _CA_PROBED:
        try:
            ca = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
            cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            cf.CFStringGetCString.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_long,
                ctypes.c_uint32,
            ]
            cf.CFStringGetCString.restype = ctypes.c_bool
            cf.CFRelease.argtypes = [ctypes.c_void_p]
            _CA_LIB, _CF_LIB = ca, cf
        except OSError:
            _CA_LIB, _CF_LIB = None, None
        _CA_PROBED = True
    if _CA_LIB is None or _CF_LIB is None:
        return None

    addr = _AudioObjectPropertyAddress(_fourcc("dOut"), _fourcc("glob"), 0)
    dev_id = ctypes.c_uint32(0)
    size = ctypes.c_uint32(ctypes.sizeof(dev_id))
    status = _CA_LIB.AudioObjectGetPropertyData(
        1, ctypes.byref(addr), 0, None, ctypes.byref(size), ctypes.byref(dev_id)
    )
    if status != 0 or dev_id.value == 0:
        return None

    name_addr = _AudioObjectPropertyAddress(_fourcc("lnam"), _fourcc("glob"), 0)
    cf_str = ctypes.c_void_p(0)
    sz = ctypes.c_uint32(ctypes.sizeof(cf_str))
    name = ""
    if (
        _CA_LIB.AudioObjectGetPropertyData(
            dev_id.value, ctypes.byref(name_addr), 0, None, ctypes.byref(sz), ctypes.byref(cf_str)
        )
        == 0
        and cf_str.value
    ):
        buf = ctypes.create_string_buffer(256)
        if _CF_LIB.CFStringGetCString(cf_str.value, buf, 256, 0x08000100):
            name = buf.value.decode("utf-8", errors="replace")
        _CF_LIB.CFRelease(cf_str.value)
    return int(dev_id.value), name


def _resolve_portaudio_output(
    sd: object,
    preferred_name: str | None,
    *,
    allow_reinit: bool = True,
) -> tuple[int | None, str, int]:
    """Match ``preferred_name`` to a PortAudio output device and its native sample rate."""
    def _find() -> tuple[int | None, str, int] | None:
        devices = sd.query_devices()
        if preferred_name:
            for idx, info in enumerate(devices):
                if int(info.get("max_output_channels", 0)) > 0 and info.get("name") == preferred_name:
                    sr = int(round(float(info.get("default_samplerate") or SAMPLE_RATE)))
                    return idx, str(info["name"]), sr
            lower = preferred_name.lower()
            for idx, info in enumerate(devices):
                if int(info.get("max_output_channels", 0)) > 0 and lower in str(info.get("name", "")).lower():
                    sr = int(round(float(info.get("default_samplerate") or SAMPLE_RATE)))
                    return idx, str(info["name"]), sr
        return None

    matched = _find()
    if matched is None and preferred_name and allow_reinit:
        try:
            sd._terminate()
            sd._initialize()
            matched = _find()
        except Exception:
            matched = None
    if matched is not None:
        return matched

    default_out = sd.query_devices(kind="output")
    sr = int(round(float(default_out.get("default_samplerate") or SAMPLE_RATE)))
    return None, str(default_out.get("name", "default")), sr


def play_samples(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    """Play mono or stereo float32 samples directly through CoreAudio / PortAudio."""
    if samples.size == 0:
        return
    import sounddevice as sd

    live = _macos_default_output()
    dev_idx, _name, native_sr = _resolve_portaudio_output(
        sd,
        live[1] if live is not None else None,
    )
    out = samples
    if native_sr > 0 and native_sr != sample_rate and samples.ndim == 1:
        out = _resample(samples, sample_rate, native_sr)
        sample_rate = native_sr
    sd.play(out, samplerate=sample_rate, device=dev_idx, blocking=True)


def play_wav(wav: bytes) -> None:
    """Decode wav bytes in memory and play directly without temp files or subprocesses."""
    samples, rate = wav_to_samples(wav)
    play_samples(samples, rate)


@dataclass
class _QueuedClip:
    samples: np.ndarray
    offset: int
    done: Event
    start_sample: int | None = None
    meta: object | None = None
    gain: float = 1.0


class VoiceMixer:
    """Real-time stereo mixer supporting simultaneous gapless voice channels."""

    def __init__(
        self,
        channels: Sequence[str],
        *,
        sample_rate: int = SAMPLE_RATE,
        blocksize: int = 512,
        open_stream: bool = True,
        device: str | int | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self.device_name: str = ""
        self._explicit_device = device
        self._coreaudio_id: int | None = None
        self._lock = Lock()
        self._stream_lock = Lock()
        self._queues: dict[str, deque[_QueuedClip]] = {}
        self._gains: dict[str, tuple[float, float]] = {}
        self._stream: object | None = None
        self._open_stream = open_stream
        self._external_output = False
        self._external_latency: float | None = None
        self._last_audio_at = 0.0
        self._frame_clock: int = 0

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

    def _open_hardware_stream(self, *, allow_reinit: bool = True) -> None:
        import sounddevice as sd

        if self._explicit_device is not None:
            info = sd.query_devices(self._explicit_device, kind="output")
            dev_idx: str | int | None = self._explicit_device
            dev_name = str(info.get("name", self._explicit_device))
            target_sr = int(round(float(info.get("default_samplerate") or self.sample_rate)))
            ca_id = None
        else:
            live = _macos_default_output()
            ca_id = live[0] if live is not None else None
            pref_name = live[1] if live is not None else None
            dev_idx, dev_name, target_sr = _resolve_portaudio_output(
                sd,
                pref_name,
                allow_reinit=allow_reinit,
            )

        stream = sd.OutputStream(
            device=dev_idx,
            samplerate=target_sr,
            channels=2,
            dtype="float32",
            blocksize=0,
            callback=self._callback,
        )
        actual_sr = int(round(float(stream.samplerate)))
        self._retarget_rate(actual_sr)
        stream.start()
        self._stream = stream
        self.device_name = dev_name
        self._coreaudio_id = ca_id

    def start(self) -> None:
        if not self._open_stream:
            return
        with self._stream_lock:
            if self._stream is not None:
                return
            self._open_hardware_stream(allow_reinit=True)

    def suspend_hardware_stream(
        self,
        *,
        sample_rate: int,
        device_name: str,
        latency: float | None = None,
    ) -> None:
        """Stop PortAudio output so VoiceProcessingIO can play the same mix."""
        with self._stream_lock:
            stream = self._stream
            self._stream = None
            self._external_output = True
            self._external_latency = latency if latency and latency > 0 else None
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
            self._retarget_rate(int(sample_rate))
            self.device_name = device_name

    def resume_hardware_stream(self) -> None:
        """Open PortAudio again after VoiceProcessingIO has released the speakers."""
        with self._stream_lock:
            self._external_output = False
            self._external_latency = None
            if not self._open_stream or self._stream is not None:
                return
            try:
                self._open_hardware_stream(allow_reinit=True)
            except Exception:
                return

    def _retarget_rate(self, sample_rate: int) -> None:
        """Resample audio still queued when the output clock changes."""
        if sample_rate <= 0 or sample_rate == self.sample_rate:
            return
        old_sr = self.sample_rate
        ratio = sample_rate / float(old_sr)
        with self._lock:
            self._frame_clock = int(round(self._frame_clock * ratio))
            for queue in self._queues.values():
                for clip in queue:
                    remaining = clip.samples[clip.offset :]
                    clip.samples = _resample(remaining, old_sr, sample_rate) if remaining.size else remaining
                    clip.offset = 0
                    if clip.start_sample is not None:
                        clip.start_sample = int(round(clip.start_sample * ratio))
            self.sample_rate = sample_rate

    def sync_output_device(self) -> str | None:
        """Follow macOS Default Output Device changes (e.g. putting on or removing AirPods)."""
        if self._external_output or not self._open_stream or self._explicit_device is not None:
            return None
        live = _macos_default_output()
        if live is None:
            return None
        ca_id, _ca_name = live
        if self._stream is not None and ca_id == self._coreaudio_id:
            return None
        with self._stream_lock:
            if self._stream is not None and ca_id == self._coreaudio_id:
                return None
            old_stream = self._stream
            self._stream = None
            if old_stream is not None:
                try:
                    old_stream.stop()
                    old_stream.close()
                except Exception:
                    pass
            try:
                self._open_hardware_stream(allow_reinit=True)
                return self.device_name
            except Exception:
                return None

    def close(self) -> None:
        with self._stream_lock:
            stream = self._stream
            self._stream = None
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
        with self._lock:
            for queue in self._queues.values():
                while queue:
                    queue.popleft().done.set()

    def __enter__(self) -> VoiceMixer:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    @property
    def frame_clock(self) -> int:
        """Monotonic mixer sample counter incremented on every ``mix_block``."""
        with self._lock:
            return self._frame_clock

    def enqueue(
        self,
        channel: str,
        samples: np.ndarray,
        *,
        sample_rate: int | None = None,
        start_sample: int | None = None,
        meta: object | None = None,
        gain: float = 1.0,
    ) -> Event:
        """Queue mono float32 ``samples`` on ``channel`` and return an Event set when played."""
        done = Event()
        mono = np.asarray(samples, dtype=np.float32).reshape(-1)
        if mono.size == 0:
            done.set()
            return done
        self.sync_output_device()
        if sample_rate is not None and sample_rate != self.sample_rate:
            mono = _resample(mono, sample_rate, self.sample_rate)
        with self._lock:
            if channel not in self._queues:
                self._register(channel, 0.0)
            self._queues[channel].append(
                _QueuedClip(
                    mono,
                    0,
                    done,
                    start_sample=start_sample,
                    meta=meta,
                    gain=float(gain),
                )
            )
        return done

    def enqueue_wav(
        self,
        channel: str,
        wav: bytes,
        *,
        start_sample: int | None = None,
        meta: object | None = None,
        gain: float = 1.0,
    ) -> Event:
        """Decode ``wav`` in memory and queue it onto ``channel``."""
        self.sync_output_device()
        samples, rate = wav_to_samples(wav)
        if rate != self.sample_rate:
            samples = _resample(samples, rate, self.sample_rate)
        return self.enqueue(
            channel,
            samples,
            start_sample=start_sample,
            meta=meta,
            gain=gain,
        )

    def _channel_end_sample_locked(self, channel: str) -> int:
        queue = self._queues.get(channel)
        sim_cursor = self._frame_clock
        if not queue:
            return sim_cursor
        for clip in queue:
            if clip.offset == 0 and clip.start_sample is not None and clip.start_sample > sim_cursor:
                sim_cursor = clip.start_sample
            sim_cursor += max(0, clip.samples.size - clip.offset)
        return sim_cursor

    def enqueue_delay_seconds(self, channel: str, *, start_sample: int | None = None) -> float:
        """Seconds until a clip enqueued right now on ``channel`` begins playing."""
        with self._lock:
            end_sample = self._channel_end_sample_locked(channel)
            if start_sample is not None and start_sample > end_sample:
                end_sample = start_sample
            return max(0, end_sample - self._frame_clock) / self.sample_rate

    def queued_seconds(self, channel: str) -> float:
        """Seconds of audio (including scheduled start wait) still waiting on ``channel``."""
        with self._lock:
            end_sample = self._channel_end_sample_locked(channel)
            return max(0, end_sample - self._frame_clock) / self.sample_rate

    def channel_playing(self, channel: str) -> bool:
        """Return True while ``channel`` still has unplayed audio queued."""
        with self._lock:
            queue = self._queues.get(channel)
            if not queue:
                return False
            return any(clip.offset < clip.samples.size for clip in queue)

    def drop_channel(
        self,
        channel: str,
        *,
        fade_ms: float = 30.0,
    ) -> list[tuple[object | None, float]]:
        """Fade out and flush ``channel`` alone, returning ``(meta, played_seconds)`` per clip."""
        report: list[tuple[object | None, float]] = []
        completed: list[Event] = []
        fade_clip: _QueuedClip | None = None
        with self._lock:
            queue = self._queues.get(channel)
            if not queue:
                return []
            first = True
            while queue:
                clip = queue.popleft()
                played_sec = clip.offset / float(self.sample_rate)
                report.append((clip.meta, played_sec))
                if first and 0 < clip.offset < clip.samples.size and fade_ms > 0.0:
                    first = False
                    rem = clip.samples.size - clip.offset
                    fade_len = min(rem, max(1, int(round((fade_ms / 1000.0) * self.sample_rate))))
                    tail = clip.samples[clip.offset : clip.offset + fade_len].copy()
                    if fade_len > 1:
                        tail *= 0.5 * (
                            1.0 + np.cos(np.pi * np.arange(fade_len, dtype=np.float32) / fade_len)
                        )
                    fade_clip = _QueuedClip(
                        tail, 0, clip.done, start_sample=None, meta=None, gain=clip.gain
                    )
                    continue
                first = False
                completed.append(clip.done)
            if fade_clip is not None:
                queue.append(fade_clip)
        for event in completed:
            event.set()
        return report

    def output_latency(self) -> float:
        """Seconds between the callback clock and sound leaving the speakers."""
        stream = self._stream
        if stream is not None:
            try:
                latency = stream.latency
                if isinstance(latency, tuple):
                    latency = latency[-1]
                if latency and float(latency) > 0:
                    return float(latency)
            except Exception:
                pass
        if self._external_latency:
            return self._external_latency
        return self.blocksize / self.sample_rate

    def is_playing(self) -> bool:
        """Return True while audio is queued or still ringing out of the speakers."""
        tail = self.output_latency() + 0.18
        with self._lock:
            queued = any(
                clip.offset < clip.samples.size
                for queue in self._queues.values()
                for clip in queue
            )
            last = self._last_audio_at
        if queued:
            return True
        return last > 0.0 and (time.monotonic() - last) < tail

    def clear(self) -> None:
        """Flush all queued audio immediately (for user barge-in) and unblock waiters."""
        completed: list[Event] = []
        with self._lock:
            self._last_audio_at = 0.0
            for queue in self._queues.values():
                while queue:
                    completed.append(queue.popleft().done)
        for event in completed:
            event.set()

    def mix_block(self, frames: int) -> np.ndarray:
        """Pull ``frames`` stereo samples across all active channels without gaps."""
        out = np.zeros((frames, 2), dtype=np.float32)
        completed: list[Event] = []
        active_voices = 0

        with self._lock:
            block_start = self._frame_clock
            for channel, queue in self._queues.items():
                if not queue:
                    continue
                gain_l, gain_r = self._gains[channel]
                cursor = 0
                wrote_any = False
                while cursor < frames and queue:
                    clip = queue[0]
                    now_sample = block_start + cursor
                    if (
                        clip.offset == 0
                        and clip.start_sample is not None
                        and clip.start_sample > now_sample
                    ):
                        wait_frames = clip.start_sample - now_sample
                        if wait_frames >= frames - cursor:
                            break
                        cursor += wait_frames
                        continue
                    avail = clip.samples.size - clip.offset
                    step = min(frames - cursor, avail)
                    if step > 0:
                        segment = clip.samples[clip.offset : clip.offset + step]
                        scale_l = gain_l * clip.gain
                        scale_r = gain_r * clip.gain
                        out[cursor : cursor + step, 0] += segment * scale_l
                        out[cursor : cursor + step, 1] += segment * scale_r
                        clip.offset += step
                        cursor += step
                        wrote_any = True
                    if clip.offset >= clip.samples.size:
                        completed.append(queue.popleft().done)
                if wrote_any:
                    active_voices += 1
            self._frame_clock = block_start + max(0, int(frames))
            if active_voices > 0:
                self._last_audio_at = time.monotonic()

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
    parser = argparse.ArgumentParser(description="Render speech, rap, and sung syllables to a wav.")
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
