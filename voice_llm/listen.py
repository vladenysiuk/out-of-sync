"""Always-on microphone VAD barge-in and warm in-memory ONNX speech-to-text.

On macOS the microphone is opened through VoiceProcessingIO, which removes
speaker playback and steadies room noise before speech detection.
"""

from __future__ import annotations

import asyncio
import queue
import re
import sys
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from threading import Lock
from typing import Literal

import numpy as np
import onnx_asr
import onnxruntime

from voice_llm.capture import VoiceProcessingStream
from voice_llm.config import (
    DEFAULT_SILENCE_MS,
    DEFAULT_STT_MODEL,
    DEFAULT_STT_QUANTIZATION,
    DEFAULT_VAD_THRESHOLD,
)

MIC_SAMPLE_RATE = 16000
VAD_HOP_SAMPLES = 512  # 32 ms at 16 kHz
VAD_CONTEXT_SAMPLES = 64
DEFAULT_WORD_PROBE_START_MS = 160
DEFAULT_WORD_PROBE_INTERVAL_MS = 192
DEFAULT_WORD_PROBE_WINDOW_SEC = 2.5

FrameScorer = Callable[[np.ndarray], float]
TranscribeFn = Callable[[np.ndarray, int], str]

_VAD_LOCK = Lock()
_VAD_MODEL: object | None = None

_STT_LOCK = Lock()
_STT_CACHE: dict[tuple[str, str | None], object] = {}

_HOMOPHONES: dict[str, tuple[str, ...]] = {
    "ada": ("aida", "ayda"),
    "bea": ("bee",),
    "cal": ("kal",),
}


@dataclass(frozen=True)
class VadEvent:
    """Emitted by ``VadSegmenter`` on speech onset or utterance completion."""

    kind: Literal["start", "utterance"]
    audio: np.ndarray | None = None


@dataclass(frozen=True)
class UserEvent:
    """Unified user input or control command from mic, terminal, gesture, or web UI."""

    kind: Literal[
        "barge_in",
        "utterance",
        "eof",
        "hush",
        "pause",
        "new_chat",
        "select_chat",
        "delete_chat",
    ]
    text: str = ""
    source: Literal["mic", "stdin", "gesture", "web"] = "mic"
    echoed: bool = False
    ready: asyncio.Event | None = field(default=None, compare=False)


def load_vad_model() -> object:
    """Load and warm up Silero VAD in memory once."""
    global _VAD_MODEL
    with _VAD_LOCK:
        if _VAD_MODEL is not None:
            return _VAD_MODEL

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    loaded = onnx_asr.load_vad(
        "silero",
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    # Prime ONNX arena on one 32 ms frame.
    scorer = SileroFrameScorer(loaded)
    scorer(np.zeros(VAD_HOP_SAMPLES, dtype=np.float32))

    with _VAD_LOCK:
        if _VAD_MODEL is None:
            _VAD_MODEL = loaded
        return _VAD_MODEL


def load_stt_model(
    model: str = DEFAULT_STT_MODEL,
    quantization: str | None = DEFAULT_STT_QUANTIZATION,
) -> object:
    """Load and warm up the ONNX ASR model (Parakeet TDT by default) in memory once."""
    key = (model, quantization)
    with _STT_LOCK:
        cached = _STT_CACHE.get(key)
        if cached is not None:
            return cached

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    loaded = onnx_asr.load_model(
        model,
        quantization=quantization,
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    # Prime preprocessor and decoder arenas so the first spoken turn has zero cold-start lag.
    loaded.recognize(np.zeros(MIC_SAMPLE_RATE // 4, dtype=np.float32), sample_rate=MIC_SAMPLE_RATE)

    with _STT_LOCK:
        existing = _STT_CACHE.get(key)
        if existing is not None:
            return existing
        _STT_CACHE[key] = loaded
        return loaded


def warmup_listener(
    model: str = DEFAULT_STT_MODEL,
    quantization: str | None = DEFAULT_STT_QUANTIZATION,
) -> None:
    """Warm up Silero VAD and the ONNX STT model concurrently."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        vad_fut = pool.submit(load_vad_model)
        stt_fut = pool.submit(load_stt_model, model, quantization)
        vad_fut.result()
        stt_fut.result()


def transcribe_samples(
    samples: np.ndarray,
    sample_rate: int = MIC_SAMPLE_RATE,
    *,
    model: str = DEFAULT_STT_MODEL,
    quantization: str | None = DEFAULT_STT_QUANTIZATION,
) -> str:
    """Transcribe mono float32 ``samples`` in memory without temp files."""
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size < int(0.12 * sample_rate):
        return ""
    if float(np.max(np.abs(mono))) < 1e-4:
        return ""
    asr = load_stt_model(model, quantization)
    raw = asr.recognize(mono, sample_rate=sample_rate)
    return " ".join(str(raw).split())


class SileroFrameScorer:
    """Stateful 32 ms frame scorer backed by Silero VAD's ONNX session."""

    def __init__(self, vad_model: object | None = None) -> None:
        vad = vad_model if vad_model is not None else load_vad_model()
        self._session = vad._model
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, VAD_CONTEXT_SAMPLES), dtype=np.float32)

    def __call__(self, hop: np.ndarray) -> float:
        frame_1d = np.asarray(hop, dtype=np.float32).reshape(1, VAD_HOP_SAMPLES)
        model_in = np.concatenate((self._context, frame_1d), axis=1)
        self._context = frame_1d[:, -VAD_CONTEXT_SAMPLES:].copy()
        out, self._state = self._session.run(
            ["output", "stateN"],
            {"input": model_in, "state": self._state, "sr": [MIC_SAMPLE_RATE]},
        )
        return float(out[0, 0])


class VadSegmenter:
    """Two-stage streaming VAD: emits ``start`` for instant barge-in, then ``utterance``."""

    def __init__(
        self,
        score_frame: FrameScorer,
        *,
        sample_rate: int = MIC_SAMPLE_RATE,
        threshold: float = DEFAULT_VAD_THRESHOLD,
        neg_threshold: float | None = None,
        barge_in_boost: float = 0.12,
        min_barge_in_rms: float = 0.008,
        noise_ratio: float = 1.9,
        start_frames: int = 4,
        silence_ms: int = DEFAULT_SILENCE_MS,
        pre_roll_ms: int = 320,
        max_utterance_sec: float = 20.0,
    ) -> None:
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        self._score = score_frame
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.neg_threshold = (
            neg_threshold if neg_threshold is not None else max(0.15, threshold - 0.15)
        )
        self.barge_in_boost = barge_in_boost
        self.min_barge_in_rms = min_barge_in_rms
        self.noise_ratio = noise_ratio
        self.start_frames = max(1, start_frames)
        frame_ms = (VAD_HOP_SAMPLES * 1000.0) / sample_rate
        self.silence_frames = max(2, int(round(silence_ms / frame_ms)))
        pre_roll_frames = max(1, int(round(pre_roll_ms / frame_ms)))
        self.max_frames = max(self.silence_frames + 4, int(round((max_utterance_sec * 1000.0) / frame_ms)))

        self._remainder = np.zeros(0, dtype=np.float32)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
        self._captured: list[np.ndarray] = []
        self._speaking = False
        self._speech_run = 0
        self._silence_run = 0
        self._active_frames = 0
        # Recent non-speech levels. Onset must rise above this when the room is loud.
        self._rms_hist: deque[float] = deque(maxlen=32)

    @property
    def speaking(self) -> bool:
        return self._speaking

    @property
    def active_frames(self) -> int:
        return self._active_frames

    def captured_audio(self, *, max_seconds: float | None = None) -> np.ndarray | None:
        """Return audio captured so far for the current utterance without resetting state."""
        if not self._speaking or not self._captured:
            return None
        frames = self._captured
        if max_seconds is not None and max_seconds > 0:
            max_frames = max(1, int(round((max_seconds * self.sample_rate) / VAD_HOP_SAMPLES)))
            if len(frames) > max_frames:
                frames = frames[-max_frames:]
        return np.concatenate(frames)

    def feed(self, samples: np.ndarray, *, playback_active: bool = False) -> list[VadEvent]:
        """Consume mono float32 ``samples`` and emit any start or utterance events."""
        chunk = np.asarray(samples, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return []
        if self._remainder.size:
            chunk = np.concatenate((self._remainder, chunk))

        events: list[VadEvent] = []
        n_full = (chunk.size // VAD_HOP_SAMPLES) * VAD_HOP_SAMPLES
        self._remainder = chunk[n_full:].copy()

        for offset in range(0, n_full, VAD_HOP_SAMPLES):
            hop = chunk[offset : offset + VAD_HOP_SAMPLES].copy()
            prob = self._score(hop)
            event = self._step(hop, prob, playback_active=playback_active)
            if event is not None:
                events.append(event)
        return events

    def flush(self) -> VadEvent | None:
        """Finalize any in-progress speech when the stream closes."""
        if not self._speaking or not self._captured:
            self._reset_utterance()
            return None
        audio = np.concatenate(self._captured)
        self._reset_utterance()
        return VadEvent(kind="utterance", audio=audio)

    def reset(self) -> None:
        """Drop in-progress and pre-roll audio without emitting an utterance."""
        self._remainder = np.zeros(0, dtype=np.float32)
        self._pre_roll.clear()
        self._reset_utterance()

    def _step(
        self,
        hop: np.ndarray,
        prob: float,
        *,
        playback_active: bool,
    ) -> VadEvent | None:
        if not self._speaking:
            self._pre_roll.append(hop)
            onset_threshold = (
                min(0.92, self.threshold + self.barge_in_boost)
                if playback_active
                else self.threshold
            )
            rms = float(np.sqrt(np.mean(hop * hop)))
            floor = self._ambient_floor()
            rms_ok = rms >= floor * self.noise_ratio if floor > 0.0 else True
            if playback_active and self.min_barge_in_rms > 0.0:
                rms_ok = rms_ok and rms >= self.min_barge_in_rms

            if prob >= onset_threshold and rms_ok:
                self._speech_run += 1
                if self._speech_run >= self.start_frames:
                    self._speaking = True
                    self._captured = list(self._pre_roll)
                    self._pre_roll.clear()
                    self._speech_run = 0
                    self._silence_run = 0
                    self._active_frames = 0
                    return VadEvent(kind="start")
            else:
                self._speech_run = 0
                self._rms_hist.append(rms)
            return None

        self._captured.append(hop)
        self._active_frames += 1
        if prob < self.neg_threshold:
            self._silence_run += 1
        else:
            self._silence_run = 0

        if self._silence_run >= self.silence_frames or len(self._captured) >= self.max_frames:
            audio = np.concatenate(self._captured)
            self._reset_utterance()
            return VadEvent(kind="utterance", audio=audio)
        return None

    def _ambient_floor(self) -> float:
        if len(self._rms_hist) < 10:
            return 0.0
        levels = np.fromiter(self._rms_hist, dtype=np.float64, count=len(self._rms_hist))
        return float(np.percentile(levels, 25))

    def _reset_utterance(self) -> None:
        self._speaking = False
        self._captured = []
        self._speech_run = 0
        self._silence_run = 0
        self._active_frames = 0


def has_speech_words(text: str) -> bool:
    """Return True when ``text`` contains at least one alphanumeric word character."""
    return bool(re.search(r"[0-9A-Za-z]", text))


def normalize_transcript(text: str, names: Sequence[str] = ()) -> str:
    """Clean ASR output and repair common homophones for configured singer names."""
    cleaned = " ".join(text.split())
    if not cleaned or not names:
        return cleaned

    known = {name.lower(): name for name in names if name.strip()}
    # Special case: Parakeet often writes leading vocative "Bea," as "B." or "B,"
    if "bea" in known:
        target = known["bea"]
        cleaned = re.sub(
            r"^(?:(hey|hi|yo|wait|ok|okay)\s+)?b[.,](?=\s|$)",
            lambda m: f"{m.group(1)} {target}," if m.group(1) else f"{target},",
            cleaned,
            flags=re.IGNORECASE,
        )

    for lower_name, canonical in known.items():
        variants = _HOMOPHONES.get(lower_name, ())
        for variant in variants:
            pattern = rf"\b{re.escape(variant)}\b"
            cleaned = re.sub(pattern, canonical, cleaned, flags=re.IGNORECASE)
    return cleaned


def pick_addressed_speaker(text: str, names: Sequence[str]) -> str | None:
    """Return the singer explicitly addressed in ``text``, if unambiguous."""
    if not text or not names:
        return None
    canonical = [name for name in names if name.strip()]
    if not canonical:
        return None

    mentioned = [
        name
        for name in canonical
        if re.search(rf"\b{re.escape(name)}\b", text, flags=re.IGNORECASE)
    ]
    if len(mentioned) == 1:
        return mentioned[0]
    if len(mentioned) > 1:
        # Disambiguate "Hey Ada, tell Bea..." when one singer is clearly addressed first.
        for name in canonical:
            vocative = (
                rf"^(?:(?:hey|hi|yo|wait|ok|okay|well|so|listen)\s*,?\s+)?"
                rf"{re.escape(name)}\s*[,:!?]"
            )
            if re.search(vocative, text.strip(), flags=re.IGNORECASE):
                return name
    return None


class MicListener:
    """Continuous 16 kHz microphone listener pushing ``UserEvent``s onto an asyncio queue."""

    def __init__(
        self,
        events: asyncio.Queue[UserEvent],
        loop: asyncio.AbstractEventLoop,
        *,
        names: Sequence[str] = (),
        model: str = DEFAULT_STT_MODEL,
        quantization: str | None = DEFAULT_STT_QUANTIZATION,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        silence_ms: int = DEFAULT_SILENCE_MS,
        device: str | int | None = None,
        playback_active: Callable[[], bool] | None = None,
        mixer: object | None = None,
        voice_processing: bool = True,
        transcribe: TranscribeFn | None = None,
        score_frame: FrameScorer | None = None,
        probe_start_ms: int = DEFAULT_WORD_PROBE_START_MS,
        probe_interval_ms: int = DEFAULT_WORD_PROBE_INTERVAL_MS,
    ) -> None:
        self._events = events
        self._loop = loop
        self._names = list(names)
        self._model = model
        self._quantization = quantization
        self._vad_threshold = vad_threshold
        self._silence_ms = silence_ms
        self._device = device
        self._playback_active = playback_active or (lambda: False)
        self._mixer = mixer
        self._voice_processing = voice_processing
        self._processing: VoiceProcessingStream | None = None
        self._transcribe = transcribe or (
            lambda audio, sr: transcribe_samples(
                audio, sr, model=self._model, quantization=self._quantization
            )
        )
        self._score_frame = score_frame
        self._probe_start_ms = max(0, probe_start_ms)
        self._probe_interval_ms = max(1, probe_interval_ms)
        self._audio_q: queue.Queue[np.ndarray | None] = queue.Queue()
        self._stream: object | None = None
        self._worker: threading.Thread | None = None
        self._closed = False

    def start(self) -> None:
        if self._worker is not None:
            return
        scorer = self._score_frame or SileroFrameScorer()
        segmenter = VadSegmenter(
            scorer,
            threshold=self._vad_threshold,
            silence_ms=self._silence_ms,
        )

        self._worker = threading.Thread(
            target=self._run_worker,
            args=(segmenter,),
            name="chorus-mic-listener",
            daemon=True,
        )
        self._worker.start()
        try:
            if sys.platform == "darwin" and self._voice_processing:
                self._processing = VoiceProcessingStream(
                    self._on_samples,
                    mixer=self._mixer,  # type: ignore[arg-type]
                    device=self._device,
                )
                self._processing.start()
                return

            import sounddevice as sd

            def callback(indata: np.ndarray, _frames: int, _time: object, _status: object) -> None:
                self._on_samples(indata[:, 0])

            stream = sd.InputStream(
                samplerate=MIC_SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=VAD_HOP_SAMPLES,
                device=self._device,
                callback=callback,
            )
            self._stream = stream
            stream.start()
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._closed = True
        processing = self._processing
        self._processing = None
        if processing is not None:
            processing.close()
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        self._audio_q.put_nowait(None)
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.join(timeout=2.0)

    def __enter__(self) -> MicListener:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _emit(self, event: UserEvent) -> None:
        if self._closed:
            return
        try:
            self._loop.call_soon_threadsafe(self._events.put_nowait, event)
        except RuntimeError:
            pass

    def _on_samples(self, audio: np.ndarray) -> None:
        if self._closed:
            return
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return
        self._audio_q.put_nowait(samples.copy())

    def _run_worker(self, segmenter: VadSegmenter) -> None:
        frame_ms = (VAD_HOP_SAMPLES * 1000.0) / MIC_SAMPLE_RATE
        probe_start_frames = max(1, int(round(self._probe_start_ms / frame_ms)))
        probe_interval_frames = max(1, int(round(self._probe_interval_ms / frame_ms)))
        word_emitted = False
        next_probe_frame = probe_start_frames

        while not self._closed:
            chunk = self._audio_q.get()
            if chunk is None:
                break
            active = False
            try:
                active = bool(self._playback_active())
            except Exception:
                active = False
            for vad_event in segmenter.feed(chunk, playback_active=active):
                if vad_event.kind == "start":
                    word_emitted = False
                    next_probe_frame = probe_start_frames
                    self._emit(UserEvent("barge_in"))
                elif vad_event.kind == "utterance" and vad_event.audio is not None:
                    word_emitted = False
                    next_probe_frame = probe_start_frames
                    raw_text = self._transcribe(vad_event.audio, MIC_SAMPLE_RATE)
                    cleaned = normalize_transcript(raw_text, self._names)
                    self._emit(UserEvent("utterance", text=cleaned))

            if (
                not self._closed
                and segmenter.speaking
                and not word_emitted
                and segmenter.active_frames >= next_probe_frame
            ):
                next_probe_frame = segmenter.active_frames + probe_interval_frames
                partial_audio = segmenter.captured_audio(
                    max_seconds=DEFAULT_WORD_PROBE_WINDOW_SEC
                )
                if partial_audio is not None:
                    raw_partial = self._transcribe(partial_audio, MIC_SAMPLE_RATE)
                    cleaned_partial = normalize_transcript(raw_partial, self._names)
                    if has_speech_words(cleaned_partial):
                        word_emitted = True
                        self._emit(UserEvent("barge_in", text=cleaned_partial))


MicMode = Literal["off", "auto"]


class MicController:
    """Runtime microphone controller for Off, open-mic VAD, and hold-to-talk.

    Hold-to-talk uses the same VAD, word probe, and barge-in path as open mic.
    While the key is up the samples are muted, so nothing is transcribed and
    the singers stay on their current performance. The input device stays open
    so pressing the key does not restart capture or the playback clock.
    """

    def __init__(
        self,
        events: asyncio.Queue[UserEvent],
        loop: asyncio.AbstractEventLoop,
        *,
        names: Sequence[str] = (),
        model: str = DEFAULT_STT_MODEL,
        quantization: str | None = DEFAULT_STT_QUANTIZATION,
        vad_threshold: float = DEFAULT_VAD_THRESHOLD,
        silence_ms: int = DEFAULT_SILENCE_MS,
        device: str | int | None = None,
        playback_active: Callable[[], bool] | None = None,
        mixer: object | None = None,
        voice_processing: bool = True,
        transcribe: TranscribeFn | None = None,
        score_frame: FrameScorer | None = None,
        probe_start_ms: int = DEFAULT_WORD_PROBE_START_MS,
        probe_interval_ms: int = DEFAULT_WORD_PROBE_INTERVAL_MS,
        open_hardware: bool = True,
    ) -> None:
        self._events = events
        self._loop = loop
        self._names = list(names)
        self._model = model
        self._quantization = quantization
        self._vad_threshold = vad_threshold
        self._silence_ms = silence_ms
        self._device = device
        self._playback_active = playback_active or (lambda: False)
        self._mixer = mixer
        self._voice_processing = voice_processing
        self._custom_transcribe = transcribe is not None
        self._custom_scorer = score_frame is not None
        self._transcribe = transcribe or (
            lambda audio, sr: transcribe_samples(
                audio, sr, model=self._model, quantization=self._quantization
            )
        )
        self._score_frame = score_frame
        self._probe_start_ms = max(0, probe_start_ms)
        self._probe_interval_ms = max(1, probe_interval_ms)
        self._open_hardware = open_hardware

        self._lock = Lock()
        self._stream_lock = Lock()
        self._mode: MicMode = "off"
        self._ptt_active = False
        self._input_latched = bool(open_hardware)
        self._passive_capture = False
        self._warming = False
        self._warmed = self._custom_transcribe and self._custom_scorer
        self._error = ""
        self._audio_tap: Callable[[np.ndarray], None] | None = None
        self._closed = False

        self._processing: VoiceProcessingStream | None = None
        self._stream: object | None = None
        self._cmd_q: queue.Queue[tuple[str, np.ndarray | None]] = queue.Queue()
        self._worker = threading.Thread(
            target=self._run_worker,
            name="chorus-mic-controller",
            daemon=True,
        )
        self._worker.start()
        if self._input_latched:
            self._sync_hardware()

    def snapshot(self) -> dict[str, object]:
        """Current JSON-serializable microphone state for ``GET /state``."""
        with self._lock:
            return {
                "mode": self._mode,
                "ptt_active": self._ptt_active,
                "warming": self._warming,
                "error": self._error,
            }

    def set_mode(self, mode: str) -> dict[str, object]:
        """Switch runtime microphone mode between ``'off'`` and ``'auto'``."""
        cleaned = mode.strip().lower()
        if cleaned not in ("off", "auto"):
            raise ValueError(f"unknown mic mode {mode!r}; expected 'off' or 'auto'")
        target: MicMode = "auto" if cleaned == "auto" else "off"
        with self._lock:
            if self._closed:
                closed = True
            else:
                closed = False
                prev = self._mode
                self._mode = target
                if target == "off":
                    self._error = ""
                if prev != target:
                    self._cmd_q.put_nowait(("reset_vad", None))
        if closed:
            return self.snapshot()
        if target == "auto":
            self._ensure_warm_async()
        self._sync_hardware()
        return self.snapshot()

    def set_ptt(self, active: bool) -> dict[str, object]:
        """Open or mute hold-to-talk. While held, audio follows the open-mic VAD path."""
        want = bool(active)
        with self._lock:
            if self._closed:
                closed = True
            else:
                closed = False
                if self._ptt_active != want:
                    self._ptt_active = want
                    if want:
                        self._input_latched = True
                        self._cmd_q.put_nowait(("ptt_start", None))
                    else:
                        self._cmd_q.put_nowait(("ptt_stop", None))
        if closed:
            return self.snapshot()
        if want:
            self._ensure_warm_async()
        self._sync_hardware()
        return self.snapshot()

    def set_audio_tap(
        self,
        tap: Callable[[np.ndarray], None] | None,
        *,
        passive_capture: bool = False,
    ) -> None:
        """Attach or remove a 16 kHz mono tap (used when recording user mic to MP4)."""
        with self._lock:
            self._audio_tap = tap
            self._passive_capture = bool(passive_capture and tap is not None)
        self._sync_hardware()

    def feed_samples(self, audio: np.ndarray) -> None:
        """Inject mono 16 kHz float32 samples directly (for hardware callbacks or tests)."""
        self._on_samples(audio)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._mode = "off"
            self._ptt_active = False
            self._input_latched = False
            self._passive_capture = False
            self._audio_tap = None
        self._sync_hardware()
        self._cmd_q.put_nowait(("stop", None))
        if self._worker.is_alive() and self._worker is not threading.current_thread():
            self._worker.join(timeout=2.0)

    def _ensure_warm_async(self) -> None:
        with self._lock:
            if self._warmed or self._warming or self._closed:
                return
            self._warming = True

        def _warm() -> None:
            err = ""
            try:
                if not self._custom_scorer and not self._custom_transcribe:
                    warmup_listener(self._model, self._quantization)
                elif not self._custom_scorer:
                    load_vad_model()
                elif not self._custom_transcribe:
                    load_stt_model(self._model, self._quantization)
            except Exception as exc:
                err = str(exc)
            with self._lock:
                self._warming = False
                if err:
                    self._error = err
                else:
                    self._warmed = True

        threading.Thread(target=_warm, name="chorus-mic-warmup", daemon=True).start()

    def _sync_hardware(self) -> None:
        if not self._open_hardware:
            return
        with self._stream_lock:
            with self._lock:
                want_open = (not self._closed) and (
                    self._mode == "auto"
                    or self._ptt_active
                    or self._passive_capture
                    or self._input_latched
                )
            is_open = self._processing is not None or self._stream is not None
            if want_open and not is_open:
                try:
                    self._start_hardware_locked()
                    with self._lock:
                        self._error = ""
                except Exception as exc:
                    self._stop_hardware_locked()
                    with self._lock:
                        self._error = str(exc)
                        self._mode = "off"
                        self._ptt_active = False
            elif not want_open and is_open:
                self._stop_hardware_locked()

    def _start_hardware_locked(self) -> None:
        if sys.platform == "darwin" and self._voice_processing:
            try:
                proc = VoiceProcessingStream(
                    self._on_samples,
                    mixer=self._mixer,  # type: ignore[arg-type]
                    device=self._device,
                )
                proc.start()
                self._processing = proc
                return
            except OSError:
                # Fall back to standard PortAudio InputStream when VoiceProcessingIO is unavailable.
                self._processing = None

        import sounddevice as sd

        def callback(indata: np.ndarray, _frames: int, _time: object, _status: object) -> None:
            self._on_samples(indata[:, 0])

        stream = sd.InputStream(
            samplerate=MIC_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=VAD_HOP_SAMPLES,
            device=self._device,
            callback=callback,
        )
        self._stream = stream
        stream.start()

    def _stop_hardware_locked(self) -> None:
        processing = self._processing
        self._processing = None
        if processing is not None:
            processing.close()
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def _emit(self, event: UserEvent) -> None:
        with self._lock:
            if self._closed:
                return
        try:
            self._loop.call_soon_threadsafe(self._events.put_nowait, event)
        except RuntimeError:
            pass

    def _on_samples(self, audio: np.ndarray) -> None:
        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return
        copied = samples.copy()
        with self._lock:
            if self._closed:
                return
            tap = self._audio_tap
            # Queue under the same lock as mode/PTT changes so a mute cannot
            # land in front of samples that were captured while the mic was open.
            if self._mode == "auto" or self._ptt_active:
                self._cmd_q.put_nowait(("audio", copied))
        if tap is not None:
            try:
                tap(copied)
            except Exception:
                pass

    def _emit_transcript(self, audio: np.ndarray) -> None:
        raw_text = self._transcribe(audio, MIC_SAMPLE_RATE) if audio.size else ""
        cleaned = normalize_transcript(raw_text, self._names)
        self._emit(UserEvent("utterance", text=cleaned, source="mic"))

    def _make_segmenter(self) -> VadSegmenter:
        scorer = self._score_frame or SileroFrameScorer()
        return VadSegmenter(
            scorer,
            threshold=self._vad_threshold,
            silence_ms=self._silence_ms,
        )

    def _run_worker(self) -> None:
        frame_ms = (VAD_HOP_SAMPLES * 1000.0) / MIC_SAMPLE_RATE
        probe_start_frames = max(1, int(round(self._probe_start_ms / frame_ms)))
        probe_interval_frames = max(1, int(round(self._probe_interval_ms / frame_ms)))
        segmenter: VadSegmenter | None = None
        word_emitted = False
        next_probe_frame = probe_start_frames

        while True:
            kind, payload = self._cmd_q.get()
            if kind == "stop":
                break
            if kind == "reset_vad":
                if segmenter is not None:
                    segmenter.flush()
                word_emitted = False
                next_probe_frame = probe_start_frames
                continue
            if kind == "ptt_start":
                with self._lock:
                    auto_mode = self._mode == "auto"
                # Open mic is already running this segmenter; don't discard it.
                if not auto_mode and segmenter is not None:
                    segmenter.reset()
                    word_emitted = False
                    next_probe_frame = probe_start_frames
                continue
            if kind == "ptt_stop":
                with self._lock:
                    auto_mode = self._mode == "auto"
                if auto_mode or segmenter is None:
                    continue
                flushed = segmenter.flush()
                word_emitted = False
                next_probe_frame = probe_start_frames
                if flushed is not None and flushed.audio is not None:
                    self._emit_transcript(flushed.audio)
                continue

            if kind != "audio" or payload is None:
                continue

            if segmenter is None:
                try:
                    segmenter = self._make_segmenter()
                except Exception as exc:
                    with self._lock:
                        self._error = str(exc)
                        self._mode = "off"
                    continue

            active = False
            try:
                active = bool(self._playback_active())
            except Exception:
                active = False

            for vad_event in segmenter.feed(payload, playback_active=active):
                if vad_event.kind == "start":
                    word_emitted = False
                    next_probe_frame = probe_start_frames
                    self._emit(UserEvent("barge_in", source="mic"))
                elif vad_event.kind == "utterance" and vad_event.audio is not None:
                    word_emitted = False
                    next_probe_frame = probe_start_frames
                    self._emit_transcript(vad_event.audio)

            if (
                not self._closed
                and segmenter.speaking
                and not word_emitted
                and segmenter.active_frames >= next_probe_frame
            ):
                next_probe_frame = segmenter.active_frames + probe_interval_frames
                partial_audio = segmenter.captured_audio(
                    max_seconds=DEFAULT_WORD_PROBE_WINDOW_SEC
                )
                if partial_audio is not None:
                    raw_partial = self._transcribe(partial_audio, MIC_SAMPLE_RATE)
                    cleaned_partial = normalize_transcript(raw_partial, self._names)
                    if has_speech_words(cleaned_partial):
                        word_emitted = True
                        self._emit(UserEvent("barge_in", text=cleaned_partial, source="mic"))

