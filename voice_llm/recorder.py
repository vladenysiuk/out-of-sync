"""Synced Stage video + Python stereo audio recorder & ffmpeg H.264/AAC MP4 muxer."""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
import uuid
import wave
from pathlib import Path
from typing import Any

import numpy as np

from voice_llm.listen import MIC_SAMPLE_RATE

RECORDING_SAMPLE_RATE = 48000
_SAFE_RECORDING_RE = re.compile(r"^chorus_[A-Za-z0-9_.-]+\.mp4$")


def find_ffmpeg() -> str | None:
    """Locate ``ffmpeg`` on PATH or standard macOS/Linux package prefixes."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"):
        if Path(candidate).is_file():
            return candidate
    return None


def _resample_linear_1d(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0 or src_rate == dst_rate or src_rate <= 0 or dst_rate <= 0:
        return mono
    dst_len = max(1, int(round(mono.size * (dst_rate / float(src_rate)))))
    if mono.size == 1:
        return np.full(dst_len, float(mono[0]), dtype=np.float32)
    src_x = np.linspace(0.0, 1.0, num=mono.size, endpoint=True)
    dst_x = np.linspace(0.0, 1.0, num=dst_len, endpoint=True)
    return np.interp(dst_x, src_x, mono).astype(np.float32)


def _resample_stereo(stereo: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    arr = np.asarray(stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack((arr, arr))
    if arr.shape[0] == 0 or src_rate == dst_rate:
        return arr
    left = _resample_linear_1d(arr[:, 0], src_rate, dst_rate)
    right = _resample_linear_1d(arr[:, 1], src_rate, dst_rate)
    return np.column_stack((left, right))


_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_TIMELINE_GAP_SEC = 0.05


def probe_media_duration(ffmpeg_bin: str, path: Path) -> float | None:
    """Return the container duration in seconds, or None when ffmpeg cannot read it."""
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", str(path), "-f", "null", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
    )
    text = proc.stderr.decode("utf-8", errors="replace")
    match = _DURATION_RE.search(text)
    if match is None:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def _timeline_stereo(
    spans: list[tuple[np.ndarray, float]],
    *,
    gap_break: float = _TIMELINE_GAP_SEC,
) -> tuple[np.ndarray, float]:
    """Concatenate 48 kHz stereo spans, inserting silence only for real time gaps.

    Blocks produced faster than realtime (tests, or a callback catching up)
    are glued so a burst of samples is not stacked on one instant.
    """
    usable: list[tuple[np.ndarray, float]] = []
    for block, t0 in spans:
        arr = np.asarray(block, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.column_stack((arr, arr))
        if arr.shape[0] == 0:
            continue
        usable.append((arr, float(t0)))
    usable.sort(key=lambda item: item[1])
    if not usable:
        return np.zeros((0, 2), dtype=np.float32), 0.0

    origin = usable[0][1]
    pieces: list[np.ndarray] = []
    cursor = origin
    for arr, t0 in usable:
        dur = arr.shape[0] / float(RECORDING_SAMPLE_RATE)
        if t0 > cursor + gap_break:
            pad = int(round((t0 - cursor) * RECORDING_SAMPLE_RATE))
            if pad > 0:
                pieces.append(np.zeros((pad, 2), dtype=np.float32))
            cursor = t0
        pieces.append(arr)
        cursor += dur
    return np.vstack(pieces), origin


def _timeline_mono(
    spans: list[tuple[np.ndarray, float]],
    sample_rate: int,
    *,
    gap_break: float = _TIMELINE_GAP_SEC,
) -> tuple[np.ndarray, float]:
    """Concatenate mono spans at ``sample_rate``, inserting silence for real gaps."""
    usable: list[tuple[np.ndarray, float]] = []
    for block, t0 in spans:
        arr = np.asarray(block, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            continue
        usable.append((arr, float(t0)))
    usable.sort(key=lambda item: item[1])
    if not usable:
        return np.zeros(0, dtype=np.float32), 0.0

    origin = usable[0][1]
    pieces: list[np.ndarray] = []
    cursor = origin
    rate = float(sample_rate)
    for arr, t0 in usable:
        dur = arr.size / rate
        if t0 > cursor + gap_break:
            pad = int(round((t0 - cursor) * rate))
            if pad > 0:
                pieces.append(np.zeros(pad, dtype=np.float32))
            cursor = t0
        pieces.append(arr)
        cursor += dur
    return np.concatenate(pieces), origin


def _place_stereo(out: np.ndarray, stereo: np.ndarray, t0: float, origin: float) -> None:
    """Add ``stereo`` onto ``out`` at ``t0`` relative to ``origin`` (seconds)."""
    if stereo.size == 0 or out.shape[0] == 0:
        return
    start = int(round((t0 - origin) * RECORDING_SAMPLE_RATE))
    data = stereo
    if start < 0:
        skip = -start
        if skip >= data.shape[0]:
            return
        data = data[skip:]
        start = 0
    if start >= out.shape[0] or data.shape[0] == 0:
        return
    count = min(data.shape[0], out.shape[0] - start)
    out[start : start + count] += data[:count]


def assemble_recording(
    chorus: list[tuple[np.ndarray, int, float, float]],
    mic: list[tuple[np.ndarray, float]],
    *,
    video_origin: float,
    duration: float,
    mic_gain: float = 0.85,
) -> np.ndarray:
    """Mix timestamped chorus and mic spans onto one stereo timeline of ``duration`` seconds.

    ``chorus`` items are ``(stereo, sample_rate, t0, speaker_delay)``. ``t0`` is the
    monotonic time the block was mixed; ``speaker_delay`` is the output latency so
    the file matches mouths, which are drawn when the speakers actually sound.
    ``mic`` items are ``(mono_16k, t0)`` and stay on the capture clock, which is
    when the camera sees the speaker.
    """
    frames = max(1, int(round(max(0.0, duration) * RECORDING_SAMPLE_RATE)))
    out = np.zeros((frames, 2), dtype=np.float32)

    chorus_spans: list[tuple[np.ndarray, float]] = []
    for block, sample_rate, t0, delay in chorus:
        stereo = _resample_stereo(block, int(sample_rate), RECORDING_SAMPLE_RATE)
        if stereo.shape[0] == 0:
            continue
        chorus_spans.append((stereo, float(t0) + max(0.0, float(delay))))
    chorus_buf, chorus_t0 = _timeline_stereo(chorus_spans)
    if chorus_buf.shape[0]:
        _place_stereo(out, chorus_buf, chorus_t0, video_origin)

    mic_buf, mic_t0 = _timeline_mono(mic, MIC_SAMPLE_RATE)
    if mic_buf.size:
        mic_48 = _resample_linear_1d(mic_buf, MIC_SAMPLE_RATE, RECORDING_SAMPLE_RATE)
        placed = np.column_stack((mic_48, mic_48)) * float(mic_gain)
        _place_stereo(out, placed, mic_t0, video_origin)
        np.tanh(out * 0.92, out=out)
    return np.clip(out, -1.0, 1.0)


def write_stereo_wav(path: Path, stereo: np.ndarray, sample_rate: int = RECORDING_SAMPLE_RATE) -> None:
    """Write float32 stereo ``(N, 2)`` PCM in ``[-1, 1]`` to 16-bit WAV."""
    arr = np.asarray(stereo, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.column_stack((arr, arr))
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


class StageRecorder:
    """Captures ``VoiceMixer`` stereo PCM + optional ``MicController`` audio and muxes MP4."""

    def __init__(self, recordings_dir: Path | None = None) -> None:
        self._dir = recordings_dir
        self._lock = threading.Lock()
        self._mixer: Any = None
        self._mic: Any = None
        self._recording = False
        self._include_mic = False
        self._take_id = ""
        self._started_at = 0.0
        self._video_lead_ms = 0.0
        self._chorus_blocks: list[tuple[np.ndarray, int, float, float]] = []
        self._mic_blocks: list[tuple[np.ndarray, float]] = []

    def bind(self, *, mixer: Any = None, mic: Any = None) -> None:
        with self._lock:
            if mixer is not None:
                self._mixer = mixer
            if mic is not None:
                self._mic = mic

    def _ensure_dir(self) -> Path:
        folder = (
            self._dir.expanduser()
            if self._dir is not None
            else Path.cwd() / "recordings"
        )
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def snapshot(self) -> dict[str, object]:
        with self._lock:
            recording = self._recording
            include_mic = self._include_mic
            take_id = self._take_id
            started = self._started_at
        elapsed = round(max(0.0, time.monotonic() - started), 2) if recording and started > 0 else 0.0
        return {
            "recording": recording,
            "include_mic": include_mic,
            "take_id": take_id,
            "elapsed_sec": elapsed,
            "ffmpeg_available": find_ffmpeg() is not None,
        }

    def start(self, *, include_mic: bool = False) -> dict[str, object]:
        self.cancel()
        take_id = f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        with self._lock:
            self._recording = True
            self._include_mic = bool(include_mic)
            self._take_id = take_id
            self._started_at = time.monotonic()
            self._video_lead_ms = 0.0
            self._chorus_blocks = []
            self._mic_blocks = []
            mixer = self._mixer
            mic = self._mic
        if mixer is not None and hasattr(mixer, "set_audio_tap"):
            mixer.set_audio_tap(self._on_mixer_block)
        if include_mic and mic is not None and hasattr(mic, "set_audio_tap"):
            mic.set_audio_tap(self._on_mic_samples, passive_capture=True)
        return self.snapshot()

    def cancel(self) -> dict[str, object]:
        with self._lock:
            was_rec = self._recording
            self._recording = False
            self._include_mic = False
            self._take_id = ""
            self._started_at = 0.0
            self._video_lead_ms = 0.0
            self._chorus_blocks = []
            self._mic_blocks = []
            mixer = self._mixer
            mic = self._mic
        if was_rec:
            if mixer is not None and hasattr(mixer, "set_audio_tap"):
                mixer.set_audio_tap(None)
            if mic is not None and hasattr(mic, "set_audio_tap"):
                mic.set_audio_tap(None, passive_capture=False)
        return self.snapshot()

    def note_video_lead(self, lead_ms: float) -> None:
        """Remember how long audio ran before the browser's first video frame."""
        try:
            lead = float(lead_ms)
        except (TypeError, ValueError):
            return
        with self._lock:
            if self._recording:
                self._video_lead_ms = min(3000.0, max(0.0, lead))

    def _on_mixer_block(self, block: np.ndarray, sample_rate: int) -> None:
        arr = np.asarray(block, dtype=np.float32).copy()
        frames = int(arr.shape[0])
        sr = int(sample_rate)
        dur = frames / float(sr) if sr > 0 else 0.0
        t_end = time.monotonic()
        delay = 0.0
        mixer = self._mixer
        if mixer is not None and hasattr(mixer, "output_latency"):
            try:
                delay = max(0.0, float(mixer.output_latency()))
            except Exception:
                delay = 0.0
        with self._lock:
            if not self._recording:
                return
            self._chorus_blocks.append((arr, sr, t_end - dur, delay))

    def _on_mic_samples(self, samples: np.ndarray) -> None:
        mono = np.asarray(samples, dtype=np.float32).reshape(-1).copy()
        dur = mono.size / float(MIC_SAMPLE_RATE) if MIC_SAMPLE_RATE > 0 else 0.0
        t_end = time.monotonic()
        with self._lock:
            if not self._recording or not self._include_mic:
                return
            self._mic_blocks.append((mono, t_end - dur))

    def finish(
        self,
        video_bytes: bytes,
        *,
        mime_type: str = "video/webm",
        lead_ms: float | None = None,
    ) -> dict[str, object]:
        if not video_bytes:
            self.cancel()
            raise ValueError("recorded video payload is empty")
        ffmpeg_bin = find_ffmpeg()
        if ffmpeg_bin is None:
            self.cancel()
            raise RuntimeError("ffmpeg is not installed or not found on PATH")

        with self._lock:
            was_recording = self._recording
            include_mic = self._include_mic
            take_id = self._take_id or f"{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
            started_at = self._started_at
            stored_lead = self._video_lead_ms
            chorus_blocks = list(self._chorus_blocks)
            mic_blocks = list(self._mic_blocks)
            self._recording = False
            self._include_mic = False
            self._take_id = ""
            self._started_at = 0.0
            self._video_lead_ms = 0.0
            self._chorus_blocks = []
            self._mic_blocks = []
            mixer = self._mixer
            mic = self._mic

        if was_recording:
            if mixer is not None and hasattr(mixer, "set_audio_tap"):
                mixer.set_audio_tap(None)
            if mic is not None and hasattr(mic, "set_audio_tap"):
                mic.set_audio_tap(None, passive_capture=False)

        chosen_lead = stored_lead if lead_ms is None else lead_ms
        try:
            lead_sec = min(3.0, max(0.0, float(chosen_lead) / 1000.0))
        except (TypeError, ValueError):
            lead_sec = 0.0
        video_origin = (started_at + lead_sec) if started_at > 0 else 0.0

        folder = self._ensure_dir()
        ext = ".mp4" if "mp4" in mime_type.lower() else ".webm"
        tmp_vid = folder / f".tmp_{take_id}_in{ext}"
        tmp_wav = folder / f".tmp_{take_id}_in.wav"
        out_name = f"chorus_{take_id}.mp4"
        out_mp4 = folder / out_name

        try:
            tmp_vid.write_bytes(video_bytes)
            duration = probe_media_duration(ffmpeg_bin, tmp_vid)
            if duration is None or duration < 0.05:
                duration = max(0.3, (time.monotonic() - video_origin) if started_at > 0 else 1.0)
            mix = assemble_recording(
                chorus_blocks,
                mic_blocks if include_mic else [],
                video_origin=video_origin,
                duration=duration,
            )
            write_stereo_wav(tmp_wav, mix, sample_rate=RECORDING_SAMPLE_RATE)
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                str(tmp_vid),
                "-i",
                str(tmp_wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "veryfast",
                "-crf",
                "20",
                "-r",
                "30",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ac",
                "2",
                "-ar",
                str(RECORDING_SAMPLE_RATE),
                "-movflags",
                "+faststart",
                "-shortest",
                str(out_mp4),
            ]
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=90,
                check=False,
            )
            if proc.returncode != 0 or not out_mp4.is_file():
                err_tail = proc.stderr.decode("utf-8", errors="replace")[-400:]
                raise RuntimeError(f"ffmpeg mux failed: {err_tail.strip()}")
        finally:
            tmp_vid.unlink(missing_ok=True)
            tmp_wav.unlink(missing_ok=True)

        size_bytes = out_mp4.stat().st_size
        return {
            "filename": out_name,
            "url": f"/recordings/{out_name}",
            "size_bytes": size_bytes,
            "duration_sec": round(mix.shape[0] / float(RECORDING_SAMPLE_RATE), 2),
            "recorder": self.snapshot(),
        }

    def read_recording(self, filename: str) -> bytes:
        if not _SAFE_RECORDING_RE.match(filename):
            raise FileNotFoundError(f"invalid recording filename {filename!r}")
        folder = self._ensure_dir().resolve()
        target = (folder / filename).resolve()
        if target.parent != folder or not target.is_file():
            raise FileNotFoundError(f"recording {filename!r} not found")
        return target.read_bytes()

    def delete_recording(self, filename: str) -> bool:
        if not _SAFE_RECORDING_RE.match(filename):
            raise ValueError(f"invalid recording filename {filename!r}")
        folder = self._ensure_dir().resolve()
        target = (folder / filename).resolve()
        if target.parent != folder:
            raise ValueError(f"invalid recording filename {filename!r}")
        if not target.is_file():
            return False
        target.unlink(missing_ok=True)
        return True
