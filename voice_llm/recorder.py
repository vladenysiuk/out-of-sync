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
        self._chorus_blocks: list[tuple[np.ndarray, int]] = []
        self._mic_blocks: list[np.ndarray] = []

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

    def _on_mixer_block(self, block: np.ndarray, sample_rate: int) -> None:
        with self._lock:
            if not self._recording:
                return
            self._chorus_blocks.append((np.asarray(block, dtype=np.float32).copy(), int(sample_rate)))

    def _on_mic_samples(self, samples: np.ndarray) -> None:
        with self._lock:
            if not self._recording or not self._include_mic:
                return
            self._mic_blocks.append(np.asarray(samples, dtype=np.float32).reshape(-1).copy())

    def finish(self, video_bytes: bytes, *, mime_type: str = "video/webm") -> dict[str, object]:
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
            chorus_blocks = list(self._chorus_blocks)
            mic_blocks = list(self._mic_blocks)
            self._recording = False
            self._include_mic = False
            self._take_id = ""
            self._started_at = 0.0
            self._chorus_blocks = []
            self._mic_blocks = []
            mixer = self._mixer
            mic = self._mic

        if was_recording:
            if mixer is not None and hasattr(mixer, "set_audio_tap"):
                mixer.set_audio_tap(None)
            if mic is not None and hasattr(mic, "set_audio_tap"):
                mic.set_audio_tap(None, passive_capture=False)

        elapsed = max(0.3, ((time.monotonic() - started_at) + 0.25) if started_at > 0 else 1.0)
        mix = self._build_stereo_mix(chorus_blocks, mic_blocks if include_mic else [], elapsed)

        folder = self._ensure_dir()
        ext = ".mp4" if "mp4" in mime_type.lower() else ".webm"
        tmp_vid = folder / f".tmp_{take_id}_in{ext}"
        tmp_wav = folder / f".tmp_{take_id}_in.wav"
        out_name = f"chorus_{take_id}.mp4"
        out_mp4 = folder / out_name

        try:
            tmp_vid.write_bytes(video_bytes)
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

    def _build_stereo_mix(
        self,
        chorus_blocks: list[tuple[np.ndarray, int]],
        mic_blocks: list[np.ndarray],
        min_duration_sec: float,
    ) -> np.ndarray:
        min_frames = max(1, int(round(min_duration_sec * RECORDING_SAMPLE_RATE)))
        if chorus_blocks:
            resampled = [
                _resample_stereo(block, sr, RECORDING_SAMPLE_RATE)
                for block, sr in chorus_blocks
                if block.size > 0
            ]
            chorus_stereo = (
                np.vstack(resampled)
                if resampled
                else np.zeros((min_frames, 2), dtype=np.float32)
            )
        else:
            chorus_stereo = np.zeros((min_frames, 2), dtype=np.float32)

        if chorus_stereo.shape[0] < min_frames:
            pad = np.zeros((min_frames - chorus_stereo.shape[0], 2), dtype=np.float32)
            chorus_stereo = np.vstack((chorus_stereo, pad))

        if mic_blocks:
            mic_mono_16k = np.concatenate(mic_blocks)
            mic_48k = _resample_linear_1d(mic_mono_16k, MIC_SAMPLE_RATE, RECORDING_SAMPLE_RATE)
            target_len = max(chorus_stereo.shape[0], mic_48k.size)
            if chorus_stereo.shape[0] < target_len:
                chorus_stereo = np.vstack(
                    (
                        chorus_stereo,
                        np.zeros((target_len - chorus_stereo.shape[0], 2), dtype=np.float32),
                    )
                )
            n = min(target_len, mic_48k.size)
            chorus_stereo[:n, 0] += mic_48k[:n] * 0.85
            chorus_stereo[:n, 1] += mic_48k[:n] * 0.85
            np.tanh(chorus_stereo * 0.92, out=chorus_stereo)

        return np.clip(chorus_stereo, -1.0, 1.0)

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
