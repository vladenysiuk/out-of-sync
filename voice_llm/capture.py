"""Microphone capture through macOS VoiceProcessingIO.

The chorus plays from the same laptop that is listening. VoiceProcessingIO is
the CoreAudio unit FaceTime uses: playback and the microphone share one clock,
and the unit removes the speakers from the mic. Room noise is attenuated in
that same uplink. The captured stream is then brought down to 16 kHz for VAD.
"""

from __future__ import annotations

import ctypes
import math
import queue
import sys
import threading
from collections.abc import Callable
from typing import Protocol

import numpy as np
from scipy import signal

MIC_RATE = 16000
_MAX_FRAMES = 8192
_CAPTURE_QUEUE = 128

_AUDIO_TOOLBOX: object | None = None
_CORE_AUDIO: object | None = None
_CORE_FOUNDATION: object | None = None


class _MixerOutput(Protocol):
    sample_rate: int
    device_name: str

    def mix_block(self, frames: int) -> np.ndarray: ...

    def suspend_hardware_stream(
        self,
        *,
        sample_rate: int,
        device_name: str,
        latency: float | None = None,
    ) -> None: ...

    def resume_hardware_stream(self) -> None: ...


def _fourcc(code: str) -> int:
    raw = code.encode("ascii")
    return (raw[0] << 24) | (raw[1] << 16) | (raw[2] << 8) | raw[3]


class AudioComponentDescription(ctypes.Structure):
    _fields_ = [
        ("componentType", ctypes.c_uint32),
        ("componentSubType", ctypes.c_uint32),
        ("componentManufacturer", ctypes.c_uint32),
        ("componentFlags", ctypes.c_uint32),
        ("componentFlagsMask", ctypes.c_uint32),
    ]


class AudioStreamBasicDescription(ctypes.Structure):
    _fields_ = [
        ("mSampleRate", ctypes.c_double),
        ("mFormatID", ctypes.c_uint32),
        ("mFormatFlags", ctypes.c_uint32),
        ("mBytesPerPacket", ctypes.c_uint32),
        ("mFramesPerPacket", ctypes.c_uint32),
        ("mBytesPerFrame", ctypes.c_uint32),
        ("mChannelsPerFrame", ctypes.c_uint32),
        ("mBitsPerChannel", ctypes.c_uint32),
        ("mReserved", ctypes.c_uint32),
    ]


class AudioBuffer(ctypes.Structure):
    _fields_ = [
        ("mNumberChannels", ctypes.c_uint32),
        ("mDataByteSize", ctypes.c_uint32),
        ("mData", ctypes.c_void_p),
    ]


class AudioBufferList(ctypes.Structure):
    _fields_ = [
        ("mNumberBuffers", ctypes.c_uint32),
        ("mBuffers", AudioBuffer * 1),
    ]


class AudioObjectPropertyAddress(ctypes.Structure):
    _fields_ = [
        ("mSelector", ctypes.c_uint32),
        ("mScope", ctypes.c_uint32),
        ("mElement", ctypes.c_uint32),
    ]


class AUVoiceIOOtherAudioDuckingConfiguration(ctypes.Structure):
    _fields_ = [
        ("mEnableAdvancedDucking", ctypes.c_uint8),
        ("mDuckingLevel", ctypes.c_uint32),
    ]


_RENDER_CALLBACK = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.POINTER(ctypes.c_uint32),
    ctypes.c_void_p,
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.POINTER(AudioBufferList),
)


class AURenderCallbackStruct(ctypes.Structure):
    _fields_ = [
        ("inputProc", _RENDER_CALLBACK),
        ("inputProcRefCon", ctypes.c_void_p),
    ]


def _frameworks() -> tuple[ctypes.CDLL, ctypes.CDLL, ctypes.CDLL]:
    global _AUDIO_TOOLBOX, _CORE_AUDIO, _CORE_FOUNDATION
    if _AUDIO_TOOLBOX is None:
        audio_toolbox = ctypes.CDLL("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox")
        core_audio = ctypes.CDLL("/System/Library/Frameworks/CoreAudio.framework/CoreAudio")
        core_foundation = ctypes.CDLL(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )
        _bind_audio(audio_toolbox, core_audio, core_foundation)
        _AUDIO_TOOLBOX = audio_toolbox
        _CORE_AUDIO = core_audio
        _CORE_FOUNDATION = core_foundation
    assert _AUDIO_TOOLBOX is not None and _CORE_AUDIO is not None and _CORE_FOUNDATION is not None
    return _AUDIO_TOOLBOX, _CORE_AUDIO, _CORE_FOUNDATION


def _bind_audio(audio_toolbox: ctypes.CDLL, core_audio: ctypes.CDLL, core_foundation: ctypes.CDLL) -> None:
    audio_toolbox.AudioComponentFindNext.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(AudioComponentDescription),
    ]
    audio_toolbox.AudioComponentFindNext.restype = ctypes.c_void_p
    audio_toolbox.AudioComponentInstanceNew.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    audio_toolbox.AudioComponentInstanceNew.restype = ctypes.c_int32
    audio_toolbox.AudioComponentInstanceDispose.argtypes = [ctypes.c_void_p]
    audio_toolbox.AudioComponentInstanceDispose.restype = ctypes.c_int32
    audio_toolbox.AudioUnitSetProperty.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    audio_toolbox.AudioUnitSetProperty.restype = ctypes.c_int32
    audio_toolbox.AudioUnitInitialize.argtypes = [ctypes.c_void_p]
    audio_toolbox.AudioUnitInitialize.restype = ctypes.c_int32
    audio_toolbox.AudioUnitUninitialize.argtypes = [ctypes.c_void_p]
    audio_toolbox.AudioUnitUninitialize.restype = ctypes.c_int32
    audio_toolbox.AudioOutputUnitStart.argtypes = [ctypes.c_void_p]
    audio_toolbox.AudioOutputUnitStart.restype = ctypes.c_int32
    audio_toolbox.AudioOutputUnitStop.argtypes = [ctypes.c_void_p]
    audio_toolbox.AudioOutputUnitStop.restype = ctypes.c_int32
    audio_toolbox.AudioUnitRender.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(AudioBufferList),
    ]
    audio_toolbox.AudioUnitRender.restype = ctypes.c_int32

    core_audio.AudioObjectGetPropertyData.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
    ]
    core_audio.AudioObjectGetPropertyData.restype = ctypes.c_int32
    core_audio.AudioObjectGetPropertyDataSize.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    core_audio.AudioObjectGetPropertyDataSize.restype = ctypes.c_int32

    core_foundation.CFStringGetCString.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_long,
        ctypes.c_uint32,
    ]
    core_foundation.CFStringGetCString.restype = ctypes.c_bool
    core_foundation.CFRelease.argtypes = [ctypes.c_void_p]


def _status(status: int, action: str) -> None:
    if status != 0:
        raise OSError(status, f"{action} failed ({status})")


def _property_address(selector: str, scope: str) -> AudioObjectPropertyAddress:
    return AudioObjectPropertyAddress(_fourcc(selector), _fourcc(scope), 0)


def _object_name(core_audio: ctypes.CDLL, core_foundation: ctypes.CDLL, object_id: int) -> str:
    address = _property_address("lnam", "glob")
    name_ref = ctypes.c_void_p()
    size = ctypes.c_uint32(ctypes.sizeof(name_ref))
    status = core_audio.AudioObjectGetPropertyData(
        object_id,
        ctypes.byref(address),
        0,
        None,
        ctypes.byref(size),
        ctypes.byref(name_ref),
    )
    if status != 0 or not name_ref.value:
        return ""
    raw = ctypes.create_string_buffer(512)
    ok = core_foundation.CFStringGetCString(name_ref, raw, 512, 0x08000100)
    core_foundation.CFRelease(name_ref)
    if not ok:
        return ""
    return raw.value.decode("utf-8", errors="replace")


def _default_output_device() -> tuple[int, str]:
    _audio_toolbox, core_audio, core_foundation = _frameworks()
    address = _property_address("dOut", "glob")
    device_id = ctypes.c_uint32(0)
    size = ctypes.c_uint32(ctypes.sizeof(device_id))
    status = core_audio.AudioObjectGetPropertyData(
        1,
        ctypes.byref(address),
        0,
        None,
        ctypes.byref(size),
        ctypes.byref(device_id),
    )
    if status != 0 or device_id.value == 0:
        return 0, ""
    return int(device_id.value), _object_name(core_audio, core_foundation, int(device_id.value))


def _device_frame_latency(device_id: int, sample_rate: int) -> float:
    """Seconds of CoreAudio output latency and safety offset, when reported."""
    if device_id <= 0 or sample_rate <= 0:
        return 0.0
    _audio_toolbox, core_audio, _core_foundation = _frameworks()
    frames = 0
    for selector in ("ltnc", "saft"):
        address = _property_address(selector, "outp")
        count = ctypes.c_uint32(0)
        size = ctypes.c_uint32(ctypes.sizeof(count))
        status = core_audio.AudioObjectGetPropertyData(
            device_id,
            ctypes.byref(address),
            0,
            None,
            ctypes.byref(size),
            ctypes.byref(count),
        )
        if status == 0:
            frames += int(count.value)
    return frames / float(sample_rate)


def _input_devices() -> list[tuple[int, str]]:
    """CoreAudio devices that publish at least one input channel."""
    _audio_toolbox, core_audio, core_foundation = _frameworks()
    address = _property_address("dev#", "glob")
    size = ctypes.c_uint32(0)
    status = core_audio.AudioObjectGetPropertyDataSize(1, ctypes.byref(address), 0, None, ctypes.byref(size))
    if status != 0 or size.value < 4:
        return []
    count = size.value // ctypes.sizeof(ctypes.c_uint32)
    identifiers = (ctypes.c_uint32 * count)()
    status = core_audio.AudioObjectGetPropertyData(
        1,
        ctypes.byref(address),
        0,
        None,
        ctypes.byref(size),
        identifiers,
    )
    if status != 0:
        return []
    found: list[tuple[int, str]] = []
    buffer_stride = ctypes.sizeof(AudioBuffer)
    for device_id in identifiers:
        layout_address = _property_address("slay", "inpt")
        layout_size = ctypes.c_uint32(0)
        if core_audio.AudioObjectGetPropertyDataSize(
            int(device_id),
            ctypes.byref(layout_address),
            0,
            None,
            ctypes.byref(layout_size),
        ) != 0 or layout_size.value < 4:
            continue
        raw = ctypes.create_string_buffer(layout_size.value)
        if core_audio.AudioObjectGetPropertyData(
            int(device_id),
            ctypes.byref(layout_address),
            0,
            None,
            ctypes.byref(layout_size),
            raw,
        ) != 0:
            continue
        buffers = ctypes.c_uint32.from_buffer(raw).value
        channels = 0
        for index in range(buffers):
            offset = 4 + index * buffer_stride
            if offset + 4 > layout_size.value:
                break
            channels += ctypes.c_uint32.from_buffer(raw, offset).value
        if channels <= 0:
            continue
        found.append((int(device_id), _object_name(core_audio, core_foundation, int(device_id))))
    return found


def _resolve_input_device(device: str | int) -> int:
    """Map a config device name or PortAudio index to a CoreAudio input id."""
    if isinstance(device, int):
        import sounddevice as sd

        info = sd.query_devices(device, kind="input")
        wanted = str(info.get("name", "")).strip()
    else:
        wanted = device.strip()
    if not wanted:
        raise ValueError("listen.device is empty")
    devices = _input_devices()
    folded = wanted.casefold()
    for device_id, name in devices:
        if name.casefold() == folded:
            return device_id
    for device_id, name in devices:
        if folded in name.casefold():
            return device_id
    known = ", ".join(name for _device_id, name in devices) or "(none)"
    raise ValueError(f"microphone {wanted!r} was not found. Inputs: {known}.")


def _pcm_format(sample_rate: int, channels: int) -> AudioStreamBasicDescription:
    # kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked, interleaved.
    return AudioStreamBasicDescription(
        float(sample_rate),
        _fourcc("lpcm"),
        9,
        4 * channels,
        1,
        4 * channels,
        channels,
        32,
        0,
    )


class PolyphaseDecimator:
    """Streaming anti-aliased resampler from ``sr_in`` to ``sr_out``.

    A linear-phase FIR low-passes at the output Nyquist, and output samples are
    read from that filtered stream at the exact output clock. Filter state and
    the read phase carry across chunks.
    """

    def __init__(self, sr_in: int, sr_out: int) -> None:
        self.sr_in = int(sr_in)
        self.sr_out = int(sr_out)
        divisor = math.gcd(self.sr_in, self.sr_out)
        self._step_num = self.sr_in // divisor
        self._step_den = self.sr_out // divisor
        self._origin = 0
        self._k = 0
        self._pending = np.zeros(0, dtype=np.float64)
        if self.sr_in == self.sr_out:
            self._b: np.ndarray | None = None
            self._zi: np.ndarray | None = None
            return
        cutoff = min(0.90 * (self.sr_out / float(self.sr_in)), 0.99)
        taps = 63
        self._b = signal.firwin(taps, cutoff, window=("kaiser", 8.6)).astype(np.float64)
        self._zi = np.zeros(self._b.size - 1, dtype=np.float64)

    def push(self, chunk: np.ndarray) -> np.ndarray:
        block = np.asarray(chunk, dtype=np.float64).reshape(-1)
        if block.size == 0:
            return np.zeros(0, dtype=np.float32)
        if self._b is None or self._zi is None:
            return block.astype(np.float32)
        filtered, self._zi = signal.lfilter(self._b, [1.0], block, zi=self._zi)
        self._pending = np.concatenate((self._pending, filtered))
        end = self._origin + self._pending.size
        if end < 2:
            return np.zeros(0, dtype=np.float32)
        last = ((end - 1) * self._step_den - 1) // self._step_num
        if last < self._k:
            return np.zeros(0, dtype=np.float32)
        ks = np.arange(self._k, last + 1, dtype=np.int64)
        numer = ks * self._step_num
        i0 = numer // self._step_den
        local = i0 - self._origin
        if local.size == 0 or int(local[0]) < 0 or int(local[-1]) + 1 >= self._pending.size:
            return np.zeros(0, dtype=np.float32)
        frac = (numer % self._step_den) / float(self._step_den)
        out = self._pending[local] * (1.0 - frac) + self._pending[local + 1] * frac
        self._k = int(last) + 1
        next_i0 = (self._k * self._step_num) // self._step_den
        # Never advance past samples that have not arrived yet.
        drop = min(self._pending.size, max(0, int(next_i0 - self._origin)))
        if drop > 0:
            self._pending = self._pending[drop:]
            self._origin += drop
        return out.astype(np.float32)


class VoiceProcessingStream:
    """Full-duplex VoiceProcessingIO capture, optionally playing a mixer on bus 0.

    The callback receives mono float32 at 16 kHz on a worker thread. When
    ``mixer`` is set, its PortAudio output is suspended and ``mix_block`` is
    pulled from the VoiceProcessingIO render callback so echo cancellation sees
    the same samples the speakers play.
    """

    def __init__(
        self,
        callback: Callable[[np.ndarray], None],
        *,
        mixer: _MixerOutput | None = None,
        device: str | int | None = None,
    ) -> None:
        self._callback = callback
        self._mixer = mixer
        self._device = device
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=_CAPTURE_QUEUE)
        self._worker: threading.Thread | None = None
        self._unit = ctypes.c_void_p()
        self._scratch = (ctypes.c_float * _MAX_FRAMES)()
        self._input_list = AudioBufferList()
        self._input_proc: object | None = None
        self._render_proc: object | None = None
        self._rendering = False
        self._last_play = np.zeros(0, dtype=np.float32)
        self._started = False
        self._closed = False
        self._suspended = False
        self.hardware_rate = MIC_RATE

    def start(self) -> None:
        if self._started:
            return
        self._closed = False
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if sys.platform != "darwin":
            raise RuntimeError("VoiceProcessingIO is only available on macOS")
        audio_toolbox, _core_audio, _core_foundation = _frameworks()
        mixer = self._mixer
        rate = MIC_RATE
        play_channels = 1
        if mixer is not None:
            rate = int(mixer.sample_rate)
            if rate not in (44100, 48000):
                rate = 48000
            play_channels = 2
            output_id, output_name = _default_output_device()
            name = output_name or mixer.device_name or "Default Output"
            self._suspended = True
            mixer.suspend_hardware_stream(
                sample_rate=rate,
                device_name=name,
                latency=_device_frame_latency(output_id, rate) or None,
            )
        self.hardware_rate = rate
        try:
            description = AudioComponentDescription(
                _fourcc("auou"),
                _fourcc("vpio"),
                _fourcc("appl"),
                0,
                0,
            )
            component = audio_toolbox.AudioComponentFindNext(None, ctypes.byref(description))
            if not component:
                raise OSError("VoiceProcessingIO audio unit is not available")
            _status(
                audio_toolbox.AudioComponentInstanceNew(component, ctypes.byref(self._unit)),
                "AudioComponentInstanceNew",
            )
            one = ctypes.c_uint32(1)
            _status(
                audio_toolbox.AudioUnitSetProperty(self._unit, 2003, 1, 1, ctypes.byref(one), 4),
                "enable input",
            )
            _status(
                audio_toolbox.AudioUnitSetProperty(self._unit, 2003, 2, 0, ctypes.byref(one), 4),
                "enable output",
            )
            if self._device is not None:
                device_id = ctypes.c_uint32(_resolve_input_device(self._device))
                _status(
                    audio_toolbox.AudioUnitSetProperty(
                        self._unit, 2000, 1, 1, ctypes.byref(device_id), 4
                    ),
                    "set input device",
                )
            mic_format = _pcm_format(rate, 1)
            play_format = _pcm_format(rate, play_channels)
            _status(
                audio_toolbox.AudioUnitSetProperty(
                    self._unit,
                    8,
                    2,
                    1,
                    ctypes.byref(mic_format),
                    ctypes.sizeof(mic_format),
                ),
                "set microphone format",
            )
            _status(
                audio_toolbox.AudioUnitSetProperty(
                    self._unit,
                    8,
                    1,
                    0,
                    ctypes.byref(play_format),
                    ctypes.sizeof(play_format),
                ),
                "set playback format",
            )
            self._set_voice_properties(audio_toolbox)
            self._install_callbacks(audio_toolbox)
            _status(audio_toolbox.AudioUnitInitialize(self._unit), "AudioUnitInitialize")
            self._worker = threading.Thread(
                target=self._run_worker,
                name="voice-processing-capture",
                daemon=True,
            )
            self._worker.start()
            _status(audio_toolbox.AudioOutputUnitStart(self._unit), "AudioOutputUnitStart")
            self._started = True
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        if self._closed and not self._suspended and not self._unit.value:
            return
        self._closed = True
        self._stop_unit()
        self._signal_worker()
        worker = self._worker
        self._worker = None
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=2.0)
        mixer = self._mixer
        if mixer is not None and self._suspended:
            self._suspended = False
            mixer.resume_hardware_stream()

    def _signal_worker(self) -> None:
        while True:
            try:
                self._queue.put_nowait(None)
                return
            except queue.Full:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    return

    def _set_voice_properties(self, audio_toolbox: ctypes.CDLL) -> None:
        enabled = ctypes.c_uint32(1)
        bypassed = ctypes.c_uint32(0)
        audio_toolbox.AudioUnitSetProperty(self._unit, 2100, 0, 0, ctypes.byref(bypassed), 4)
        audio_toolbox.AudioUnitSetProperty(self._unit, 2101, 0, 0, ctypes.byref(enabled), 4)
        ducking = AUVoiceIOOtherAudioDuckingConfiguration(0, 10)
        audio_toolbox.AudioUnitSetProperty(
            self._unit,
            2108,
            0,
            0,
            ctypes.byref(ducking),
            ctypes.sizeof(ducking),
        )

    def _install_callbacks(self, audio_toolbox: ctypes.CDLL) -> None:
        @_RENDER_CALLBACK
        def render_proc(_refcon, io_flags, timestamp, _bus, n_frames, io_data):
            # AudioUnitRender pulls this callback again for the canceller's copy
            # of the output. Filling it twice would also pull the microphone twice.
            if self._rendering:
                self._write_playback(io_flags, n_frames, io_data, fresh=False)
                return 0
            self._rendering = True
            try:
                self._write_playback(io_flags, n_frames, io_data, fresh=True)
                self._capture_microphone(audio_toolbox, io_flags, timestamp, int(n_frames))
            finally:
                self._rendering = False
            return 0

        self._render_proc = render_proc
        render_callback = AURenderCallbackStruct(render_proc, None)
        _status(
            audio_toolbox.AudioUnitSetProperty(
                self._unit,
                23,
                1,
                0,
                ctypes.byref(render_callback),
                ctypes.sizeof(render_callback),
            ),
            "set render callback",
        )

    def _write_playback(self, io_flags: object, n_frames: int, io_data: object, *, fresh: bool) -> None:
        if not io_data:
            return
        audio_buffer = io_data.contents.mBuffers[0]  # type: ignore[attr-defined]
        if audio_buffer.mData and audio_buffer.mDataByteSize:
            ctypes.memset(audio_buffer.mData, 0, audio_buffer.mDataByteSize)
        frames = int(n_frames)
        if frames <= 0 or audio_buffer.mData is None:
            io_flags[0] |= 1 << 4  # type: ignore[index]
            return
        channels = int(audio_buffer.mNumberChannels) or 1
        view = np.ctypeslib.as_array(
            ctypes.cast(audio_buffer.mData, ctypes.POINTER(ctypes.c_float)),
            shape=(frames * channels,),
        )
        if not fresh:
            cached = self._last_play
            if cached.size == view.size:
                view[:] = cached
            else:
                io_flags[0] |= 1 << 4  # type: ignore[index]
            return
        mixer = self._mixer
        if mixer is None:
            io_flags[0] |= 1 << 4  # type: ignore[index]
            self._last_play = np.zeros(view.size, dtype=np.float32)
            return
        try:
            mixed = np.asarray(mixer.mix_block(frames), dtype=np.float32)
        except Exception:
            io_flags[0] |= 1 << 4  # type: ignore[index]
            return
        if mixed.size == 0:
            io_flags[0] |= 1 << 4  # type: ignore[index]
            return
        if channels == 1:
            if mixed.ndim == 2:
                view[:frames] = mixed[:frames].mean(axis=1)
            else:
                view[:frames] = np.asarray(mixed, dtype=np.float32).reshape(-1)[:frames]
        elif mixed.ndim == 2 and mixed.shape[0] >= frames and mixed.shape[1] >= 2:
            view[: frames * 2] = np.ascontiguousarray(mixed[:frames, :2]).reshape(-1)
        else:
            io_flags[0] |= 1 << 4  # type: ignore[index]
        self._last_play = np.array(view, dtype=np.float32, copy=True)

    def _capture_microphone(
        self,
        audio_toolbox: ctypes.CDLL,
        io_flags: ctypes.Array,
        timestamp: ctypes.c_void_p,
        frames: int,
    ) -> None:
        if frames <= 0 or frames > _MAX_FRAMES or not self._unit.value:
            return
        rendered = self._input_list
        rendered.mNumberBuffers = 1
        rendered.mBuffers[0].mNumberChannels = 1
        rendered.mBuffers[0].mDataByteSize = frames * 4
        rendered.mBuffers[0].mData = ctypes.cast(self._scratch, ctypes.c_void_p)
        status = audio_toolbox.AudioUnitRender(
            self._unit,
            io_flags,
            timestamp,
            1,
            frames,
            ctypes.byref(rendered),
        )
        if status != 0:
            return
        # as_array on a ctypes array ignores shape and returns the whole scratch buffer.
        captured = np.ctypeslib.as_array(self._scratch)[:frames].copy()
        try:
            self._queue.put_nowait(captured)
        except queue.Full:
            pass

    def _stop_unit(self) -> None:
        unit = self._unit
        if not unit.value:
            return
        try:
            audio_toolbox, _core_audio, _core_foundation = _frameworks()
        except OSError:
            self._unit = ctypes.c_void_p()
            return
        audio_toolbox.AudioOutputUnitStop(unit)
        audio_toolbox.AudioUnitUninitialize(unit)
        audio_toolbox.AudioComponentInstanceDispose(unit)
        self._unit = ctypes.c_void_p()

    def _run_worker(self) -> None:
        decimator = PolyphaseDecimator(self.hardware_rate, MIC_RATE)
        while True:
            chunk = self._queue.get()
            if chunk is None:
                return
            converted = decimator.push(chunk)
            if converted.size == 0 or self._closed:
                continue
            try:
                self._callback(converted)
            except Exception:
                continue
