import asyncio
import sys
import time

import numpy as np
import pytest

from voice_llm.capture import MIC_RATE, PolyphaseDecimator, VoiceProcessingStream
from voice_llm.chorus import Agent, _stdin_user_events, identity_prompt, parse_args, run_chorus
from voice_llm.config import load_config
from voice_llm.listen import (
    MIC_SAMPLE_RATE,
    VAD_HOP_SAMPLES,
    MicListener,
    SileroFrameScorer,
    UserEvent,
    VadSegmenter,
    normalize_transcript,
    pick_addressed_speaker,
    transcribe_samples,
)
from voice_llm.provider import Provider
from voice_llm.session import Session
from voice_llm.sing import SAMPLE_RATE, Take, VoiceMixer, _resample, samples_to_wav, synthesize_samples


def _provider(name: str) -> Provider:
    return Provider(
        name=name,
        base_url="http://127.0.0.1",
        api_key="test",
        model="fake",
        include_stream_usage=False,
        disable_thinking=False,
    )


def _agent(name: str, voice: str, complete, tmp_path) -> Agent:
    system = identity_prompt("Sing.", name, ["Ada", "Bea", "Cal"])
    session = Session(
        _provider(name),
        system_prompt=system,
        metrics_path=tmp_path / f"{name}.jsonl",
        complete=complete,
        sing_flush="note",
    )
    return Agent(name, voice, session, system)


def test_vad_segmenter_emits_start_then_utterance_with_preroll():
    def energy_scorer(frame: np.ndarray) -> float:
        return 0.9 if float(np.max(np.abs(frame))) > 0.1 else 0.05

    seg = VadSegmenter(
        energy_scorer,
        threshold=0.5,
        start_frames=3,
        silence_ms=128,  # 4 frames
        pre_roll_ms=96,  # 3 frames
    )
    quiet = np.zeros(VAD_HOP_SAMPLES, dtype=np.float32)
    loud = np.full(VAD_HOP_SAMPLES, 0.25, dtype=np.float32)

    for _ in range(5):
        assert seg.feed(quiet) == []

    # 2 loud frames: not yet triggered
    assert seg.feed(loud) == []
    assert seg.feed(loud) == []
    # 3rd loud frame triggers immediate barge-in start
    events = seg.feed(loud)
    assert [e.kind for e in events] == ["start"]
    assert seg.speaking is True

    # Two more loud frames, then 4 quiet frames finish the utterance
    assert seg.feed(np.concatenate([loud, loud])) == []
    for _ in range(3):
        assert seg.feed(quiet) == []
    end_events = seg.feed(quiet)
    assert len(end_events) == 1
    assert end_events[0].kind == "utterance"
    assert end_events[0].audio is not None
    # Pre-roll (3 frames total including onset window) + 2 loud + 4 trailing quiet = 9 frames
    assert end_events[0].audio.size == 9 * VAD_HOP_SAMPLES
    assert seg.speaking is False


def test_vad_playback_guard_ignores_faint_speaker_bleed():
    seg = VadSegmenter(
        lambda _frame: 0.62,
        threshold=0.55,
        barge_in_boost=0.12,
        min_barge_in_rms=0.01,
        start_frames=2,
    )
    faint = np.full(VAD_HOP_SAMPLES * 4, 0.002, dtype=np.float32)
    assert seg.feed(faint, playback_active=True) == []

    strong_prob_seg = VadSegmenter(
        lambda _frame: 0.85,
        threshold=0.55,
        barge_in_boost=0.12,
        min_barge_in_rms=0.01,
        start_frames=2,
    )
    clear_voice = np.full(VAD_HOP_SAMPLES * 2, 0.08, dtype=np.float32)
    events = strong_prob_seg.feed(clear_voice, playback_active=True)
    assert [e.kind for e in events] == ["start"]


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float64) ** 2)))


def _decimate(samples: np.ndarray, sr_in: int, chunk: int) -> np.ndarray:
    decimator = PolyphaseDecimator(sr_in, MIC_RATE)
    parts = [
        decimator.push(samples[offset : offset + chunk])
        for offset in range(0, samples.size, chunk)
    ]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def test_decimator_keeps_a_tone_and_rejects_aliasing():
    for sr_in in (48000, 44100):
        t = np.arange(sr_in) / sr_in
        tone = np.sin(2 * np.pi * 1000 * t).astype(np.float64)
        heard = _decimate(tone, sr_in, 512)
        whole = PolyphaseDecimator(sr_in, MIC_RATE).push(tone)
        shared = min(heard.size, whole.size)
        assert shared > MIC_RATE // 2
        assert np.max(np.abs(heard[:shared] - whole[:shared])) < 1e-5
        reference = np.sin(2 * np.pi * 1000 * np.arange(heard.size) / MIC_RATE)
        best = max(
            abs(float(np.corrcoef(reference[:4000], heard[lag : lag + 4000])[0, 1]))
            for lag in range(0, 120)
        )
        assert best > 0.99

        alias = np.sin(2 * np.pi * 12000 * t).astype(np.float64)
        leaked = _decimate(alias, sr_in, 480)
        assert _rms(leaked[400:]) < 1e-3


def test_vad_ignores_loud_room_until_speech_rises_above_it():
    def scorer(frame: np.ndarray) -> float:
        level = abs(float(frame[0]))
        if level >= 0.08:
            return 0.9
        if level >= 0.03:
            return 0.85
        return 0.05

    seg = VadSegmenter(
        scorer,
        threshold=0.5,
        start_frames=3,
        noise_ratio=1.9,
        min_barge_in_rms=0.0,
    )
    # Quiet frames teach the room level without counting as speech.
    room = np.full(VAD_HOP_SAMPLES, 0.02, dtype=np.float32)
    for _ in range(12):
        assert seg.feed(room) == []
    # Loud enough for the VAD, still inside the room.
    bleed = np.full(VAD_HOP_SAMPLES, 0.03, dtype=np.float32)
    assert seg.feed(np.concatenate([bleed, bleed, bleed, bleed])) == []
    voice = np.full(VAD_HOP_SAMPLES, 0.1, dtype=np.float32)
    assert seg.feed(voice) == []
    assert seg.feed(voice) == []
    events = seg.feed(voice)
    assert [e.kind for e in events] == ["start"]


def test_mixer_playing_tail_and_external_output():
    mixer = VoiceMixer(["Ada"], sample_rate=48000, open_stream=False)
    assert mixer.is_playing() is False
    done = mixer.enqueue("Ada", np.full(2048, 0.2, dtype=np.float32), sample_rate=48000)
    assert mixer.is_playing() is True
    mixer.mix_block(2048)
    assert done.is_set()
    assert mixer.is_playing() is True
    mixer._last_audio_at = time.monotonic() - 5
    assert mixer.is_playing() is False

    mixer.enqueue("Ada", np.full(1024, 0.2, dtype=np.float32), sample_rate=48000)
    mixer.clear()
    assert mixer.is_playing() is False

    queued = mixer.enqueue("Ada", np.full(4800, 0.25, dtype=np.float32), sample_rate=48000)
    mixer.suspend_hardware_stream(sample_rate=44100, device_name="Test Output", latency=0.02)
    assert mixer.sample_rate == 44100
    assert mixer.device_name == "Test Output"
    assert mixer.output_latency() == pytest.approx(0.02)
    assert mixer.sync_output_device() is None
    assert queued.is_set() is False
    assert mixer.queued_seconds("Ada") == pytest.approx(4800 / 48000, rel=0.05)
    mixer.resume_hardware_stream()
    assert mixer.sync_output_device() is None


@pytest.mark.skipif(sys.platform != "darwin", reason="VoiceProcessingIO is macOS-only")
def test_voice_processing_stream_rejects_an_unknown_microphone():
    stream = VoiceProcessingStream(lambda _audio: None, device="not-a-real-microphone-xyz")
    with pytest.raises(ValueError, match="not found"):
        stream.start()


@pytest.mark.skipif(sys.platform != "darwin", reason="VoiceProcessingIO is macOS-only")
def test_voice_processing_stream_captures_and_can_play_the_mixer():
    captured: list[np.ndarray] = []
    stream = VoiceProcessingStream(captured.append)
    stream.start()
    try:
        time.sleep(0.3)
    finally:
        stream.close()
    heard = np.concatenate(captured) if captured else np.zeros(0, dtype=np.float32)
    assert heard.dtype == np.float32
    assert int(0.15 * MIC_RATE) < heard.size < int(0.7 * MIC_RATE)

    mixer = VoiceMixer(["Ada"], sample_rate=48000, open_stream=False)
    mixer.enqueue("Ada", np.zeros(48000, dtype=np.float32), sample_rate=48000)
    played: list[np.ndarray] = []
    paired = VoiceProcessingStream(played.append, mixer=mixer)
    paired.start()
    try:
        assert paired.hardware_rate == mixer.sample_rate
        assert mixer.device_name
        time.sleep(0.25)
    finally:
        paired.close()
    playback = np.concatenate(played) if played else np.zeros(0, dtype=np.float32)
    assert int(0.1 * MIC_RATE) < playback.size < int(0.6 * MIC_RATE)
    assert mixer._external_output is False


def test_transcript_normalization_and_speaker_routing():
    names = ["Ada", "Bea", "Cal"]
    fixed = normalize_transcript("B. What do you think about waiting?", names)
    assert fixed == "Bea, What do you think about waiting?"
    assert pick_addressed_speaker(fixed, names) == "Bea"

    assert pick_addressed_speaker("Hey Cal, jump in here", names) == "Cal"
    assert pick_addressed_speaker("Do you agree with that, Ada?", names) == "Ada"
    assert pick_addressed_speaker("Ada and Bea both have a point", names) is None
    assert pick_addressed_speaker("Tell me more about that", names) is None


def test_listen_config_and_cli_flags(tmp_path):
    default_cfg, _topic, _limit = parse_args([])
    assert default_cfg.listen_enabled is False

    voice_cfg, _topic, _limit = parse_args(["--voice-input"])
    assert voice_cfg.listen_enabled is True
    mic_cfg, _topic, _limit = parse_args(["--mic"])
    assert mic_cfg.listen_enabled is True

    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        '[listen]\nenabled = true\nmodel = "whisper-base"\nquantization = "none"\n'
        "vad_threshold = 0.65\nsilence_ms = 700\n"
    )
    loaded = load_config(cfg_file, tmp_path)
    assert loaded.listen_enabled is True
    assert loaded.stt_model == "whisper-base"
    assert loaded.stt_quantization is None
    assert loaded.vad_threshold == pytest.approx(0.65)
    assert loaded.silence_ms == 700
    assert loaded.voice_processing is True

    quiet = tmp_path / "quiet.toml"
    quiet.write_text("[listen]\nenabled = true\nvoice_processing = false\n")
    assert load_config(quiet, tmp_path).voice_processing is False

    cli_cfg, _topic, _limit = parse_args(
        [
            "--config",
            str(cfg_file),
            "--no-voice-input",
            "--stt-model",
            "nemo-parakeet-tdt-0.6b-v3",
            "--vad-threshold",
            "0.7",
        ]
    )
    assert cli_cfg.listen_enabled is False
    assert cli_cfg.stt_model == "nemo-parakeet-tdt-0.6b-v3"
    assert cli_cfg.vad_threshold == pytest.approx(0.7)


@pytest.mark.asyncio
async def test_enter_to_interject_hushes_chorus_prompts_you_then_resumes(tmp_path):
    ada_started = asyncio.Event()
    stdin_lines: asyncio.Queue[str] = asyncio.Queue()
    printed: list[str] = []

    async def ada(_provider, _messages, _turn):
        yield "[sing]hold(C4,1)[/sing]"
        ada_started.set()
        await asyncio.sleep(10)

    async def bea(_provider, _messages, _turn):
        yield "[sing]got(D4,1) it(E4,1)[/sing]"

    async def cal(_provider, _messages, _turn):
        yield "[sing]nice(F4,1)[/sing]"

    agents = [
        _agent("Ada", "Samantha", ada, tmp_path),
        _agent("Bea", "Daniel", bea, tmp_path),
        _agent("Cal", "Moira", cal, tmp_path),
    ]
    tone = samples_to_wav(np.full(256, 0.2, dtype=np.float32), SAMPLE_RATE)
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)
    user_events: asyncio.Queue[UserEvent] = asyncio.Queue()
    stdin_task = asyncio.create_task(_stdin_user_events(user_events, stdin_lines.get))
    chunks = [("Topic", "start")]

    async def driver():
        await asyncio.wait_for(ada_started.wait(), timeout=2)
        # 1. Bare Enter pauses Chorus and waits for `you> ` prompt
        await stdin_lines.put("\n")
        while "\nyou> " not in printed:
            await asyncio.sleep(0.005)
        # 2. User types prompt cleanly while Chorus is silent, then hits Enter
        await stdin_lines.put("Bea, take it from here\n")
        while True:
            mixer.mix_block(1024)
            await asyncio.sleep(0.005)

    drive_task = asyncio.create_task(driver())
    try:
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                synthesize=lambda _take, _voice: tone,
                mixer=mixer,
                write=printed.append,
                max_utterances=2,
                user_events=user_events,
            ),
            timeout=3,
        )
    finally:
        stdin_task.cancel()
        drive_task.cancel()
        await asyncio.gather(stdin_task, drive_task, return_exceptions=True)

    joined = "".join(printed)
    # Prompt printed once cleanly after Ada's interrupted line, not echoed twice
    assert joined.count("you> ") == 1
    assert ("You", "Bea, take it from here") in chunks
    you_idx = [s for s, _ in chunks].index("You")
    assert chunks[you_idx + 1][0] == "Bea"


class _MockStage:
    def __init__(self) -> None:
        self.listening = False
        self.user_text: str | None = None
        self.reset_count = 0

    def show(self, _name: str, _cue: object, *, delay: float, duration: float) -> None:
        _ = (delay, duration)

    def reset_heads(self) -> None:
        self.reset_count += 1

    def set_listening(self, active: bool, *, user_text: str | None = None) -> None:
        self.listening = active
        if user_text is not None:
            self.user_text = user_text


def test_mixer_clear_and_no_faces_flag():
    mixer = VoiceMixer(["Ada", "Bea"], open_stream=False)
    done = mixer.enqueue("Ada", np.full(4096, 0.4, dtype=np.float32))
    assert mixer.is_playing() is True
    assert not done.is_set()
    mixer.clear()
    assert done.is_set()
    assert mixer.is_playing() is False

    no_faces_cfg, _topic, _limit = parse_args(["--no-faces"])
    assert no_faces_cfg.stage_enabled is False


@pytest.mark.asyncio
async def test_no_faces_runs_when_faces_module_is_broken(tmp_path, monkeypatch):
    import sys

    # Simulate voice_llm.faces being mid-edit / broken in another tab.
    monkeypatch.setitem(sys.modules, "voice_llm.faces", None)
    cfg, _topic, _limit = parse_args(["--no-faces"])
    assert cfg.stage_enabled is False

    async def ada(_provider, _messages, _turn):
        yield "[sing]hi(C4,0.5)[/sing]"

    agents = [_agent("Ada", "Samantha", ada, tmp_path)]
    tone = samples_to_wav(np.full(128, 0.2, dtype=np.float32), SAMPLE_RATE)
    chunks = [("Topic", "solo")]
    await run_chorus(
        agents,
        chunks,
        synthesize=lambda _take, _voice: tone,
        play=lambda _wav: None,
        write=lambda _text: None,
        max_utterances=1,
        stage=None,
    )
    assert chunks[-1][0] == "Ada"


@pytest.mark.asyncio
async def test_barge_in_interrupts_chorus_and_routes_to_addressed_singer(tmp_path):
    ada_started = asyncio.Event()
    heard_by_cal: list[dict] = []
    ada_calls = 0

    async def ada(_provider, _messages, _turn):
        nonlocal ada_calls
        ada_calls += 1
        yield "[sing]wait(C4,1)[/sing]"
        if ada_calls == 1:
            ada_started.set()
            await asyncio.sleep(10)
            yield "[sing]never(D4,1)[/sing]"
        else:
            yield "[sing]again(D4,1)[/sing]"

    async def bea(_provider, _messages, _turn):
        yield "[sing]ok(D4,1)[/sing]"

    async def cal(_provider, messages, _turn):
        heard_by_cal.extend(messages)
        yield "[sing]yes(E4,1)[/sing]"

    agents = [
        _agent("Ada", "Samantha", ada, tmp_path),
        _agent("Bea", "Daniel", bea, tmp_path),
        _agent("Cal", "Moira", cal, tmp_path),
    ]
    tone = samples_to_wav(np.full(512, 0.3, dtype=np.float32), SAMPLE_RATE)
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)
    stage = _MockStage()
    user_events: asyncio.Queue[UserEvent] = asyncio.Queue()
    chunks = [("Topic", "plan")]

    async def pump_and_interrupt():
        await asyncio.wait_for(ada_started.wait(), timeout=2)
        await asyncio.sleep(0.02)
        # Voice activity alone leaves the singers running.
        await user_events.put(UserEvent("barge_in"))
        await asyncio.sleep(0.03)
        assert stage.listening is False
        assert stage.reset_count == 0
        # A transcript with words addresses Cal and hushes the chorus.
        await user_events.put(UserEvent("utterance", text="Cal, should we try now?"))
        while True:
            mixer.mix_block(1024)
            await asyncio.sleep(0.005)

    driver = asyncio.create_task(pump_and_interrupt())
    try:
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                synthesize=lambda _take, _voice: tone,
                mixer=mixer,
                write=lambda _text: None,
                max_utterances=2,
                stage=stage,
                user_events=user_events,
            ),
            timeout=3,
        )
    finally:
        driver.cancel()
        await asyncio.gather(driver, return_exceptions=True)

    speakers = [speaker for speaker, _ in chunks]
    # Ada emitted partial 'wait(C4,1)', user barged in, and Cal answered immediately before Ada!
    assert ("You", "Cal, should we try now?") in chunks
    you_idx = speakers.index("You")
    assert speakers[you_idx + 1] == "Cal"
    assert speakers[you_idx + 2] == "Ada"
    assert "You: Cal, should we try now?" in heard_by_cal[1]["content"]


@pytest.mark.asyncio
async def test_wordless_voice_leaves_the_chorus_singing(tmp_path):
    ada_started = asyncio.Event()

    async def ada(_provider, _messages, _turn):
        yield "[sing]wait(C4,1)[/sing]"
        ada_started.set()
        await asyncio.sleep(0.3)
        yield "[sing]still(D4,1)[/sing]"

    async def bea(_provider, _messages, _turn):
        yield "[sing]ok(D4,1)[/sing]"

    agents = [
        _agent("Ada", "Samantha", ada, tmp_path),
        _agent("Bea", "Daniel", bea, tmp_path),
    ]
    tone = samples_to_wav(np.full(128, 0.2, dtype=np.float32), SAMPLE_RATE)
    mixer = VoiceMixer(["Ada", "Bea"], open_stream=False)
    stage = _MockStage()
    user_events: asyncio.Queue[UserEvent] = asyncio.Queue()
    chunks = [("Topic", "plan")]

    async def noise():
        await asyncio.wait_for(ada_started.wait(), timeout=2)
        await user_events.put(UserEvent("barge_in"))
        await user_events.put(UserEvent("utterance", text="..."))
        while True:
            mixer.mix_block(1024)
            await asyncio.sleep(0.005)

    driver = asyncio.create_task(noise())
    try:
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                synthesize=lambda _take, _voice: tone,
                mixer=mixer,
                write=lambda _text: None,
                max_utterances=1,
                stage=stage,
                user_events=user_events,
            ),
            timeout=3,
        )
    finally:
        driver.cancel()
        await asyncio.gather(driver, return_exceptions=True)

    assert stage.reset_count == 0
    assert all(speaker != "You" for speaker, _text in chunks)
    ada_lines = [text for speaker, text in chunks if speaker == "Ada"]
    assert ada_lines
    assert "still" in ada_lines[0]


@pytest.mark.asyncio
async def test_mic_listener_emits_first_word_barge_in_before_utterance_finishes():
    loop = asyncio.get_running_loop()
    events: asyncio.Queue[UserEvent] = asyncio.Queue()
    transcribe_sizes: list[int] = []

    def fake_score(frame: np.ndarray) -> float:
        return 0.9 if float(np.max(np.abs(frame))) > 0.1 else 0.05

    def fake_transcribe(audio: np.ndarray, _sr: int) -> str:
        transcribe_sizes.append(audio.size)
        if len(transcribe_sizes) == 1:
            return "..."  # First probe still has no word
        if len(transcribe_sizes) == 2:
            return "kal"  # Second probe captures the first word (normalized to Cal)
        return "kal, switch to jazz"

    listener = MicListener(
        events,
        loop,
        names=["Ada", "Bea", "Cal"],
        transcribe=fake_transcribe,
        score_frame=fake_score,
        probe_start_ms=96,  # 3 frames after onset
        probe_interval_ms=64,  # 2 frames between probes
    )
    segmenter = VadSegmenter(
        fake_score,
        threshold=0.5,
        start_frames=2,
        silence_ms=128,  # 4 quiet frames finish the utterance
        pre_roll_ms=64,
    )
    worker = asyncio.create_task(asyncio.to_thread(listener._run_worker, segmenter))
    loud = np.full(VAD_HOP_SAMPLES, 0.25, dtype=np.float32)
    quiet = np.zeros(VAD_HOP_SAMPLES, dtype=np.float32)
    try:
        # 2 loud frames trigger VAD onset
        listener._on_samples(loud)
        listener._on_samples(loud)
        first = await asyncio.wait_for(events.get(), timeout=2)
        assert first == UserEvent("barge_in", text="")

        # 3 more loud frames trigger probe #1 ("..." -> no worded barge-in)
        for _ in range(3):
            listener._on_samples(loud)
        await asyncio.sleep(0.03)
        assert events.empty()

        # 2 more loud frames trigger probe #2 ("kal" -> normalized "Cal" barge-in!)
        for _ in range(2):
            listener._on_samples(loud)
        word_event = await asyncio.wait_for(events.get(), timeout=2)
        assert word_event == UserEvent("barge_in", text="Cal")

        # Additional speech frames must not emit duplicate probes or barge-ins
        for _ in range(6):
            listener._on_samples(loud)
        await asyncio.sleep(0.03)
        assert events.empty()
        assert len(transcribe_sizes) == 2

        # 4 quiet frames finish the utterance and transcribe the whole sequence
        for _ in range(4):
            listener._on_samples(quiet)
        final_event = await asyncio.wait_for(events.get(), timeout=2)
        assert final_event == UserEvent("utterance", text="Cal, switch to jazz")
        assert len(transcribe_sizes) == 3
        assert transcribe_sizes[-1] > transcribe_sizes[1]
    finally:
        listener._closed = True
        listener._audio_q.put_nowait(None)
        await worker


@pytest.mark.asyncio
async def test_first_word_mutes_vocalization_without_cancelling_session_then_resumes_with_prompt(
    tmp_path,
):
    ada_first_clip = asyncio.Event()
    ada_continue = asyncio.Event()
    ada_finished = asyncio.Event()
    bea_started = asyncio.Event()
    cal_heard: list[dict] = []
    played_speakers: list[str] = []

    class _TrackingStage(_MockStage):
        def show(self, name: str, _cue: object, *, delay: float, duration: float) -> None:
            _ = (delay, duration)
            played_speakers.append(name)

    async def ada(_provider, _messages, _turn):
        yield "[sing]first(C4,1)[/sing]"
        ada_first_clip.set()
        await asyncio.wait_for(ada_continue.wait(), timeout=2)
        yield "[sing]second(D4,1)[/sing]"
        ada_finished.set()

    async def bea(_provider, _messages, _turn):
        bea_started.set()
        yield "[sing]bea(E4,1)[/sing]"

    async def cal(_provider, messages, _turn):
        cal_heard.extend(messages)
        yield "[sing]cal(F4,1)[/sing]"

    agents = [
        _agent("Ada", "Samantha", ada, tmp_path),
        _agent("Bea", "Daniel", bea, tmp_path),
        _agent("Cal", "Moira", cal, tmp_path),
    ]
    tone = samples_to_wav(np.full(2048, 0.3, dtype=np.float32), SAMPLE_RATE)
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)
    stage = _TrackingStage()
    user_events: asyncio.Queue[UserEvent] = asyncio.Queue()
    chunks = [("Topic", "plan")]

    async def driver():
        await asyncio.wait_for(ada_first_clip.wait(), timeout=2)
        while not mixer.is_playing():
            await asyncio.sleep(0.005)

        # 1. Wordless VAD onset leaves vocalization running.
        await user_events.put(UserEvent("barge_in"))
        await asyncio.sleep(0.02)
        assert mixer.is_playing() is True
        assert stage.listening is False
        assert stage.reset_count == 0

        # 2. First captured word immediately silences vocalization without cancelling Ada's session.
        await user_events.put(UserEvent("barge_in", text="Cal"))
        while not stage.listening:
            await asyncio.sleep(0.005)
        assert mixer.is_playing() is False
        assert stage.reset_count == 1
        cues_before = len(played_speakers)

        # Let Ada finish generating calmly while muted: no audio plays, and Bea doesn't start.
        ada_continue.set()
        await asyncio.wait_for(ada_finished.wait(), timeout=2)
        await asyncio.sleep(0.05)
        assert mixer.is_playing() is False
        assert len(played_speakers) == cues_before
        assert not bea_started.is_set()

        # 3. Full voice sequence finishes -> prompt added on top -> Cal vocalizes from there.
        await user_events.put(UserEvent("utterance", text="Cal, switch to jazz"))
        while True:
            mixer.mix_block(1024)
            await asyncio.sleep(0.005)

    drive_task = asyncio.create_task(driver())
    try:
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                synthesize=lambda _take, _voice: tone,
                mixer=mixer,
                write=lambda _text: None,
                max_utterances=2,
                stage=stage,
                user_events=user_events,
            ),
            timeout=3,
        )
    finally:
        drive_task.cancel()
        await asyncio.gather(drive_task, return_exceptions=True)

    assert stage.listening is False
    assert stage.user_text == "Cal, switch to jazz"
    assert ("You", "Cal, switch to jazz") in chunks
    speakers = [speaker for speaker, _ in chunks]
    you_idx = speakers.index("You")
    # Ada finished her line calmly before the prompt was slapped on top, then Cal responded.
    assert speakers[you_idx - 1] == "Ada"
    assert "second" in chunks[you_idx - 1][1]
    assert speakers[you_idx + 1] == "Cal"
    assert "You: Cal, switch to jazz" in cal_heard[1]["content"]
    assert "Cal" in played_speakers


@pytest.mark.asyncio
async def test_muted_vocalization_resumes_if_final_utterance_has_no_words(tmp_path):
    ada_first_clip = asyncio.Event()
    ada_continue = asyncio.Event()

    async def ada(_provider, _messages, _turn):
        yield "[sing]one(C4,1)[/sing]"
        ada_first_clip.set()
        await asyncio.wait_for(ada_continue.wait(), timeout=2)
        yield "[sing]two(D4,1)[/sing]"

    agents = [_agent("Ada", "Samantha", ada, tmp_path)]
    tone = samples_to_wav(np.full(512, 0.3, dtype=np.float32), SAMPLE_RATE)
    mixer = VoiceMixer(["Ada"], open_stream=False)
    stage = _MockStage()
    user_events: asyncio.Queue[UserEvent] = asyncio.Queue()
    chunks = [("Topic", "plan")]

    async def driver():
        await asyncio.wait_for(ada_first_clip.wait(), timeout=2)
        while not mixer.is_playing():
            await asyncio.sleep(0.005)
        await user_events.put(UserEvent("barge_in", text="uh"))
        while not stage.listening:
            await asyncio.sleep(0.005)
        assert mixer.is_playing() is False
        ada_continue.set()
        await asyncio.sleep(0.03)
        # Final utterance had no words -> unmute and finish vocalizing Ada's second clip.
        await user_events.put(UserEvent("utterance", text="..."))
        while True:
            mixer.mix_block(1024)
            await asyncio.sleep(0.005)

    drive_task = asyncio.create_task(driver())
    try:
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                synthesize=lambda _take, _voice: tone,
                mixer=mixer,
                write=lambda _text: None,
                max_utterances=1,
                stage=stage,
                user_events=user_events,
            ),
            timeout=3,
        )
    finally:
        drive_task.cancel()
        await asyncio.gather(drive_task, return_exceptions=True)

    assert stage.listening is False
    assert all(speaker != "You" for speaker, _ in chunks)
    assert any(speaker == "Ada" and "two" in text for speaker, text in chunks)


@pytest.mark.asyncio
async def test_first_word_mutes_simultaneous_mode_without_cancelling_then_resumes(tmp_path):
    first_round_started = asyncio.Event()
    cal_heard: list[dict] = []
    round_num = {"Ada": 0, "Bea": 0, "Cal": 0}

    def make_singer(name: str):
        async def singer(_provider, messages, _turn):
            round_num[name] += 1
            if name == "Cal" and round_num[name] >= 2:
                cal_heard.extend(messages)
            yield f"[sing]{name.lower()}(C4,0.5)[/sing]"
            if name == "Ada" and round_num[name] == 1:
                first_round_started.set()

        return singer

    agents = [
        _agent("Ada", "Samantha", make_singer("Ada"), tmp_path),
        _agent("Bea", "Daniel", make_singer("Bea"), tmp_path),
        _agent("Cal", "Moira", make_singer("Cal"), tmp_path),
    ]
    tone = samples_to_wav(np.full(2048, 0.3, dtype=np.float32), SAMPLE_RATE)
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)
    stage = _MockStage()
    user_events: asyncio.Queue[UserEvent] = asyncio.Queue()
    chunks = [("Topic", "chord")]

    async def driver():
        await asyncio.wait_for(first_round_started.wait(), timeout=2)
        while not mixer.is_playing():
            await asyncio.sleep(0.005)
        await user_events.put(UserEvent("barge_in", text="Wait"))
        while not stage.listening:
            await asyncio.sleep(0.005)
        assert mixer.is_playing() is False
        await asyncio.sleep(0.04)
        # Round 2 must not start while muted.
        assert round_num["Ada"] == 1
        await user_events.put(UserEvent("utterance", text="Wait, try blues"))
        while True:
            mixer.mix_block(1024)
            await asyncio.sleep(0.005)

    drive_task = asyncio.create_task(driver())
    try:
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                synthesize=lambda _take, _voice: tone,
                mixer=mixer,
                simultaneous=True,
                write=lambda _text: None,
                max_utterances=3,
                stage=stage,
                user_events=user_events,
            ),
            timeout=3,
        )
    finally:
        drive_task.cancel()
        await asyncio.gather(drive_task, return_exceptions=True)

    assert ("You", "Wait, try blues") in chunks
    assert "You: Wait, try blues" in cal_heard[1]["content"]


def test_in_memory_silero_vad_and_parakeet_stt_roundtrip():
    speech_44k = synthesize_samples(
        Take("Hello Cal, let us sing together today", None, None),
        voice="Samantha",
    )
    speech_16k = _resample(speech_44k, SAMPLE_RATE, MIC_SAMPLE_RATE)

    scorer = SileroFrameScorer()
    probs = [
        scorer(speech_16k[i : i + VAD_HOP_SAMPLES])
        for i in range(0, speech_16k.size - VAD_HOP_SAMPLES, VAD_HOP_SAMPLES)
    ]
    assert max(probs) > 0.7

    transcript = transcribe_samples(speech_16k, MIC_SAMPLE_RATE)
    lower = transcript.lower()
    assert "sing" in lower
    assert "together" in lower
