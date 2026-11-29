"""Tests for ChatStore, dialogue reset preserving props, MicController PTT, and MP4 recorder."""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from voice_llm.chats import ChatStore, format_chat_message
from voice_llm.chorus import Agent, identity_prompt, run_chorus
from voice_llm.faces import FaceStage
from voice_llm.listen import MIC_SAMPLE_RATE, MicController, UserEvent
from voice_llm.provider import Provider
from voice_llm.recorder import RECORDING_SAMPLE_RATE, assemble_recording, find_ffmpeg
from voice_llm.session import Session
from voice_llm.sing import VoiceMixer


def _make_agent(name: str, voice: str, responder, tmp_path: Path) -> Agent:
    provider = Provider(
        name=name,
        base_url="http://127.0.0.1",
        api_key="test",
        model="fake",
        include_stream_usage=False,
        disable_thinking=False,
    )
    system = identity_prompt("Sing.", name, ["Ada", "Bea"])
    session = Session(
        provider,
        system_prompt=system,
        metrics_path=tmp_path / f"{name}.jsonl",
        complete=responder,
    )
    return Agent(name, voice, session, system)


def test_chat_store_crud_persistence_and_message_formatting(tmp_path: Path) -> None:
    msg = format_chat_message(
        "Bea",
        "[note to=Ada]take the third[/note] [emotion=happy] [sing]La(C4,0.5) studio(G4,1.0) lights!(C5,1.0)[/sing] (hat -> Ada)",
    )
    assert msg["speaker"] == "Bea"
    assert msg["role"] == "singer"
    assert msg["kind"] == "sing"
    assert msg["emotion"] == "happy"
    assert msg["text"] == "La studio lights!"
    assert msg["actions"] == ["hat -> Ada"]

    gesture_msg = format_chat_message("You", "[gesture: victory]")
    assert gesture_msg["kind"] == "gesture"
    assert "Peace sign" in str(gesture_msg["text"])

    chat_dir = tmp_path / "chats"
    store = ChatStore(chat_dir)
    c1 = store.new_chat()
    store.append("You", "Sing a synthwave hook!")
    store.append("Ada", "[emotion=happy] Right away!")
    assert store.list_chats()[0]["title"] == "Sing a synthwave hook!"
    assert store.list_chats()[0]["count"] == 2

    c2 = store.new_chat()
    assert c2.id != c1.id
    assert store.active_chunks() == []
    store.append("You", "Second session")

    # Reload from disk and verify both chats persisted cleanly.
    reloaded = ChatStore(chat_dir)
    assert reloaded.active_id == c2.id
    assert reloaded.active_chunks() == [("You", "Second session")]

    reloaded.select_chat(c1.id)
    assert reloaded.active_chunks() == [
        ("You", "Sing a synthwave hook!"),
        ("Ada", "[emotion=happy] Right away!"),
    ]

    # Deleting active chat switches cleanly to remaining chat; deleting last creates fresh chat.
    reloaded.delete_chat(c1.id)
    assert reloaded.active_id == c2.id
    reloaded.delete_chat(c2.id)
    assert reloaded.active_chunks() == []
    assert len(reloaded.list_chats()) == 1


@pytest.mark.asyncio
async def test_new_chat_and_delete_chat_reset_dialogue_while_keeping_all_props(tmp_path: Path) -> None:
    stage = FaceStage(["Ada", "Bea"], chat_dir=tmp_path / "chats")
    stage.chats.new_chat()

    # Equip catalog prop, craft custom prop, park one in storage, and set backdrop.
    stage.set_prop("Ada", "sunglasses", action="add")
    stage.call_craft_tool(
        {
            "name": "star_crown",
            "category": "hat",
            "to_target": "Bea",
            "parts": [{"shape": "cone", "color": "#ffd166", "pos": [0, 0.1, 0], "scale": [0.2, 0.3, 0.2]}],
        }
    )
    stage.call_craft_tool(
        {
            "name": "moon_beret",
            "category": "hat",
            "to_target": "storage",
            "parts": [{"shape": "sphere", "color": "#8ecae6", "pos": [0, 0.08, 0], "scale": [0.25, 0.1, 0.25]}],
        }
    )
    stage.apply_place("tokyo")

    async def responder(_provider, messages, _turn):
        # Verify LLM context reflects only the current chat's dialogue.
        joined = " ".join(str(m.get("content", "")) for m in messages)
        tag = "OLD_SEEN" if "First secret" in joined else "FRESH_CONTEXT"
        yield f"Ack {tag}."

    agents = [
        _make_agent("Ada", "Samantha", responder, tmp_path),
        _make_agent("Bea", "Victoria", responder, tmp_path),
    ]
    user_events: asyncio.Queue[UserEvent] = asyncio.Queue()

    def on_chat(kind: str, text: str) -> None:
        user_events.put_nowait(UserEvent(kind, text=text, source="web"))  # type: ignore[arg-type]

    stage.on_chat = on_chat

    task = asyncio.create_task(
        run_chorus(
            agents,
            [],
            simultaneous=False,
            mode="turns",
            synthesize=lambda _take, _voice: b"RIFF",
            play=lambda _wav: None,
            write=lambda _s: None,
            stage=stage,
            user_events=user_events,
        )
    )

    try:
        # 1. Send message in Chat #1.
        stage.handle_post("/chat", json.dumps({"text": "First secret topic"}).encode())
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            msgs = stage.snapshot()["messages"]
            if len(msgs) >= 2:
                break
            await asyncio.sleep(0.02)
        first_chat_id = stage.snapshot()["chat_id"]
        assert any("First secret topic" in m["text"] for m in stage.snapshot()["messages"])

        # 2. Click New Chat -> dialogue clears, LLM history clears, ALL props & backdrop remain!
        stage.handle_post("/chat/new", b"{}")
        await asyncio.sleep(0.05)
        snap_new = stage.snapshot()
        assert snap_new["chat_id"] != first_chat_id
        assert snap_new["messages"] == []
        assert snap_new["heads"][0]["props"] == ["sunglasses"]
        assert snap_new["heads"][1]["props"] == ["star_crown"]
        assert "moon_beret" in snap_new["storage"]
        assert "star_crown" in snap_new["custom_props"]
        assert snap_new["place"]["id"] == "tokyo"

        # 3. Send message in Chat #2 -> responder must see FRESH_CONTEXT (not First secret!).
        stage.handle_post("/chat", json.dumps({"text": "Brand new scene"}).encode())
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            msgs = stage.snapshot()["messages"]
            if any("FRESH_CONTEXT" in m["text"] for m in msgs):
                break
            await asyncio.sleep(0.02)
        assert any("FRESH_CONTEXT" in m["text"] for m in stage.snapshot()["messages"])

        # 4. Delete Chat #2 -> switches back to Chat #1 while still preserving props & backdrop!
        stage.handle_post("/chat/delete", b"{}")
        await asyncio.sleep(0.05)
        snap_restored = stage.snapshot()
        assert snap_restored["chat_id"] == first_chat_id
        assert any("First secret topic" in m["text"] for m in snap_restored["messages"])
        assert snap_restored["heads"][0]["props"] == ["sunglasses"]
        assert snap_restored["heads"][1]["props"] == ["star_crown"]
        assert snap_restored["place"]["id"] == "tokyo"
    finally:
        await user_events.put(UserEvent("eof", source="stdin"))
        await asyncio.wait_for(task, timeout=2.0)


async def _collect_events(events: asyncio.Queue[UserEvent], timeout: float = 0.6) -> list[UserEvent]:
    """Drain events until the queue stays empty for a short quiet period."""
    seen: list[UserEvent] = []
    deadline = time.monotonic() + timeout
    quiet_at: float | None = None
    while time.monotonic() < deadline:
        try:
            seen.append(events.get_nowait())
            quiet_at = None
        except asyncio.QueueEmpty:
            if seen:
                if quiet_at is None:
                    quiet_at = time.monotonic()
                elif time.monotonic() - quiet_at >= 0.06:
                    break
            await asyncio.sleep(0.01)
    return seen


@pytest.mark.asyncio
async def test_mic_controller_ptt_matches_open_mic_and_mutes_when_closed() -> None:
    events: asyncio.Queue[UserEvent] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    transcribed_lengths: list[int] = []

    def fake_transcribe(audio: np.ndarray, sr: int) -> str:
        assert sr == MIC_SAMPLE_RATE
        transcribed_lengths.append(int(audio.size))
        return "ayda sing with bee"

    probs: list[float] = []

    def fake_scorer(_hop: np.ndarray) -> float:
        return probs.pop(0) if probs else 0.05

    mic = MicController(
        events,
        loop,
        names=["Ada", "Bea", "Cal"],
        silence_ms=128,
        open_hardware=False,
        transcribe=fake_transcribe,
        score_frame=fake_scorer,
    )
    try:
        # 1. Mode 'off' ignores incoming audio for VAD/STT.
        probs.extend([0.95] * 8)
        mic.feed_samples(np.full(512 * 8, 0.2, dtype=np.float32))
        await asyncio.sleep(0.04)
        assert events.empty()
        probs.clear()

        # 2. Pressing hold-to-talk does not barge in by itself. While held, the
        # same VAD word-probe fires before silence ends the utterance.
        mic.set_ptt(True)
        await asyncio.sleep(0.05)
        assert events.empty()

        probs.extend([0.95] * 10)
        for _ in range(10):
            mic.feed_samples(np.full(512, 0.2, dtype=np.float32))
            await asyncio.sleep(0.02)
        while_held = await _collect_events(events)
        assert any(e.kind == "barge_in" and e.text == "" for e in while_held)
        assert any(e.kind == "barge_in" and e.text == "Ada sing with Bea" for e in while_held)
        assert not any(e.kind == "utterance" for e in while_held)

        probs.extend([0.02] * 8)
        mic.feed_samples(np.zeros(512 * 8, dtype=np.float32))
        finished = await _collect_events(events)
        assert any(e.kind == "utterance" and e.text == "Ada sing with Bea" for e in finished)
        assert transcribed_lengths[-1] < 512 * 18

        # Releasing after the utterance already closed adds nothing.
        mic.set_ptt(False)
        await asyncio.sleep(0.05)
        assert events.empty()

        # 3. Muted when the key is up: speech produces no events.
        probs.clear()
        probs.extend([0.95] * 10)
        mic.feed_samples(np.full(512 * 10, 0.2, dtype=np.float32))
        await asyncio.sleep(0.05)
        assert events.empty()
        probs.clear()

        # 4. Releasing mid-phrase flushes the open-mic utterance instead of dropping it.
        mic.set_ptt(True)
        await asyncio.sleep(0.02)
        probs.extend([0.95] * 8)
        mic.feed_samples(np.full(512 * 8, 0.2, dtype=np.float32))
        await asyncio.sleep(0.05)
        mic.set_ptt(False)
        flushed = await _collect_events(events, timeout=0.6)
        assert any(e.kind == "utterance" and e.text == "Ada sing with Bea" for e in flushed)

        # 5. Auto VAD still segments on its own, and a PTT release must not cut it short.
        mic.set_mode("auto")
        await asyncio.sleep(0.05)
        probs.clear()
        probs.extend([0.92] * 8)
        mic.feed_samples(np.full(512 * 8, 0.18, dtype=np.float32))
        await asyncio.sleep(0.05)
        mic.set_ptt(False)
        await asyncio.sleep(0.05)
        early = await _collect_events(events, timeout=0.15)
        assert not any(e.kind == "utterance" for e in early)
        probs.extend([0.02] * 8)
        mic.feed_samples(np.zeros(512 * 8, dtype=np.float32))
        seen = early + await _collect_events(events)
        assert any(e.kind == "barge_in" for e in seen)
        assert any(e.kind == "utterance" and e.text == "Ada sing with Bea" for e in seen)
    finally:
        mic.close()


def test_assemble_recording_keeps_gaps_latency_and_mic_time() -> None:
    sr = RECORDING_SAMPLE_RATE
    chorus = np.full((sr // 10, 2), 0.25, dtype=np.float32)
    mic = np.full(MIC_SAMPLE_RATE // 10, 0.55, dtype=np.float32)
    mix = assemble_recording(
        [
            (chorus, sr, 10.0, 0.10),
            (chorus, sr, 10.50, 0.10),
        ],
        [(mic, 10.20)],
        video_origin=10.0,
        duration=0.80,
    )
    assert mix.shape == (int(0.80 * sr), 2)

    # Speaker latency shifts the singers later than the mix clock.
    assert float(np.max(np.abs(mix[: int(0.08 * sr)]))) < 1e-4
    assert float(np.mean(mix[int(0.12 * sr) : int(0.18 * sr), 0])) > 0.15

    # The gap between chorus blocks stays silent (mic has not started).
    gap = mix[int(0.32 * sr) : int(0.38 * sr)]
    assert float(np.max(np.abs(gap))) < 1e-3

    # User audio stays on its capture time, not glued to the start of the take.
    spoken = mix[int(0.22 * sr) : int(0.28 * sr), 0]
    assert float(np.mean(spoken)) > 0.2


@pytest.mark.asyncio
async def test_recorder_taps_mixer_and_mic_and_muxes_valid_mp4(tmp_path: Path) -> None:
    ffmpeg_bin = find_ffmpeg()
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg not available")

    # Generate a tiny 1.0s synthetic VP8 WebM video (simulating browser MediaRecorder output).
    webm_in = tmp_path / "browser_capture.webm"
    subprocess.run(
        [
            ffmpeg_bin,
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x1e293b:s=360x640:r=30:d=1.0",
            "-c:v",
            "libvpx",
            "-b:v",
            "400k",
            str(webm_in),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    video_bytes = webm_in.read_bytes()

    rec_dir = tmp_path / "recordings"
    stage = FaceStage(["Ada", "Bea"], recordings_dir=rec_dir)
    mixer = VoiceMixer(["Ada", "Bea"], sample_rate=48000, open_stream=False)
    events: asyncio.Queue[UserEvent] = asyncio.Queue()
    mic = MicController(events, asyncio.get_running_loop(), open_hardware=False)
    stage.bind_mixer(mixer)
    stage.bind_mic(mic)

    url = stage.start(open_browser=False, reuse_wait_sec=0.0)
    try:
        # 1. Start recording with user mic included.
        st, _, raw = stage.handle_post("/record/start", b'{"include_mic": true}')
        assert st == 200
        assert json.loads(raw)["recorder"]["recording"] is True

        # 2. Push 1.0s of 440 Hz Chorus audio on Ada + 660 Hz user mic audio!
        t48 = np.arange(48000, dtype=np.float32) / 48000.0
        mixer.enqueue("Ada", 0.35 * np.sin(2.0 * math.pi * 440.0 * t48).astype(np.float32), sample_rate=48000)
        for _ in range(50):
            mixer.mix_block(960)

        t16 = np.arange(16000, dtype=np.float32) / 16000.0
        mic_audio = (0.25 * np.sin(2.0 * math.pi * 660.0 * t16)).astype(np.float32)
        # Hardware delivers short hops. One 1s buffer would be timestamped as already over.
        for offset in range(0, mic_audio.size, 320):
            mic.feed_samples(mic_audio[offset : offset + 320])

        # 3. Finish recording and mux MP4.
        fin_st, _, fin_raw = stage.handle_post(
            "/record/finish?mime=video%2Fwebm",
            video_bytes,
            content_type="video/webm",
        )
        assert fin_st == 200
        info = json.loads(fin_raw)
        mp4_path = rec_dir / info["filename"]
        assert mp4_path.is_file()
        assert info["size_bytes"] > 1000

        # 4. Verify HTTP Range streaming (206 Partial Content) for <video controls> scrubbing.
        req = urllib.request.Request(url.rstrip("/") + info["url"], headers={"Range": "bytes=0-127"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            assert resp.status == 206
            chunk = resp.read()
            assert len(chunk) == 128
            assert b"ftyp" in chunk[:32]

        # 5. Verify output MP4 contains H.264 video + non-silent stereo AAC audio via ffmpeg decode check.
        pcm_probe = subprocess.run(
            [
                ffmpeg_bin,
                "-v",
                "error",
                "-i",
                str(mp4_path),
                "-vn",
                "-f",
                "f32le",
                "-ac",
                "2",
                "-ar",
                "48000",
                "-",
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        decoded_audio = np.frombuffer(pcm_probe.stdout, dtype=np.float32).reshape(-1, 2)
        assert decoded_audio.shape[0] > 20000
        rms = float(np.sqrt(np.mean(decoded_audio * decoded_audio)))
        assert rms > 0.05
        spectrum = np.abs(np.fft.rfft(decoded_audio[:, 0]))
        freqs = np.fft.rfftfreq(decoded_audio.shape[0], 1.0 / 48000.0)

        def _band(freq: float) -> float:
            idx = np.where((freqs > freq - 25.0) & (freqs < freq + 25.0))[0]
            return float(spectrum[idx].max()) if idx.size else 0.0

        # Chorus (440 Hz) and the user's mic (660 Hz) are both in the take.
        assert _band(440.0) > _band(900.0) * 5.0
        assert _band(660.0) > _band(900.0) * 5.0

        # 6. Delete recording via HTTP route.
        del_st, _, del_raw = stage.handle_post(
            "/record/delete",
            json.dumps({"filename": info["filename"]}).encode(),
        )
        assert del_st == 200
        assert json.loads(del_raw)["deleted"] is True
        assert not mp4_path.exists()
    finally:
        mic.close()
        stage.close()
