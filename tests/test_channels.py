import asyncio

import numpy as np
import pytest

from voice_llm.chorus import Agent, UserEvent, parse_args, run_chorus
from voice_llm.config import load_config
from voice_llm.faces import FaceStage
from voice_llm.provider import Provider
from voice_llm.session import Session
from voice_llm.sing import BEAT_SECONDS, SAMPLE_RATE, Take, VoiceMixer, samples_to_wav
from voice_llm.stage_log import channel_identity_prompt


def _provider(name: str) -> Provider:
    return Provider(
        name=name,
        base_url="http://127.0.0.1",
        api_key="test",
        model="fake",
        include_stream_usage=False,
        disable_thinking=False,
    )


def _channel_agent(name: str, voice: str, complete, tmp_path) -> Agent:
    roster = ["Ada", "Bea", "Cal"]
    system = channel_identity_prompt("Perform.", name, roster)
    session = Session(
        _provider(name),
        system_prompt=system,
        metrics_path=tmp_path / f"{name}.jsonl",
        complete=complete,
        sing_flush="note",
    )
    return Agent(name, voice, session, system)


def _const_wav(duration_sec: float, amp: float) -> bytes:
    n = max(1, int(round(duration_sec * SAMPLE_RATE)))
    return samples_to_wav(np.full(n, amp, dtype=np.float32), SAMPLE_RATE)


@pytest.mark.asyncio
async def test_backstage_songwriting_huddle_locks_three_part_song_to_bar_grid(tmp_path):
    """Girls huddle silently via [note] + [idle], then enter sample-locked across bars 1 and 2."""
    calls = {"Ada": 0, "Bea": 0, "Cal": 0}
    seen_prompts: dict[str, list[str]] = {"Ada": [], "Bea": [], "Cal": []}

    async def ada(_prov, messages, _turn):
        calls["Ada"] += 1
        seen_prompts["Ada"].append(messages[1]["content"])
        if calls["Ada"] == 1:
            yield "[note]2-bar C major song: Bar1 sun(1) is(1) up(2) | Bar2 shine(2) on(2). Bea 3rds, Cal enter bar 2![/note] [idle]"
            return
        yield "[sing bar=1]sun(C4,1) is(D4,1) up(E4,2)[/sing] [sing bar=2]shine(F4,2) on(E4,2)[/sing]"

    async def bea(_prov, messages, _turn):
        calls["Bea"] += 1
        seen_prompts["Bea"].append(messages[1]["content"])
        if calls["Bea"] == 1:
            yield "[note]In! High 3rds ready.[/note] [idle]"
            return
        yield "[sing bar=1]sun(E4,1) is(F4,1) up(G4,2)[/sing] [sing bar=2]shine(A4,2) on(G4,2)[/sing]"

    async def cal(_prov, messages, _turn):
        calls["Cal"] += 1
        seen_prompts["Cal"].append(messages[1]["content"])
        if calls["Cal"] == 1:
            yield "[note to=Bea]Watch my bass drop on bar 2![/note] [note]In for bar 2![/note] [idle]"
            return
        yield "[sing bar=1]_(R,4)[/sing] [sing bar=2]shine(C4,2) on(C4,2)[/sing]"

    def fake_synth(take: Take, voice: str) -> bytes:
        dur = take.seconds if take.seconds is not None else 0.2
        amp = 0.0 if take.style == "rest" else (0.5 if voice == "Samantha" else (0.4 if voice == "Cori" else 0.6))
        return _const_wav(dur, amp)

    agents = [
        _channel_agent("Ada", "Samantha", ada, tmp_path),
        _channel_agent("Bea", "Cori", bea, tmp_path),
        _channel_agent("Cal", "Moira", cal, tmp_path),
    ]
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)
    stage = FaceStage(["Ada", "Bea", "Cal"], show_notes=True)
    printed: list[str] = []
    chunks = [("You", "Write a short 2-bar song together!")]

    rendered_blocks: list[np.ndarray] = []
    stop_pump = asyncio.Event()

    async def pump() -> None:
        while not stop_pump.is_set():
            rendered_blocks.append(mixer.mix_block(2048))
            await asyncio.sleep(0.002)

    pumper = asyncio.create_task(pump())
    try:
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                synthesize=fake_synth,
                mixer=mixer,
                mode="channels",
                show_notes=True,
                write=printed.append,
                max_utterances=3,
                stage=stage,
            ),
            timeout=5,
        )
    finally:
        stop_pump.set()
        await pumper

    # 1. Directed note privacy: Bea saw Cal's private note, Ada did NOT!
    assert any("Watch my bass drop" in p for p in seen_prompts["Bea"])
    assert all("Watch my bass drop" not in p for p in seen_prompts["Ada"])

    # 2. Live notes were shown in terminal and stage
    terminal_out = "".join(printed)
    assert "[note Ada -> all]" in terminal_out
    assert "[note Cal -> Bea]" in terminal_out
    assert stage.snapshot()["notes"]

    # 3. Silent huddle wave did NOT consume max_utterances; all 3 sang in wave 2!
    assert [speaker for speaker, _ in chunks] == ["You", "Ada", "Bea", "Cal"]

    # 4. Audio verification: Bar 1 has Ada (left) + Bea (center), Bar 2 adds Cal (right-heavy)!
    full_audio = np.concatenate(rendered_blocks, axis=0)
    active_rows = np.flatnonzero(np.max(np.abs(full_audio), axis=1) > 0.05)
    assert active_rows.size > 0
    song_start = int(active_rows[0])
    bar_samples = round(4.0 * BEAT_SECONDS * SAMPLE_RATE)
    bar1_mid = full_audio[song_start + bar_samples // 4 : song_start + bar_samples // 2]
    bar2_mid = full_audio[song_start + bar_samples + bar_samples // 4 : song_start + bar_samples + bar_samples // 2]
    # In Bar 1 Cal rested (_(R,4)), so left channel (Ada+Bea) > right channel (Bea only)
    assert float(np.mean(np.abs(bar1_mid[:, 0]))) > float(np.mean(np.abs(bar1_mid[:, 1]))) * 1.15
    # In Bar 2 Cal joined on right channel (+0.45 pan), boosting right-channel energy!
    assert float(np.mean(np.abs(bar2_mid[:, 1]))) > float(np.mean(np.abs(bar1_mid[:, 1]))) * 1.25


@pytest.mark.asyncio
async def test_idle_channel_interjection_triggers_collision_drop_and_truncates_transcript(tmp_path):
    """Bea jumps onto her idle channel mid-speech; Ada chooses [drop] and truncates unplayed text."""
    ada_calls = 0

    async def ada(_prov, messages, _turn):
        nonlocal ada_calls
        ada_calls += 1
        user_prompt = messages[1]["content"]
        if "Decision (" in user_prompt:
            assert "Bea jumped in" in user_prompt
            yield "[drop] —oh, oops."
            return
        yield "We bought him a surprise cake. It is hidden inside the kitchen pantry."

    async def bea(_prov, messages, _turn):
        if "SPEAKING" in messages[1]["content"] or "STARTING" in messages[1]["content"]:
            await asyncio.sleep(0.05)
            yield "ADA STOP SPOILING IT!"
            return
        yield "[idle]"

    async def cal(_prov, _messages, _turn):
        yield "[idle]"

    def fake_synth(take: Take, _voice: str) -> bytes:
        # 0.8s per sentence so Sentence 2 is still queued when Bea jumps in!
        dur = 0.15 if "oops" in take.text else 0.80
        return _const_wav(dur, 0.4)

    agents = [
        _channel_agent("Ada", "Samantha", ada, tmp_path),
        _channel_agent("Bea", "Cori", bea, tmp_path),
        _channel_agent("Cal", "Moira", cal, tmp_path),
    ]
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)
    stage = FaceStage(["Ada", "Bea", "Cal"])
    printed: list[str] = []
    chunks = [("You", "What are you hiding?")]
    stop_pump = asyncio.Event()

    async def pump() -> None:
        while not stop_pump.is_set():
            mixer.mix_block(1024)
            await asyncio.sleep(0.015)

    pumper = asyncio.create_task(pump())
    try:
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                synthesize=fake_synth,
                mixer=mixer,
                mode="channels",
                write=printed.append,
                max_utterances=2,
                stage=stage,
            ),
            timeout=5,
        )
    finally:
        stop_pump.set()
        await pumper

    ada_entries = [text for speaker, text in chunks if speaker == "Ada"]
    bea_entries = [text for speaker, text in chunks if speaker == "Bea"]
    assert ada_entries and bea_entries
    # Ada's unplayed second sentence ("kitchen pantry") was cut off and never entered transcript!
    assert "pantry" not in ada_entries[0]
    assert "oops" in ada_entries[0]
    assert "STOP SPOILING" in bea_entries[0]
    assert "[Ada dropped off]" in "".join(printed)


@pytest.mark.asyncio
async def test_collision_hold_keeps_both_girls_speaking_simultaneously(tmp_path):
    """When Ada replies [hold], both channels speak concurrently without dropping."""

    async def ada(_prov, messages, _turn):
        if "Decision (" in messages[1]["content"]:
            yield "[hold]"
            return
        yield "First sentence here. Second sentence stays audible to the very end."

    async def bea(_prov, _messages, _turn):
        await asyncio.sleep(0.04)
        yield "Talking right over you!"

    async def cal(_prov, _messages, _turn):
        yield "[idle]"

    agents = [
        _channel_agent("Ada", "Samantha", ada, tmp_path),
        _channel_agent("Bea", "Cori", bea, tmp_path),
        _channel_agent("Cal", "Moira", cal, tmp_path),
    ]
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)
    chunks = [("You", "Debate!")]
    stop_pump = asyncio.Event()

    async def pump() -> None:
        while not stop_pump.is_set():
            mixer.mix_block(2048)
            await asyncio.sleep(0.01)

    pumper = asyncio.create_task(pump())
    try:
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                synthesize=lambda _take, _v: _const_wav(0.65, 0.4),
                mixer=mixer,
                mode="channels",
                write=lambda _s: None,
                max_utterances=2,
            ),
            timeout=5,
        )
    finally:
        stop_pump.set()
        await pumper

    ada_text = next(text for speaker, text in chunks if speaker == "Ada")
    assert "very end." in ada_text


@pytest.mark.asyncio
async def test_max_huddle_rounds_forces_curtain_up_and_hide_notes_suppresses_output(tmp_path):
    """Endless [note]+[idle] huddles cap at 3 rounds, and --hide-notes suppresses note display."""
    ada_seen: list[str] = []

    async def ada(_prov, messages, _turn):
        prompt = messages[1]["content"]
        ada_seen.append(prompt)
        if "do not output [idle]" in prompt:
            yield "[note]Okay going live![/note] Finally speaking!"
            return
        yield "[note]Still huddling...[/note] [idle]"

    async def peer(_prov, _messages, _turn):
        yield "[idle]"

    agents = [
        _channel_agent("Ada", "Samantha", ada, tmp_path),
        _channel_agent("Bea", "Cori", peer, tmp_path),
    ]
    printed: list[str] = []
    stage = FaceStage(["Ada", "Bea"], show_notes=False)
    chunks = [("Topic", "go")]

    await asyncio.wait_for(
        run_chorus(
            agents,
            chunks,
            synthesize=lambda _take, _v: _const_wav(0.05, 0.2),
            play=lambda _wav: None,
            mode="channels",
            show_notes=False,
            write=printed.append,
            max_utterances=1,
            stage=stage,
        ),
        timeout=3,
    )

    assert chunks[-1] == ("Ada", "Finally speaking!")
    assert "[note" not in "".join(printed)
    assert stage.snapshot()["notes"] == []
    assert len(ada_seen) == 4  # 3 huddle waves + 1 forced curtain wave


def test_config_and_cli_flags_for_channels_turns_and_notes(tmp_path):
    cfg_default, _, _ = parse_args([])
    assert cfg_default.chorus_mode == "channels"
    assert cfg_default.show_notes is True

    cfg_turns, _, _ = parse_args(["--turns", "--hide-notes"])
    assert cfg_turns.chorus_mode == "turns"
    assert cfg_turns.chorus_simultaneous is False
    assert cfg_turns.show_notes is False

    cfg_chan, _, _ = parse_args(["--turns", "--channels", "--hide-notes", "--show-notes"])
    assert cfg_chan.chorus_mode == "channels"
    assert cfg_chan.show_notes is True

    toml_file = tmp_path / "c.toml"
    toml_file.write_text('[chorus]\nmode = "turns"\nshow_notes = false\n')
    loaded = load_config(toml_file, tmp_path)
    assert loaded.chorus_mode == "turns"
    assert loaded.chorus_simultaneous is False
    assert loaded.show_notes is False


@pytest.mark.asyncio
async def test_user_barge_in_cancels_channels_and_preserves_partial_utterance(tmp_path):
    """Mic barge-in mutes on first word, cancels active channels on utterance, and routes to addressed girl."""
    started = asyncio.Event()
    ada_calls = 0

    async def ada(_prov, _messages, _turn):
        nonlocal ada_calls
        ada_calls += 1
        if ada_calls == 1:
            yield "First clause came out now. "
            started.set()
            await asyncio.sleep(5.0)
            yield "Never reached."
            return
        yield "[idle]"

    async def bea(_prov, messages, _turn):
        if "Bea, take over!" in messages[1]["content"]:
            yield "Got it, taking the mic!"
            return
        yield "[idle]"

    agents = [
        _channel_agent("Ada", "Samantha", ada, tmp_path),
        _channel_agent("Bea", "Cori", bea, tmp_path),
    ]
    events: asyncio.Queue[UserEvent] = asyncio.Queue()
    chunks = [("You", "Tell me a long story")]

    task = asyncio.create_task(
        run_chorus(
            agents,
            chunks,
            synthesize=lambda _take, _v: _const_wav(0.05, 0.2),
            play=lambda _wav: None,
            mode="channels",
            write=lambda _s: None,
            max_utterances=2,
            user_events=events,
        )
    )
    await asyncio.wait_for(started.wait(), timeout=2.0)
    await asyncio.sleep(0.05)
    # Simulate user starting to speak into mic -> mute, then full utterance -> barge-in + route to Bea
    await events.put(UserEvent("barge_in", "Bea"))
    await asyncio.sleep(0.02)
    await events.put(UserEvent("utterance", "Bea, take over!"))
    await asyncio.wait_for(task, timeout=3.0)

    assert ("Ada", "First clause came out now.") in chunks
    assert ("You", "Bea, take over!") in chunks
    assert ("Bea", "Got it, taking the mic!") in chunks
    assert all("Never reached" not in text for _s, text in chunks)


@pytest.mark.asyncio
async def test_third_peer_sees_both_active_speakers_when_second_interjects(tmp_path):
    """Peer stagger ensures that if Bea interjects over Ada, Cal sees 2 active speakers and stays [idle]."""
    cal_prompts: list[str] = []

    ada_done = False
    bea_done = False

    async def ada(_prov, messages, _turn):
        nonlocal ada_done
        if "Decision (" in messages[1]["content"]:
            yield "[hold]"
            return
        if ada_done:
            yield "[idle]"
            return
        ada_done = True
        yield "Here is my opening explanation about band taxes. And here is my second sentence."

    async def bea(_prov, _messages, _turn):
        nonlocal bea_done
        if bea_done:
            yield "[idle]"
            return
        bea_done = True
        yield "Wait, hold on Ada! "

    async def cal(_prov, messages, _turn):
        prompt = messages[1]["content"]
        cal_prompts.append(prompt)
        yield "[idle]"

    agents = [
        _channel_agent("Ada", "Samantha", ada, tmp_path),
        _channel_agent("Bea", "Cori", bea, tmp_path),
        _channel_agent("Cal", "Moira", cal, tmp_path),
    ]
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)
    chunks = [("You", "Explain band taxes")]
    stop_pump = asyncio.Event()

    async def pump() -> None:
        while not stop_pump.is_set():
            mixer.mix_block(2048)
            await asyncio.sleep(0.01)

    pumper = asyncio.create_task(pump())
    try:
        await asyncio.wait_for(
            run_chorus(
                agents,
                chunks,
                synthesize=lambda _take, _v: _const_wav(0.5, 0.3),
                mixer=mixer,
                mode="channels",
                write=lambda _s: None,
                max_utterances=3,
            ),
            timeout=5,
        )
    finally:
        stop_pump.set()
        await pumper

    assert cal_prompts
    assert any("2 speakers are ALREADY talking at once" in p for p in cal_prompts)

