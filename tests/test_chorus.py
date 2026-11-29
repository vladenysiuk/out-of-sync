import asyncio
import threading

import numpy as np
import pytest

from voice_llm.chorus import (
    Agent,
    _pause_command,
    identity_prompt,
    markup_from_segments,
    run_chorus,
    turn_messages,
)
from voice_llm.chunker import Segment
from voice_llm.provider import Provider
from voice_llm.session import Session
from voice_llm.sing import SAMPLE_RATE, Take, VoiceMixer, samples_to_wav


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


def test_pause_command_drops_a_stale_hold() -> None:
    assert _pause_command("1:1", 0) == (1, True)
    assert _pause_command("2:0", 1) == (2, False)
    assert _pause_command("1:1", 2) is None
    assert _pause_command("0", 2) == (2, False)
    assert _pause_command("1", 0) == (0, True)


def test_identity_names_the_singer():
    text = identity_prompt("Sing.", "Bea", ["Ada", "Bea", "Cal"])
    assert text.startswith("Sing.")
    assert "You are Bea." in text
    assert "The other speakers are Ada, Cal." in text
    assert "Reply with only your own next line." in text


def test_turn_messages_keep_the_latest_chunks():
    messages = turn_messages("sys", "Cal", [("Topic", "hi"), ("Ada", "a"), ("Bea", "b")], 2)
    body = messages[1]["content"]
    assert messages[0]["content"] == "sys"
    assert "Topic:" not in body
    assert "Ada: a" in body
    assert "Bea: b" in body
    assert body.endswith("Your turn, Cal.")


def test_markup_wraps_flushed_syllables():
    segments = [
        Segment("sing", "hel(C4,1)", "happy", 0),
        Segment("sing", "lo(E4,1)", "happy", 1),
    ]
    assert markup_from_segments(segments) == "[emotion=happy] [sing]hel(C4,1) lo(E4,1)[/sing]"


def test_markup_rebuilds_mixed_speech_rap_and_sing():
    segments = [
        Segment("speech", "Hold up.", "excited", 0),
        Segment("rap", "Check the mic", "excited", 1),
        Segment("rap", "Drop the beat", "excited", 2),
        Segment("sing", "yeah(A3,1)", "excited", 3),
    ]
    assert (
        markup_from_segments(segments)
        == "[emotion=excited] Hold up. [rap]Check the mic / Drop the beat[/rap] [sing]yeah(A3,1)[/sing]"
    )


@pytest.mark.asyncio
async def test_next_agent_starts_while_the_previous_voice_is_playing(tmp_path):
    """Bea generates during Ada's playback. Cal waits until Ada has finished playing."""
    ada_playing = threading.Event()
    ada_release = threading.Event()
    ada_finished = threading.Event()
    seen: list[tuple[str, str]] = []
    heard: dict[str, list] = {}

    def synthesize(take: Take, voice: str) -> bytes:
        seen.append((take.text, voice))
        return voice.encode()

    def play(wav: bytes) -> None:
        if wav == b"Samantha":
            ada_playing.set()
            assert ada_release.wait(timeout=2)
            ada_finished.set()

    async def ada(provider, messages, turn):
        yield "[sing]hi(C4,1)[/sing]"
        assert await asyncio.to_thread(ada_playing.wait, 2)

    async def bea(provider, messages, turn):
        heard["bea"] = messages
        assert ada_playing.is_set()
        assert not ada_finished.is_set()
        ada_release.set()
        yield "[sing]ha(D4,1)[/sing]"

    async def cal(provider, messages, turn):
        heard["cal"] = messages
        assert ada_finished.is_set()
        yield "[sing]ho(E4,1)[/sing]"

    agents = [
        _agent("Ada", "Samantha", ada, tmp_path),
        _agent("Bea", "Daniel", bea, tmp_path),
        _agent("Cal", "Moira", cal, tmp_path),
    ]
    chunks = [("Topic", "start")]
    await asyncio.wait_for(
        run_chorus(
            agents,
            chunks,
            synthesize=synthesize,
            play=play,
            write=lambda _text: None,
            max_utterances=3,
        ),
        timeout=3,
    )
    assert [name for name, _text in chunks] == ["Topic", "Ada", "Bea", "Cal"]
    assert "hi(C4,1)" in chunks[1][1]
    user = heard["bea"][1]["content"]
    assert "Topic: start" in user
    assert "Ada:" in user
    assert "hi(C4,1)" in user
    assert user.endswith("Your turn, Bea.")
    assert "You are Bea." in heard["bea"][0]["content"]
    assert "Ada:" in heard["cal"][1]["content"]
    assert ("hi", "Samantha") in seen
    assert ("ha", "Daniel") in seen
    assert ("ho", "Moira") in seen


@pytest.mark.asyncio
async def test_three_voices_sing_simultaneously_through_mixer(tmp_path):
    """In simultaneous mode, Ada, Bea, and Cal all start before any finishes."""
    all_started = asyncio.Event()
    started = 0

    async def make_turn(line: str):
        nonlocal started
        started += 1
        if started == 3:
            all_started.set()
        await asyncio.wait_for(all_started.wait(), timeout=2)
        yield line

    async def ada(provider, messages, turn):
        async for chunk in make_turn("[sing]do(C4,0.5)[/sing]"):
            yield chunk

    async def bea(provider, messages, turn):
        async for chunk in make_turn("[sing]mi(E4,0.5)[/sing]"):
            yield chunk

    async def cal(provider, messages, turn):
        async for chunk in make_turn("[sing]sol(G4,0.5)[/sing]"):
            yield chunk

    tone = samples_to_wav(np.full(512, 0.5, dtype=np.float32), SAMPLE_RATE)
    mixer = VoiceMixer(["Ada", "Bea", "Cal"], open_stream=False)

    async def pump_mixer(stop: asyncio.Event) -> list:
        blocks = []
        while not stop.is_set():
            block = mixer.mix_block(256)
            if float(abs(block).max()) > 0:
                blocks.append(block)
            await asyncio.sleep(0.005)
        return blocks

    agents = [
        _agent("Ada", "Samantha", ada, tmp_path),
        _agent("Bea", "Daniel", bea, tmp_path),
        _agent("Cal", "Moira", cal, tmp_path),
    ]
    chunks = [("Topic", "chord")]
    stop_pump = asyncio.Event()
    pumper = asyncio.create_task(pump_mixer(stop_pump))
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
            ),
            timeout=3,
        )
    finally:
        stop_pump.set()
        blocks = await pumper

    assert [name for name, _ in chunks] == ["Topic", "Ada", "Bea", "Cal"]
    assert blocks, "expected mixed stereo audio blocks from the 3 simultaneous voices"
