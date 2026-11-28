import asyncio

import pytest

from voice_llm.chat import CONTINUE, run_dialogue
from voice_llm.provider import Provider
from voice_llm.session import Session


def _session(complete, tmp_path) -> Session:
    provider = Provider(
        name="primary",
        base_url="http://127.0.0.1",
        api_key="test",
        model="fake",
        include_stream_usage=False,
        disable_thinking=False,
    )
    return Session(
        provider,
        system_prompt="You are a voice assistant.",
        metrics_path=tmp_path / "latency.jsonl",
        complete=complete,
        max_tokens=2048,
    )


@pytest.mark.asyncio
async def test_typed_line_interrupts_and_becomes_the_next_turn(tmp_path):
    calls = {"n": 0}

    async def complete(provider, messages, turn):
        calls["n"] += 1
        user = messages[-1]["content"]
        if user == "tell me a story":
            yield "Once upon a time, "
            await asyncio.sleep(0.3)
            yield "the tale went on far too long and should be cut off."
        elif user == CONTINUE:
            await asyncio.sleep(5)
            yield "still going and should have been interrupted."
        else:
            yield f"Heard {user}."

    session = _session(complete, tmp_path)
    lines: asyncio.Queue[str | None] = asyncio.Queue()
    spoken: list[str] = []

    async def feed() -> None:
        await lines.put("tell me a story")
        await asyncio.sleep(0.08)
        await lines.put("what did you hear?")
        await asyncio.sleep(0.3)
        await lines.put("exit")

    output: list[str] = []
    feeder = asyncio.create_task(feed())
    await run_dialogue(session, lines, write=output.append)
    await feeder

    text = "".join(output)
    assert "Once upon a time," in text
    assert "far too long" not in text
    assert "Heard what did you hear?" in text
    assert "still going" not in text
    assert calls["n"] == 2
    assert session.history.turns[0][0] == "tell me a story"
    assert "far too long" not in session.history.turns[0][1]
    assert session.history.turns[1][0] == "what did you hear?"
    spoken.append(text)


@pytest.mark.asyncio
async def test_finished_reply_waits_for_the_user(tmp_path):
    calls = {"n": 0}

    async def complete(provider, messages, turn):
        calls["n"] += 1
        user = messages[-1]["content"]
        if user == CONTINUE:
            yield "and I did not stop."
            return
        yield "Hello there."

    session = _session(complete, tmp_path)
    lines: asyncio.Queue[str | None] = asyncio.Queue()

    async def feed() -> None:
        await lines.put("hi")
        await asyncio.sleep(0.05)
        await lines.put("exit")

    output: list[str] = []
    feeder = asyncio.create_task(feed())
    await run_dialogue(session, lines, write=output.append)
    await feeder
    assert calls["n"] == 1
    assert "Hello there." in "".join(output)
    assert "and I did not stop." not in "".join(output)
    assert session.history.turns[0][0] == "hi"


@pytest.mark.asyncio
async def test_recycle_sends_the_continue_prompt(tmp_path):
    calls = {"n": 0}

    async def complete(provider, messages, turn):
        calls["n"] += 1
        if calls["n"] == 1:
            yield "Hello there."
            return
        yield "still going."

    session = _session(complete, tmp_path)
    lines: asyncio.Queue[str | None] = asyncio.Queue()

    async def feed() -> None:
        await lines.put("hi")
        await asyncio.sleep(0.05)
        await lines.put("exit")

    output: list[str] = []
    feeder = asyncio.create_task(feed())
    await run_dialogue(session, lines, write=output.append, recycle=True)
    await feeder
    assert calls["n"] >= 2
    assert "Hello there." in "".join(output)
    assert session.history.turns[0][0] == "hi"


@pytest.mark.asyncio
async def test_blank_enter_stops_speech_and_returns_to_the_prompt(tmp_path):
    async def complete(provider, messages, turn):
        yield "Hello, "
        await asyncio.sleep(0.05)
        yield "still here and should have been cut off."

    session = _session(complete, tmp_path)
    lines: asyncio.Queue[str | None] = asyncio.Queue()

    async def feed() -> None:
        await lines.put("hi")
        await asyncio.sleep(0.01)
        await lines.put("")
        await asyncio.sleep(0.05)
        await lines.put("exit")

    output: list[str] = []
    feeder = asyncio.create_task(feed())
    await run_dialogue(session, lines, write=output.append)
    await feeder
    text = "".join(output)
    assert "Hello," in text
    assert "still here" not in text
    assert "you>" in text
