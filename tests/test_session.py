import asyncio
import time

import pytest

from voice_llm.provider import Provider
from voice_llm.session import RetryableStatus, Session, join_segments


def _provider(name: str, model: str = "fake") -> Provider:
    return Provider(
        name=name,
        base_url="http://127.0.0.1",
        api_key="test",
        model=model,
        include_stream_usage=False,
        disable_thinking=False,
    )


def _session(
    complete, *, fallback=None, first=3.0, gap=2.0, tmp_path, max_turns=10, sing_flush="block"
) -> Session:
    return Session(
        _provider("primary"),
        system_prompt="You are a voice assistant.",
        max_turns=max_turns,
        metrics_path=tmp_path / "latency.jsonl",
        complete=complete,
        first_token_timeout=first,
        inter_token_timeout=gap,
        fallback=fallback,
        sing_flush=sing_flush,
    )


@pytest.mark.asyncio
async def test_queue_yields_before_generation_finishes(tmp_path):
    release = asyncio.Event()

    async def complete(provider, messages, turn):
        yield "Hello, "
        await release.wait()
        yield "friend."

    session = _session(complete, tmp_path=tmp_path)
    turn = session.start_turn("hi")
    saw_running = asyncio.Event()
    got = []

    async def reader():
        async for segment in session.iter_segments(turn):
            got.append(segment)
            if len(got) == 1:
                assert turn.task is not None and not turn.task.done()
                saw_running.set()

    reader_task = asyncio.create_task(reader())
    await asyncio.wait_for(saw_running.wait(), timeout=1)
    release.set()
    await reader_task
    assert [segment.text for segment in got][0] == "Hello,"
    assert session.history.turns[-1][1].startswith("Hello,")


@pytest.mark.asyncio
async def test_cancel_at_300ms_drains_queue_and_keeps_client_usable(tmp_path):
    async def complete(provider, messages, turn):
        text = "Hi, there friend. This reply keeps generating well past the interrupt point."
        for char in text:
            await asyncio.sleep(0.05)
            yield char

    session = _session(complete, tmp_path=tmp_path)
    turn = session.start_turn("hello")
    got = []

    async def reader():
        async for segment in session.iter_segments(turn):
            got.append(segment.text)

    reader_task = asyncio.create_task(reader())
    await asyncio.sleep(0.3)
    session.cancel()
    await reader_task

    assert turn.cancelled
    assert turn.queue.empty()
    assert session.history.turns[-1] == ("hello", join_segments(got))
    assert session.last_stats is not None and session.last_stats.cancelled

    async def follow_up(provider, messages, turn):
        yield "Back again."

    session._complete = follow_up
    again = session.start_turn("again")
    texts = []
    async for segment in session.iter_segments(again):
        texts.append(segment.text)
    assert texts == ["Back again."]
    assert session.history.turns[-1][0] == "again"


@pytest.mark.asyncio
async def test_reasoning_heartbeat_does_not_burn_first_token_budget(tmp_path):
    async def complete(provider, messages, turn):
        yield ""
        await asyncio.sleep(0.2)
        yield "Hi"

    session = _session(complete, first=0.05, gap=0.5, tmp_path=tmp_path)
    texts = []
    async for segment in session.stream_reply(session.history.messages_for("hi")):
        texts.append(segment.text)
    assert texts == ["Hi"]
    assert session.last_stats is not None
    assert session.last_stats.ttft_ms is not None
    assert session.last_stats.ttft_ms > 50


@pytest.mark.asyncio
async def test_first_token_timeout_uses_fallback_once(tmp_path):
    seen = []

    async def complete(provider, messages, turn):
        seen.append(provider.name)
        if provider.name == "primary":
            await asyncio.sleep(0.3)
            yield "too late"
        else:
            yield "Ready now."

    session = _session(
        complete,
        fallback=_provider("fallback", "backup"),
        first=0.05,
        tmp_path=tmp_path,
    )
    texts = []
    async for segment in session.stream_reply(session.history.messages_for("hi")):
        texts.append(segment.text)
    assert seen == ["primary", "fallback"]
    assert texts == ["Ready now."]


@pytest.mark.asyncio
async def test_stall_warns_and_falls_back_once(tmp_path, caplog):
    seen = []

    async def complete(provider, messages, turn):
        seen.append(provider.name)
        if provider.name == "primary":
            yield "Hi"
            await asyncio.sleep(0.4)
            yield " there."
        else:
            yield "Fallback ready."

    session = _session(
        complete,
        fallback=_provider("fallback", "backup"),
        gap=0.1,
        tmp_path=tmp_path,
    )
    with caplog.at_level("WARNING"):
        texts = []
        async for segment in session.stream_reply(session.history.messages_for("hi")):
            texts.append(segment.text)
    assert seen == ["primary", "fallback"]
    assert texts == ["Fallback ready."]
    assert any("stalled" in record.message for record in caplog.records)


@pytest.mark.asyncio
async def test_stall_after_speech_ends_the_turn_without_raising(tmp_path):
    async def complete(provider, messages, turn):
        yield "Hello, "
        await asyncio.sleep(0.2)
        yield "friend."

    session = _session(complete, gap=0.05, tmp_path=tmp_path)
    turn = session.start_turn("hi")
    texts = []
    async for segment in session.iter_segments(turn):
        texts.append(segment.text)
    assert texts[0] == "Hello,"
    assert turn.task is not None
    await turn.task


@pytest.mark.asyncio
async def test_429_retries_once_with_capped_backoff(tmp_path):
    calls = {"n": 0}

    async def complete(provider, messages, turn):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RetryableStatus(429, retry_after=5)
        yield "Recovered."

    session = _session(complete, tmp_path=tmp_path)
    started = time.perf_counter()
    texts = []
    async for segment in session.stream_reply(session.history.messages_for("hi")):
        texts.append(segment.text)
    elapsed = time.perf_counter() - started
    assert calls["n"] == 2
    assert texts == ["Recovered."]
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_start_messages_skips_history_and_flushes_notes(tmp_path):
    seen = {}

    async def complete(provider, messages, turn):
        seen["messages"] = messages
        yield "[sing]hel(C4,1) "
        yield "lo(E4,1)[/sing]"

    session = _session(complete, tmp_path=tmp_path, sing_flush="note")
    turn = session.start_messages(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "transcript"}]
    )
    texts = []
    async for segment in session.iter_segments(turn):
        texts.append(segment.text)
    assert texts == ["hel(C4,1)", "lo(E4,1)"]
    assert seen["messages"][0]["content"] == "sys"
    assert seen["messages"][1]["content"] == "transcript"
    assert session.history.turns == []


@pytest.mark.asyncio
async def test_history_keeps_last_n_turns(tmp_path):
    async def complete(provider, messages, turn):
        yield "ok."

    session = _session(complete, tmp_path=tmp_path, max_turns=2)
    for index in range(3):
        turn = session.start_turn(f"user-{index}")
        async for _segment in session.iter_segments(turn):
            pass
    assert [user for user, _assistant in session.history.turns] == ["user-1", "user-2"]
