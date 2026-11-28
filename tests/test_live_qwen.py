import asyncio
import json
from pathlib import Path

import pytest

from voice_llm.provider import cheaper_inference, load_api_key
from voice_llm.session import Session

pytestmark = pytest.mark.live


def _session() -> Session:
    root = Path(__file__).resolve().parents[1]
    provider = cheaper_inference(load_api_key(root / "hosts.env"))
    system = (root / "prompts" / "system.txt").read_text()
    return Session(provider, system_prompt=system, metrics_path=root / "logs" / "latency.jsonl")


@pytest.mark.asyncio
async def test_live_qwen_streams_and_survives_barge_in():
    session = _session()
    client = session.client
    await session.warmup()

    turn = session.start_turn(
        "Say exactly this and nothing else: Hello, this is a live streaming check."
    )
    segments = []
    async for segment in session.iter_segments(turn):
        segments.append(segment)
        print(f"segment[{segment.index}] {segment.kind} emotion={segment.emotion!r} {segment.text!r}", flush=True)

    assert segments
    spoken = " ".join(segment.text for segment in segments)
    assert "<think>" not in spoken.lower()
    stats = session.last_stats
    assert stats is not None
    assert stats.model == session.provider.model
    assert stats.ttft_ms is not None
    assert stats.first_segment_ms is not None
    assert stats.saw_think is False
    assert stats.reasoning_before_content is False
    assert stats.cancelled is False
    print(json.dumps(stats.as_dict()), flush=True)

    interrupt = session.start_turn(
        "Count from one to thirty, with a comma after every number, and do not stop early."
    )

    async def consume():
        async for segment in session.iter_segments(interrupt):
            print(f"interrupt[{segment.index}] {segment.text!r}", flush=True)

    consumer = asyncio.create_task(consume())
    await asyncio.sleep(0.3)
    session.cancel()
    await consumer

    assert interrupt.cancelled
    assert interrupt.queue.empty()
    assert session.client is client

    follow = session.start_turn("Say hi.")
    follow_text = []
    async for segment in session.iter_segments(follow):
        follow_text.append(segment.text)
        print(f"follow[{segment.index}] {segment.text!r}", flush=True)
    assert follow_text
    assert session.client is client
