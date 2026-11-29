"""Streaming replies, barge-in, history, and retries."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI

from voice_llm.chunker import Chunker, Segment, SingFlush
from voice_llm.metrics import TurnStats, log_turn
from voice_llm.motions import motion_tags_from_tool_calls
from voice_llm.places import place_tags_from_tool_calls
from voice_llm.props import tags_from_tool_calls
from voice_llm.provider import Provider, build_client

log = logging.getLogger("voice_llm")

ContentFn = Callable[[Provider, list[dict], "Turn | None"], AsyncIterator[str]]

FIRST_TOKEN_TIMEOUT = 3.0
# The director answers with one JSON object. Thinking is off, but a slow
# gateway still gets longer than a singer's first syllable.
DIRECTOR_FIRST_TOKEN_TIMEOUT = 12.0
# Later gaps must survive a provider pause. A 2s cap was cancelling live replies.
INTER_TOKEN_TIMEOUT = 20.0
MAX_BACKOFF = 0.4


class FirstTokenTimeout(TimeoutError):
    """No content token within the first-token budget."""


class StallTimeout(TimeoutError):
    """The stream went quiet between content tokens."""


class RetryableStatus(Exception):
    def __init__(self, status_code: int, retry_after: float | None = None) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.retry_after = retry_after


@dataclass
class Turn:
    user_text: str
    queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    task: asyncio.Task | None = None
    stream: object | None = None
    cancelled: bool = False
    history_done: bool = False
    sentinel_sent: bool = False
    extends: bool = False
    record: bool = True
    tools: list | None = None


class ThinkFilter:
    """Drop ``<think>...</think>`` even when the tags arrive split across tokens."""

    def __init__(self) -> None:
        self._buf = ""
        self._dropping = False
        self.saw = False

    def feed(self, text: str) -> str:
        self._buf += text
        out: list[str] = []
        while self._buf:
            if self._dropping:
                end = self._buf.lower().find("</think>")
                if end < 0:
                    if len(self._buf) > len("</think>"):
                        self._buf = self._buf[-(len("</think>") - 1) :]
                    return "".join(out)
                self._buf = self._buf[end + len("</think>") :]
                self._dropping = False
                continue
            start = self._buf.lower().find("<think>")
            if start < 0:
                hold = _suffix_prefix_len(self._buf.lower(), "<think>")
                emit = self._buf[:-hold] if hold else self._buf
                self._buf = self._buf[-hold:] if hold else ""
                out.append(emit)
                return "".join(out)
            self.saw = True
            out.append(self._buf[:start])
            self._buf = self._buf[start + len("<think>") :]
            self._dropping = True
        return "".join(out)

    def finish(self) -> str:
        if self._dropping:
            self._buf = ""
            return ""
        tail = self._buf
        self._buf = ""
        return tail


class History:
    def __init__(self, system_prompt: str, max_turns: int = 10) -> None:
        self.system_prompt = system_prompt
        self.max_turns = max_turns
        self.turns: list[tuple[str, str]] = []

    def messages_for(self, user_text: str) -> list[dict]:
        messages: list[dict] = [{"role": "system", "content": self.system_prompt}]
        for user, assistant in self.turns:
            messages.append({"role": "user", "content": user})
            messages.append({"role": "assistant", "content": assistant})
        messages.append({"role": "user", "content": user_text})
        return messages

    def commit(self, user_text: str, assistant_text: str) -> None:
        self.turns.append((user_text, assistant_text))
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]


def join_segments(parts: list[str]) -> str:
    text = ""
    for part in parts:
        if not part:
            continue
        if text and not text[-1].isspace() and not part[0].isspace():
            text += " "
        text += part
    return text


def _suffix_prefix_len(text: str, marker: str) -> int:
    limit = min(len(text), len(marker) - 1)
    for size in range(limit, 0, -1):
        if marker.startswith(text[-size:]):
            return size
    return 0


def _retry_after(exc: APIStatusError) -> float | None:
    response = getattr(exc, "response", None)
    if response is None:
        return None
    raw = response.headers.get("retry-after")
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


async def close_stream(stream: object | None) -> None:
    if stream is None:
        return
    close = getattr(stream, "close", None)
    try:
        if close is not None:
            result = close()
            if isinstance(result, Awaitable):
                await result
            return
        response = getattr(stream, "response", None)
        if response is not None and hasattr(response, "aclose"):
            await response.aclose()
    except Exception:
        log.debug("failed to close stream", exc_info=True)


def _absorb_tool_calls(found: dict[int, dict[str, str]], delta: object) -> None:
    calls = getattr(delta, "tool_calls", None)
    if not calls:
        return
    for item in calls:
        index = int(getattr(item, "index", 0) or 0)
        slot = found.setdefault(index, {"id": "", "name": "", "arguments": ""})
        call_id = getattr(item, "id", None)
        if call_id:
            slot["id"] = str(call_id)
        function = getattr(item, "function", None)
        if function is None:
            continue
        name = getattr(function, "name", None)
        if name:
            slot["name"] += str(name)
        arguments = getattr(function, "arguments", None)
        if arguments:
            slot["arguments"] += str(arguments)


def _delta_reasoning(delta: object) -> str | None:
    for name in ("reasoning_content", "reasoning"):
        value = getattr(delta, name, None)
        if value:
            return value if isinstance(value, str) else str(value)
    extra = getattr(delta, "model_extra", None) or {}
    if isinstance(extra, dict):
        for name in ("reasoning_content", "reasoning"):
            value = extra.get(name)
            if value:
                return value if isinstance(value, str) else str(value)
    return None


class Session:
    """Persistent client, streaming replies, and a queue the TTS stage can drain."""

    def __init__(
        self,
        provider: Provider,
        *,
        system_prompt: str,
        max_turns: int = 10,
        client: AsyncOpenAI | None = None,
        metrics_path: Path | None = Path("logs/latency.jsonl"),
        complete: ContentFn | None = None,
        first_token_timeout: float = FIRST_TOKEN_TIMEOUT,
        inter_token_timeout: float = INTER_TOKEN_TIMEOUT,
        fallback: Provider | None = None,
        max_tokens: int | None = None,
        sing_flush: SingFlush = "block",
    ) -> None:
        self.provider = provider
        self.fallback = fallback if fallback is not None else provider.fallback
        self.history = History(system_prompt, max_turns=max_turns)
        self.metrics_path = metrics_path
        self._complete = complete
        self.first_token_timeout = first_token_timeout
        self.inter_token_timeout = inter_token_timeout
        self._clients: dict[str, AsyncOpenAI] = {}
        if client is not None:
            self._clients[provider.name] = client
        elif complete is None:
            self._clients[provider.name] = build_client(provider)
        self.max_tokens = max_tokens
        self.sing_flush = sing_flush
        self._turn: Turn | None = None
        self._spoken: list[str] = []
        self.last_stats: TurnStats | None = None

    @property
    def client(self) -> AsyncOpenAI:
        return self._client_for(self.provider)

    def _client_for(self, provider: Provider) -> AsyncOpenAI:
        existing = self._clients.get(provider.name)
        if existing is None:
            existing = build_client(provider)
            self._clients[provider.name] = existing
        return existing

    async def warmup(self) -> None:
        """Open the connection with a one-token streamed request."""
        stream = await self._open_stream(
            self.provider,
            [{"role": "user", "content": "ping"}],
            None,
            limit=1,
        )
        try:
            async for _chunk in stream:
                pass
        finally:
            await close_stream(stream)

    def start_turn(self, user_text: str, *, extend: bool = False) -> Turn:
        """Start a reply. ``extend`` appends to the previous assistant turn."""
        return self._begin(
            self.history.messages_for(user_text),
            user_text=user_text,
            extend=extend,
            record=True,
        )

    def start_messages(self, messages: list[dict], *, tools: list | None = None) -> Turn:
        """Stream ``messages`` without writing them into history."""
        return self._begin(messages, user_text="", extend=False, record=False, tools=tools)

    async def complete_text(self, messages: list[dict]) -> str:
        """Collect raw text from ``messages`` without ``Chunker`` splitting or tag stripping."""
        provider = self.provider
        attempt = 0
        while True:
            stats = TurnStats(provider=provider.name, model=provider.model)
            turn = Turn(user_text="", record=False)
            self._turn = turn
            chunks: list[str] = []
            try:
                async for text in self._timed_contents(provider, messages, turn, stats):
                    if turn.cancelled:
                        break
                    chunks.append(text)
                stats.cancelled = turn.cancelled
                self._finish_stats(stats)
                return "".join(chunks)
            except asyncio.CancelledError:
                stats.cancelled = True
                self._finish_stats(stats)
                raise
            except (FirstTokenTimeout, StallTimeout):
                if attempt or self.fallback is None or chunks:
                    self._finish_stats(stats)
                    raise
                attempt += 1
                provider = self.fallback
            except RetryableStatus as exc:
                if attempt:
                    self._finish_stats(stats)
                    raise
                attempt += 1
                delay = exc.retry_after if exc.retry_after is not None else 0.2
                await asyncio.sleep(min(max(delay, 0.0), MAX_BACKOFF))

    def _begin(
        self,
        messages: list[dict],
        *,
        user_text: str,
        extend: bool,
        record: bool,
        tools: list | None = None,
    ) -> Turn:
        turn = Turn(user_text=user_text, extends=extend, record=record, tools=tools)
        self._turn = turn
        self._spoken = []

        async def produce() -> None:
            try:
                async for segment in self.stream_reply(messages):
                    if turn.cancelled:
                        break
                    turn.queue.put_nowait(segment)
            except asyncio.CancelledError:
                pass
            except (FirstTokenTimeout, StallTimeout):
                # stream_reply already logged the timeout. Ending here keeps the
                # text already queued and avoids an unretrieved task exception.
                pass
            except Exception:
                log.warning("reply failed", exc_info=True)
            finally:
                if not turn.sentinel_sent:
                    turn.queue.put_nowait(None)
                    turn.sentinel_sent = True

        turn.task = asyncio.create_task(produce())
        return turn

    async def iter_segments(self, turn: Turn) -> AsyncIterator[Segment]:
        """Dequeue segments for TTS. Each dequeue is committed to history."""
        while True:
            segment = await turn.queue.get()
            if segment is None:
                self._commit_if_needed(turn)
                return
            if turn.cancelled:
                continue
            self._spoken.append(segment.text)
            yield segment

    def cancel(self) -> None:
        """Stop the in-flight stream, drop unspoken segments, keep the client."""
        turn = self._turn
        if turn is None or turn.cancelled:
            return
        turn.cancelled = True
        stream = turn.stream
        if stream is not None:
            asyncio.get_running_loop().create_task(close_stream(stream))
        if turn.task is not None and not turn.task.done():
            turn.task.cancel()
        self._drain(turn.queue)
        self._commit_if_needed(turn)
        if not turn.sentinel_sent:
            turn.queue.put_nowait(None)
            turn.sentinel_sent = True

    async def stream_reply(self, messages: list[dict]) -> AsyncIterator[Segment]:
        provider = self.provider
        attempt = 0
        while True:
            stats = TurnStats(provider=provider.name, model=provider.model)
            chunker = Chunker(sing_flush=self.sing_flush)
            count = 0
            try:
                async for text in self._timed_contents(provider, messages, self._turn, stats):
                    for segment in chunker.push(text):
                        if stats.first_segment_ms is None and stats.sent_perf is not None:
                            stats.first_segment_ms = (time.perf_counter() - stats.sent_perf) * 1000
                        count += 1
                        yield segment
                for segment in chunker.finish():
                    if stats.first_segment_ms is None and stats.sent_perf is not None:
                        stats.first_segment_ms = (time.perf_counter() - stats.sent_perf) * 1000
                    count += 1
                    yield segment
                stats.segments = count
                stats.cancelled = bool(self._turn and self._turn.cancelled)
                self._finish_stats(stats)
                return
            except asyncio.CancelledError:
                stats.segments = count
                stats.cancelled = True
                self._finish_stats(stats)
                raise
            except (FirstTokenTimeout, StallTimeout) as exc:
                giving_up = bool(attempt or self.fallback is None or count)
                if isinstance(exc, StallTimeout):
                    log.warning(
                        "stream stalled for more than %.2fs between tokens on %s",
                        self.inter_token_timeout,
                        provider.name,
                    )
                elif giving_up:
                    log.warning(
                        "no content token within %.2fs on %s",
                        self.first_token_timeout,
                        provider.name,
                    )
                if giving_up:
                    stats.segments = count
                    self._finish_stats(stats)
                    raise
                attempt += 1
                provider = self.fallback
            except RetryableStatus as exc:
                if attempt:
                    stats.segments = count
                    self._finish_stats(stats)
                    raise
                attempt += 1
                delay = exc.retry_after if exc.retry_after is not None else 0.2
                await asyncio.sleep(min(max(delay, 0.0), MAX_BACKOFF))

    async def _timed_contents(
        self,
        provider: Provider,
        messages: list[dict],
        turn: Turn | None,
        stats: TurnStats,
    ) -> AsyncIterator[str]:
        agen = self._content_tokens(provider, messages, turn, stats)
        sent = time.perf_counter()
        stats.sent_perf = sent
        stats.t_request_sent = time.time()
        last: float | None = None
        try:
            while True:
                timeout = self.first_token_timeout if last is None else self.inter_token_timeout
                try:
                    text = await asyncio.wait_for(agen.__anext__(), timeout)
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError as exc:
                    now = time.perf_counter()
                    if last is None:
                        raise FirstTokenTimeout() from exc
                    stats.gaps.append((now - last) * 1000)
                    raise StallTimeout() from exc
                now = time.perf_counter()
                # Empty yields are reasoning-token heartbeats. They keep a live
                # think-stream from burning the first-token budget, and a socket
                # that sends nothing still dies at that budget.
                if not text:
                    last = now
                    continue
                if stats.ttft_ms is None:
                    stats.ttft_ms = (now - sent) * 1000
                if last is not None:
                    stats.gaps.append((now - last) * 1000)
                last = now
                stats.token_count += 1
                yield text
        finally:
            stats.total_ms = (time.perf_counter() - sent) * 1000
            await agen.aclose()

    async def _content_tokens(
        self,
        provider: Provider,
        messages: list[dict],
        turn: Turn | None,
        stats: TurnStats,
    ) -> AsyncIterator[str]:
        if self._complete is not None:
            async for text in self._complete(provider, messages, turn):
                if text is None:
                    continue
                yield text
            return

        think = ThinkFilter()
        stream = None
        content_seen = False
        tool_calls: dict[int, dict[str, str]] = {}
        try:
            tools = turn.tools if turn is not None else None
            stream = await self._open_stream(provider, messages, tools)
            if turn is not None:
                turn.stream = stream
            async for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None and getattr(usage, "completion_tokens", None) is not None:
                    stats.completion_tokens = usage.completion_tokens
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = choices[0].delta
                _absorb_tool_calls(tool_calls, delta)
                reasoning = _delta_reasoning(delta)
                content = getattr(delta, "content", None)
                if reasoning and reasoning.strip() and not content_seen:
                    stats.reasoning_before_content = True
                    if not content:
                        yield ""
                        continue
                if not content:
                    continue
                visible = think.feed(content)
                if visible:
                    content_seen = True
                    yield visible
            tail = think.finish()
            if tail:
                content_seen = True
                yield tail
            if tool_calls:
                calls = [tool_calls[index] for index in sorted(tool_calls)]
                tag_text = " ".join(
                    part
                    for part in (
                        tags_from_tool_calls(calls),
                        motion_tags_from_tool_calls(calls),
                        place_tags_from_tool_calls(calls),
                    )
                    if part
                )
                if tag_text:
                    content_seen = True
                    yield tag_text
        except APIStatusError as exc:
            if exc.status_code == 429 or 500 <= exc.status_code <= 599:
                raise RetryableStatus(exc.status_code, _retry_after(exc)) from exc
            raise
        except (APITimeoutError, APIConnectionError) as exc:
            raise FirstTokenTimeout() from exc
        finally:
            stats.saw_think = think.saw
            if turn is not None and turn.stream is stream:
                turn.stream = None
            await close_stream(stream)

    async def _open_stream(
        self,
        provider: Provider,
        messages: list[dict],
        tools: list | None,
        *,
        limit: int | None = None,
    ) -> object:
        kwargs = provider.completion_kwargs(self.max_tokens if limit is None else limit)
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        client = self._client_for(provider)
        try:
            return await client.chat.completions.create(
                model=provider.model,
                messages=messages,
                stream=True,
                **kwargs,
            )
        except APIStatusError as exc:
            if exc.status_code != 400:
                raise
            if "reasoning_effort" in kwargs:
                kwargs.pop("reasoning_effort", None)
                try:
                    return await client.chat.completions.create(
                        model=provider.model,
                        messages=messages,
                        stream=True,
                        **kwargs,
                    )
                except APIStatusError as retry_exc:
                    if retry_exc.status_code != 400 or "tools" not in kwargs:
                        raise
            if "tools" not in kwargs:
                raise
            kwargs.pop("tools", None)
            kwargs.pop("tool_choice", None)
            return await client.chat.completions.create(
                model=provider.model,
                messages=messages,
                stream=True,
                **kwargs,
            )

    def _finish_stats(self, stats: TurnStats) -> None:
        if stats.total_ms is None and stats.sent_perf is not None:
            stats.total_ms = (time.perf_counter() - stats.sent_perf) * 1000
        self.last_stats = stats
        if self.metrics_path is not None and stats.t_request_sent is not None:
            log_turn(self.metrics_path, stats)

    def _commit_if_needed(self, turn: Turn) -> None:
        if turn.history_done:
            return
        turn.history_done = True
        if not turn.record:
            return
        spoken = join_segments(self._spoken)
        if turn.extends:
            if spoken and self.history.turns:
                user, previous = self.history.turns[-1]
                self.history.turns[-1] = (user, join_segments([previous, spoken]))
            return
        self.history.commit(turn.user_text, spoken)

    @staticmethod
    def _drain(queue: asyncio.Queue) -> None:
        while True:
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                return
