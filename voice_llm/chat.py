"""Interactive dialogue. The model talks until the next line cuts it off."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path

from voice_llm.config import ChatConfig, apply_overrides, load_config
from voice_llm.provider import SPECS, profile_of
from voice_llm.session import Session

LineSource = Callable[[], Awaitable[str | None]]
Writer = Callable[[str], None]

# Recycle prompt. A finished reply normally returns to the user.
# Set recycle = true in config.toml to send this message back (extend=True)
# so the model keeps talking until the user presses Enter.
CONTINUE = (
    "Continue speaking aloud from the exact point you stopped. "
    "Do not greet, do not summarize, do not ask a question, and do not say that you are continuing. "
    "Keep talking."
)


def _print(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def _root() -> Path:
    cwd = Path.cwd()
    if (cwd / "hosts.env").exists():
        return cwd
    return Path(__file__).resolve().parents[1]


def build_session(config: ChatConfig | None = None) -> tuple[Session, Path, bool]:
    root = _root()
    settings = config if config is not None else load_config(None, root)
    prompt_path, system = settings.resolve_system_prompt(root)
    session = Session(
        settings.open_provider(root / "hosts.env"),
        system_prompt=system,
        max_tokens=settings.max_tokens,
        max_turns=settings.max_turns,
    )
    return session, prompt_path, settings.recycle


def _open_segments(session: Session, user_text: str, *, extend: bool) -> tuple[object, asyncio.Task]:
    turn = session.start_turn(user_text, extend=extend)
    segments = session.iter_segments(turn).__aiter__()
    return segments, asyncio.create_task(anext(segments))


async def play_turn(
    session: Session,
    user_text: str,
    next_line: LineSource,
    write: Writer = _print,
    *,
    recycle: bool = False,
) -> str | None:
    """Stream one reply, then wait unless ``recycle`` is set.

    Returns the interrupting line. An empty line stops speech and goes back to
    the prompt. ``None`` means stdin closed. When ``recycle`` is true and the
    model finishes on its own, ``CONTINUE`` is sent so it keeps talking.
    """
    segments, segment_task = _open_segments(session, user_text, extend=False)
    line_task: asyncio.Task = asyncio.create_task(next_line())
    produced = False
    try:
        while True:
            done, _pending = await asyncio.wait(
                {segment_task, line_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if line_task in done:
                session.cancel()
                segment_task.cancel()
                return line_task.result()
            try:
                segment = segment_task.result()
            except StopAsyncIteration:
                if recycle and produced:
                    produced = False
                    segments, segment_task = _open_segments(session, CONTINUE, extend=True)
                    continue
                return _line_if_ready(line_task)
            write(segment.text + " ")
            produced = True
            segment_task = asyncio.create_task(anext(segments))
    finally:
        for task in (segment_task, line_task):
            if not task.done():
                task.cancel()


def _line_if_ready(line_task: asyncio.Task) -> str | None:
    """Use a line that already arrived. Otherwise go back to the prompt."""
    if not line_task.done():
        return ""
    line = line_task.result()
    if line is None or line.strip():
        return line
    return ""


def _is_exit(line: str | None) -> bool:
    return line is None or line.strip().lower() in {"exit", "quit"}


async def run_dialogue(
    session: Session,
    lines: asyncio.Queue[str | None],
    write: Writer = _print,
    *,
    recycle: bool = False,
) -> None:
    """Read user lines from ``lines``. A line typed during a reply interrupts it."""
    pending: str | None = None
    while True:
        if pending is None:
            write("\nyou> ")
            line = await lines.get()
        else:
            line = pending
            pending = None
        if _is_exit(line):
            session.cancel()
            write("\n")
            return
        if line is None or not line.strip():
            continue
        write("\nmodel> ")
        interrupt = await play_turn(
            session, line.strip(), lines.get, write, recycle=recycle
        )
        write("\n")
        if _is_exit(interrupt):
            session.cancel()
            return
        if interrupt is not None and interrupt.strip():
            pending = interrupt


async def stdin_lines(queue: asyncio.Queue[str | None]) -> None:
    while True:
        raw = await asyncio.to_thread(sys.stdin.readline)
        if raw == "":
            await queue.put(None)
            return
        await queue.put(raw.rstrip("\n"))


async def run_chat(config: ChatConfig | None = None) -> None:
    session, prompt_path, recycle = build_session(config)
    _print(f"provider {profile_of(session.provider)}\n")
    _print(f"model {session.provider.model}\n")
    if session.provider.fallback is not None:
        _print(f"fallback {profile_of(session.provider.fallback)}\n")
    _print(f"system prompt {prompt_path}\n")
    _print("Warming up the connection.\n")
    await session.warmup()
    _print(
        "Talk to the model. It answers, then waits for your next line.\n"
        "Enter alone stops a reply early. Type exit or press Ctrl-D to quit.\n"
    )
    lines: asyncio.Queue[str | None] = asyncio.Queue()
    reader = asyncio.create_task(stdin_lines(lines))
    try:
        await run_dialogue(session, lines, recycle=recycle)
    finally:
        reader.cancel()


def parse_args(argv: list[str] | None = None) -> ChatConfig:
    parser = argparse.ArgumentParser(description="Talk to a streaming voice model.")
    parser.add_argument("--config", type=Path, help="Path to config.toml")
    parser.add_argument(
        "--provider",
        choices=sorted(SPECS),
        help="API profile: cheaper (API_CHEAPER_INFERENCE) or openai (API_OPENAI).",
    )
    parser.add_argument("--model", help="Model id for the selected provider, overriding config.toml")
    parser.add_argument(
        "--system",
        help="System prompt: a name from [system_prompts] or a path to a text file",
    )
    parser.add_argument("--max-tokens", type=int, help="Maximum tokens in one reply")
    args = parser.parse_args(argv)
    config = load_config(args.config, _root())
    return apply_overrides(
        config,
        provider=args.provider,
        model=args.model,
        system_prompt=args.system,
        max_tokens=args.max_tokens,
    )


def main(argv: list[str] | None = None) -> None:
    try:
        asyncio.run(run_chat(parse_args(argv)))
    except KeyboardInterrupt:
        print()
