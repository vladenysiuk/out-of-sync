"""Agents sing in turns or simultaneously using warm in-memory voices and stereo mixing."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event

from voice_llm.chat import _print, _root
from voice_llm.chunker import Segment
from voice_llm.config import ChatConfig, apply_overrides, load_config
from voice_llm.markup import parse_sing
from voice_llm.provider import cheaper_inference, load_api_key
from voice_llm.session import Session
from voice_llm.sing import (
    Take,
    VoiceMixer,
    note_hz,
    pitch_ratio,
    play_wav,
    synthesize_take,
    target_seconds,
    warmup_voices,
)

Writer = Callable[[str], None]
Synthesize = Callable[[Take, str], bytes]
Play = Callable[[bytes], None]


@dataclass
class Agent:
    name: str
    voice: str
    session: Session
    system_prompt: str


@dataclass
class Utterance:
    speaker: str
    work: asyncio.Queue = field(default_factory=asyncio.Queue)
    clips: asyncio.Queue = field(default_factory=asyncio.Queue)
    played: asyncio.Event = field(default_factory=asyncio.Event)


def identity_prompt(base: str, name: str, names: list[str]) -> str:
    """Shared singing prompt plus this agent's name."""
    others = [item for item in names if item != name]
    who = f"The other speakers are {', '.join(others)}. " if others else ""
    line = f"You are {name}. {who}Sing only your own next line."
    return base.rstrip() + "\n\n" + line


def turn_messages(
    system: str,
    name: str,
    chunks: list[tuple[str, str]],
    max_turns: int,
) -> list[dict]:
    """Transcript the agent sees. Only the latest ``max_turns`` chunks are kept."""
    recent = chunks[-max_turns:] if max_turns > 0 else []
    lines = [f"{speaker}: {text}" for speaker, text in recent]
    lines.append(f"Your turn, {name}.")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(lines)},
    ]


def markup_from_segments(segments: list[Segment]) -> str:
    """Rebuild one sung reply from the segments that were spoken."""
    parts: list[str] = []
    emotion = next((segment.emotion for segment in segments if segment.emotion), None)
    if emotion:
        parts.append(f"[emotion={emotion}] ")
    singing = False
    for segment in segments:
        if segment.kind == "sing":
            if not singing:
                parts.append("[sing]")
                singing = True
            else:
                parts.append(" ")
            parts.append(segment.text.strip())
            continue
        if singing:
            parts.append("[/sing]")
            singing = False
        if parts and not parts[-1].endswith(" "):
            parts.append(" ")
        parts.append(segment.text.strip())
    if singing:
        parts.append("[/sing]")
    return "".join(parts).strip()


def takes_for(segment: Segment) -> list[Take]:
    """Syllables to synthesize for one segment."""
    if segment.kind == "sing":
        notes = parse_sing(segment.text)
        if notes:
            return [
                Take(syllable, pitch_ratio(note_hz(note)), target_seconds(beats))
                for syllable, note, beats in notes
            ]
    text = segment.text.strip()
    if not text:
        return []
    return [Take(text, None, None)]


def build_agents(config: ChatConfig, root: Path | None = None) -> list[Agent]:
    """One session per name, sharing the model and the base system prompt."""
    folder = root or _root()
    _, base = config.resolve_system_prompt(folder)
    provider = cheaper_inference(
        load_api_key(folder / "hosts.env"),
        model=config.model,
        base_url=config.base_url,
    )
    names = config.chorus_names
    agents: list[Agent] = []
    for name, voice in zip(names, config.chorus_voices, strict=True):
        system = identity_prompt(base, name, names)
        session = Session(
            provider,
            system_prompt=system,
            max_tokens=config.max_tokens,
            max_turns=config.max_turns,
            sing_flush="note",
        )
        agents.append(Agent(name, voice, session, system))
    return agents


def _open_default_mixer(agents: list[Agent]) -> VoiceMixer | None:
    try:
        mixer = VoiceMixer([agent.name for agent in agents])
        mixer.start()
        return mixer
    except Exception:
        return None


async def run_chorus(
    agents: list[Agent],
    chunks: list[tuple[str, str]],
    *,
    synthesize: Synthesize = synthesize_take,
    play: Play | None = None,
    mixer: VoiceMixer | None = None,
    simultaneous: bool = False,
    write: Writer = _print,
    max_turns: int = 10,
    max_utterances: int | None = None,
) -> None:
    """Run the chorus in round-robin turns or all voices simultaneously.

    When ``play`` is omitted, a persistent stereo ``VoiceMixer`` streams all
    voices gaplessly in real time without spawning external player processes.
    """
    if not agents:
        raise ValueError("chorus needs at least one agent")

    owned_mixer = _open_default_mixer(agents) if (play is None and mixer is None) else None
    active_mixer = mixer or owned_mixer
    fallback_play = play or play_wav

    with owned_mixer if owned_mixer is not None else nullcontext():
        if simultaneous:
            await _run_simultaneous(
                agents,
                chunks,
                synthesize=synthesize,
                mixer=active_mixer,
                play=fallback_play,
                write=write,
                max_turns=max_turns,
                max_utterances=max_utterances,
            )
            return

        play_queue: asyncio.Queue[Utterance | None] = asyncio.Queue()
        player = asyncio.create_task(
            _play_turns(play_queue, fallback_play, mixer=active_mixer)
        )
        background: list[asyncio.Task] = []
        try:
            await _speak_rounds(
                agents,
                chunks,
                play_queue=play_queue,
                player=player,
                background=background,
                synthesize=synthesize,
                write=write,
                max_turns=max_turns,
                max_utterances=max_utterances,
            )
            await play_queue.put(None)
            await asyncio.gather(player, *background)
        except asyncio.CancelledError:
            _cancel(player, background)
            raise
        except Exception:
            _cancel(player, background)
            raise


async def _run_simultaneous(
    agents: list[Agent],
    chunks: list[tuple[str, str]],
    *,
    synthesize: Synthesize,
    mixer: VoiceMixer | None,
    play: Play,
    write: Writer,
    max_turns: int,
    max_utterances: int | None,
) -> None:
    """All agents compose, synthesize, and sing concurrently in each round."""
    spoken = 0
    while max_utterances is None or spoken < max_utterances:
        limit = len(agents) if max_utterances is None else min(len(agents), max_utterances - spoken)
        batch = agents[:limit]
        snapshot = list(chunks)
        results = await asyncio.gather(
            *(
                _sing_simultaneous_voice(
                    agent,
                    snapshot,
                    synthesize=synthesize,
                    mixer=mixer,
                    play=play,
                    write=write,
                    max_turns=max_turns,
                )
                for agent in batch
            )
        )
        for name, text in results:
            if text:
                chunks.append((name, text))
        spoken += len(batch)


async def _sing_simultaneous_voice(
    agent: Agent,
    snapshot: list[tuple[str, str]],
    *,
    synthesize: Synthesize,
    mixer: VoiceMixer | None,
    play: Play,
    write: Writer,
    max_turns: int,
) -> tuple[str, str]:
    utterance = Utterance(agent.name)
    synth_task = asyncio.create_task(_synthesize(agent.voice, utterance, synthesize))
    play_task = asyncio.create_task(_play_utterance(utterance, play, mixer=mixer))
    segments: list[Segment] = []
    printed: list[str] = []
    try:
        messages = turn_messages(agent.system_prompt, agent.name, snapshot, max_turns)
        turn = agent.session.start_messages(messages)
        async for segment in agent.session.iter_segments(turn):
            segments.append(segment)
            printed.append(segment.text)
            for take in takes_for(segment):
                await utterance.work.put(take)
    finally:
        await utterance.work.put(None)

    if printed:
        write(f"\n{agent.name}> {' '.join(printed)}\n")
    await asyncio.gather(synth_task, play_task)
    return agent.name, markup_from_segments(segments)


async def _speak_rounds(
    agents: list[Agent],
    chunks: list[tuple[str, str]],
    *,
    play_queue: asyncio.Queue[Utterance | None],
    player: asyncio.Task,
    background: list[asyncio.Task],
    synthesize: Synthesize,
    write: Writer,
    max_turns: int,
    max_utterances: int | None,
) -> None:
    inflight: list[Utterance] = []
    spoken = 0
    while max_utterances is None or spoken < max_utterances:
        for agent in agents:
            if max_utterances is not None and spoken >= max_utterances:
                return
            _raise_if_done(player, background)
            await _wait_for_slot(inflight)
            utterance = Utterance(agent.name)
            inflight.append(utterance)
            background.append(asyncio.create_task(_synthesize(agent.voice, utterance, synthesize)))
            await play_queue.put(utterance)
            await _generate_text(agent, chunks, utterance, write, max_turns)
            spoken += 1


async def _generate_text(
    agent: Agent,
    chunks: list[tuple[str, str]],
    utterance: Utterance,
    write: Writer,
    max_turns: int,
) -> None:
    segments: list[Segment] = []
    try:
        messages = turn_messages(agent.system_prompt, agent.name, chunks, max_turns)
        turn = agent.session.start_messages(messages)
        write(f"\n{agent.name}> ")
        async for segment in agent.session.iter_segments(turn):
            segments.append(segment)
            write(segment.text + " ")
            for take in takes_for(segment):
                await utterance.work.put(take)
        write("\n")
        text = markup_from_segments(segments)
        if text:
            chunks.append((agent.name, text))
    finally:
        await utterance.work.put(None)


async def _synthesize(voice: str, utterance: Utterance, synthesize: Synthesize) -> None:
    try:
        while True:
            take = await utterance.work.get()
            if take is None:
                return
            wav = await asyncio.to_thread(synthesize, take, voice)
            await utterance.clips.put(wav)
    finally:
        await utterance.clips.put(None)


async def _play_utterance(
    utterance: Utterance,
    play: Play,
    *,
    mixer: VoiceMixer | None,
) -> None:
    try:
        if mixer is not None:
            events: list[Event] = []
            while True:
                clip = await utterance.clips.get()
                if clip is None:
                    break
                events.append(mixer.enqueue_wav(utterance.speaker, clip))
            if events:
                await asyncio.to_thread(events[-1].wait)
            return

        while True:
            clip = await utterance.clips.get()
            if clip is None:
                break
            await asyncio.to_thread(play, clip)
    finally:
        utterance.played.set()


async def _play_turns(
    queue: asyncio.Queue[Utterance | None],
    play: Play,
    *,
    mixer: VoiceMixer | None = None,
) -> None:
    while True:
        utterance = await queue.get()
        if utterance is None:
            return
        await _play_utterance(utterance, play, mixer=mixer)


async def _wait_for_slot(inflight: list[Utterance]) -> None:
    """Let one utterance sit ahead of playback, and no further."""
    while True:
        inflight[:] = [utterance for utterance in inflight if not utterance.played.is_set()]
        if len(inflight) <= 1:
            return
        waits = [asyncio.create_task(utterance.played.wait()) for utterance in inflight]
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for wait in waits:
                wait.cancel()
            await asyncio.gather(*waits, return_exceptions=True)


def _raise_if_done(player: asyncio.Task, background: list[asyncio.Task]) -> None:
    tasks = [player, *background]
    for task in tasks:
        if task.done() and not task.cancelled():
            task.result()


def _cancel(player: asyncio.Task, background: list[asyncio.Task]) -> None:
    player.cancel()
    for task in background:
        task.cancel()


async def run_from_config(
    config: ChatConfig,
    *,
    topic: str | None = None,
    max_utterances: int | None = None,
    simultaneous: bool | None = None,
) -> None:
    agents = build_agents(config)
    use_simultaneous = config.chorus_simultaneous if simultaneous is None else simultaneous
    roster = ", ".join(f"{agent.name} ({agent.voice})" for agent in agents)
    _print(f"model {config.model}\n")
    _print(f"agents {roster}\n")
    _print("Warming up voices and connection.\n")
    await asyncio.gather(
        asyncio.to_thread(warmup_voices, [agent.voice for agent in agents]),
        *(agent.session.warmup() for agent in agents),
    )
    opening = topic if topic is not None else await _read_topic()
    if opening is None or not opening.strip():
        return
    mode_line = (
        "They sing simultaneously. Press Ctrl-C to stop.\n"
        if use_simultaneous
        else "They sing in turn. Press Ctrl-C to stop.\n"
    )
    _print(mode_line)
    with VoiceMixer([agent.name for agent in agents]) as mixer:
        await run_chorus(
            agents,
            [("Topic", opening.strip())],
            mixer=mixer,
            simultaneous=use_simultaneous,
            max_turns=config.max_turns,
            max_utterances=max_utterances,
        )


async def _read_topic() -> str | None:
    _print("topic> ")
    raw = await asyncio.to_thread(sys.stdin.readline)
    if raw == "":
        return None
    return raw.strip()


def parse_args(argv: list[str] | None = None) -> tuple[ChatConfig, str | None, int | None]:
    parser = argparse.ArgumentParser(description="Agents sing in turns or simultaneously.")
    parser.add_argument("--config", type=Path, help="Path to config.toml")
    parser.add_argument("--model", help="Model id, overriding config.toml")
    parser.add_argument(
        "--system",
        help="System prompt: a name from [system_prompts] or a path to a text file",
    )
    parser.add_argument("--max-tokens", type=int, help="Maximum tokens in one reply")
    parser.add_argument("--topic", help="Opening line. Read from stdin when omitted.")
    parser.add_argument("--max-utterances", type=int, help="Stop after this many sung turns.")
    parser.add_argument(
        "--simultaneous",
        action="store_true",
        default=None,
        help="Have all chorus voices sing simultaneously in stereo.",
    )
    args = parser.parse_args(argv)
    config = load_config(args.config, _root())
    config = apply_overrides(
        config,
        model=args.model,
        system_prompt=args.system,
        max_tokens=args.max_tokens,
    )
    if args.simultaneous:
        config.chorus_simultaneous = True
    return config, args.topic, args.max_utterances


def main(argv: list[str] | None = None) -> None:
    config, topic, max_utterances = parse_args(argv)
    try:
        asyncio.run(run_from_config(config, topic=topic, max_utterances=max_utterances))
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
