"""Agents talk, rap, or sing in turns or simultaneously using warm in-memory voices."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event, Thread
from typing import TYPE_CHECKING, Any, Literal

from voice_llm.channels import run_channels, segments_to_markup
from voice_llm.chat import _print, _root
from voice_llm.chunker import Segment
from voice_llm.config import ChatConfig, apply_overrides, load_config
from voice_llm.director import run_directed_channels
from voice_llm.listen import (
    MicController,
    MicListener,
    UserEvent,
    has_speech_words,
    normalize_transcript,
    pick_addressed_speaker,
    warmup_listener,
)
from voice_llm.markup import parse_rap, parse_sing
from voice_llm.motions import MotionCue, motion_prompt, schedule_stage_motion
from voice_llm.places import PlaceCue, place_prompt, schedule_stage_place
from voice_llm.props import PROP_PROMPT, PropMove, schedule_stage_prop
from voice_llm.provider import SPECS, profile_of
from voice_llm.session import DIRECTOR_FIRST_TOKEN_TIMEOUT, Session
from voice_llm.stage_log import channel_identity_prompt, performer_identity_prompt
from voice_llm.sing import (
    RAP_BEAT_SECONDS,
    MouthPlan,
    Take,
    VisemeSpan,
    VoiceMixer,
    note_hz,
    pitch_ratio,
    play_wav,
    samples_to_wav,
    SAMPLE_RATE,
    synthesize_aligned,
    synthesize_take,
    target_seconds,
    warmup_voices,
    wav_seconds,
)
from voice_llm.transport import build_clip_meta

if TYPE_CHECKING:
    from voice_llm.faces import FaceStage

Writer = Callable[[str], None]
Synthesize = Callable[[Take, str], bytes]
Play = Callable[[bytes], None]
CueItem = Any


@dataclass(frozen=True)
class _FallbackCue:
    viseme: str
    emotion: str | None = None
    pitch: float | None = None


def _fallback_viseme_for(text: str) -> str:
    word = "".join(ch for ch in text.lower() if ch.isalpha())
    if not word:
        return "rest"
    if all(ch in "mbp" for ch in word):
        return "mm"
    for ch in word:
        if ch in "aeiouy":
            return {"a": "aa", "e": "ee", "i": "ih", "o": "oh", "u": "ou", "y": "ih"}[ch]
    return "rest"


def _make_cue(text: str, emotion: str | None, pitch: float | None) -> Any:
    if "voice_llm.faces" in sys.modules:
        try:
            from voice_llm.faces import FaceCue, viseme_for

            return FaceCue(viseme_for(text), emotion, pitch)
        except Exception:
            pass
    return _FallbackCue(_fallback_viseme_for(text), emotion, pitch)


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
    cues: asyncio.Queue = field(default_factory=asyncio.Queue)


def identity_prompt(base: str, name: str, names: list[str]) -> str:
    """Shared prompt plus this agent's name."""
    others = [item for item in names if item != name]
    who = f"The other speakers are {', '.join(others)}. " if others else ""
    line = (
        f"You are {name}. {who}Reply with only your own next line.\n"
        + PROP_PROMPT
        + "\n"
        + motion_prompt()
        + "\n"
        + place_prompt()
    )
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
    """Rebuild one spoken, rapped, or sung reply from emitted segments."""
    return segments_to_markup(segments)


def _cues_for_take(segment: Segment, take: Take) -> CueItem:
    words = [word for word in take.text.split() if any(ch.isalpha() for ch in word)]
    if len(words) <= 1:
        return _make_cue(take.text, segment.emotion, take.pitch)
    return [_make_cue(word, segment.emotion, take.pitch) for word in words]


def spelling_spans(text: str, duration: float) -> list[VisemeSpan]:
    """Equal word slices used when phoneme alignments are missing."""
    try:
        from voice_llm.faces import viseme_for
    except Exception:
        viseme_for = _fallback_viseme_for

    words = [word for word in text.split() if any(char.isalpha() for char in word)]
    if duration <= 0 or not words:
        return []
    step = duration / len(words)
    return [VisemeSpan(viseme_for(word), index * step, step) for index, word in enumerate(words)]


def queue_take(utterance: Utterance, segment: Segment, take: Take) -> None:
    """Queue one take. Mouth spans are attached after synthesis."""
    utterance.work.put_nowait((take, segment.emotion))


def finish_utterance(utterance: Utterance) -> None:
    utterance.work.put_nowait(None)


async def next_clip(utterance: Utterance) -> tuple[bytes | None, CueItem | None]:
    """Next wav and the cue(s) generated with it. A finished utterance returns ``(None, None)``."""
    clip = await utterance.clips.get()
    if clip is None:
        return None, None
    try:
        cue = utterance.cues.get_nowait()
    except asyncio.QueueEmpty:
        return clip, None
    if cue is None:
        return clip, None
    return clip, cue


def _schedule_caption_words(stage: FaceStage | None, speaker: str, cue: object, delay: float, duration: float) -> None:
    """Reveal ``cue.words`` at the same delay the mouth uses for this clip."""
    words = getattr(cue, "words", ()) or ()
    schedule = getattr(stage, "schedule_words", None)
    if not words or not callable(schedule):
        return
    schedule(speaker, words, delay=delay, duration=duration)


def present_cue(
    stage: FaceStage | None,
    mixer: VoiceMixer | None,
    speaker: str,
    cue: CueItem | None,
    wav: bytes,
) -> None:
    """Schedule ``cue`` for the moment ``speaker`` reaches ``wav``."""
    if stage is None or cue is None:
        return
    from voice_llm.faces import FaceCue

    delay = 0.0 if mixer is None else mixer.queued_seconds(speaker) + mixer.output_latency()
    duration = wav_seconds(wav)
    _schedule_caption_words(stage, speaker, cue, delay, duration)
    if isinstance(cue, FaceCue):
        stage.show(speaker, cue, delay=delay, duration=duration)
        return
    if isinstance(cue, MouthPlan):
        events = [
            (
                FaceCue(span.viseme, cue.emotion, cue.pitch),
                delay + span.start,
                span.duration,
                span.weight,
            )
            for span in cue.spans
        ]
        schedule = getattr(stage, "schedule", None)
        if schedule is not None:
            schedule(speaker, events)
        else:
            for item in events:
                stage.show(speaker, item[0], delay=item[1], duration=item[2])
        return
    if isinstance(cue, list):
        if not cue:
            return
        step = duration / len(cue)
        for index, item in enumerate(cue):
            stage.show(speaker, item, delay=delay + index * step, duration=step)


def takes_for(segment: Segment) -> list[Take]:
    """Takes to synthesize for one speech, rap, or sing segment."""
    if segment.kind in ("note", "control", "prop", "motion", "place"):
        return []
    if segment.kind == "sing":
        notes = parse_sing(segment.text)
        if notes:
            return [
                Take("_", None, target_seconds(beats), style="rest")
                if note == "R"
                else Take(syllable, pitch_ratio(note_hz(note)), target_seconds(beats), style="sing")
                for syllable, note, beats in notes
            ]
    if segment.kind == "rap":
        bars = parse_rap(segment.text)
        if bars:
            return [
                Take(
                    bar,
                    None,
                    beats * RAP_BEAT_SECONDS if beats is not None else None,
                    style="rap",
                )
                for bar, beats in bars
            ]
    text = segment.text.strip()
    if not text:
        return []
    return [Take(text, None, None, style="speech")]


def build_agents(config: ChatConfig, root: Path | None = None) -> list[Agent]:
    """One session per name, sharing the model and the base system prompt."""
    folder = root or _root()
    _, base = config.resolve_system_prompt(folder)
    provider = config.open_provider(folder / "hosts.env")
    names = config.chorus_names
    use_channels = config.chorus_mode == "channels"
    agents: list[Agent] = []
    for name, voice in zip(names, config.chorus_voices, strict=True):
        if use_channels and config.director_enabled:
            system = performer_identity_prompt(base, name, names)
        elif use_channels:
            system = channel_identity_prompt(base, name, names)
        else:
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


def build_director(config: ChatConfig, root: Path | None = None) -> Session | None:
    """Build the dedicated backstage Director session when enabled in ``channels`` mode."""
    if config.chorus_mode != "channels" or not config.director_enabled:
        return None
    folder = root or _root()
    provider = config.open_provider(folder / "hosts.env", director=True)
    return Session(
        provider,
        system_prompt="",
        max_tokens=320,
        max_turns=config.max_turns,
        first_token_timeout=DIRECTOR_FIRST_TOKEN_TIMEOUT,
    )


def _open_default_mixer(agents: list[Agent]) -> VoiceMixer | None:
    try:
        mixer = VoiceMixer([agent.name for agent in agents])
        mixer.start()
        return mixer
    except Exception:
        return None


def _rotate_agents(
    agents: list[Agent],
    *,
    addressed: str | None = None,
    after_speaker: str | None = None,
) -> list[Agent]:
    """Order ``agents`` so ``addressed`` (or the singer after ``after_speaker``) goes first."""
    if not agents:
        return []
    if addressed is not None:
        for index, agent in enumerate(agents):
            if agent.name.lower() == addressed.lower():
                return agents[index:] + agents[:index]
    if after_speaker is not None:
        for index, agent in enumerate(agents):
            if agent.name == after_speaker:
                nxt = (index + 1) % len(agents)
                return agents[nxt:] + agents[:nxt]
    return list(agents)


def _last_agent_speaker(chunks: list[tuple[str, str]], agents: list[Agent]) -> str | None:
    known = {agent.name for agent in agents}
    for speaker, _text in reversed(chunks):
        if speaker in known:
            return speaker
    return None


def _stage_prop_tools(stage: FaceStage | None) -> list[dict] | None:
    if stage is None:
        return None
    definitions = getattr(stage, "prop_tool_definitions", None)
    if not callable(definitions):
        return None
    tools = definitions()
    return list(tools) if tools else None


def _stage_reset_heads(stage: FaceStage | None) -> None:
    if stage is None:
        return
    reset = getattr(stage, "reset_heads", None)
    if callable(reset):
        reset()


def _stage_set_listening(
    stage: FaceStage | None,
    active: bool,
    *,
    user_text: str | None = None,
) -> None:
    if stage is None:
        return
    setter = getattr(stage, "set_listening", None)
    if callable(setter):
        setter(active, user_text=user_text)


def _mute_vocalization(
    mixer: VoiceMixer | None,
    stage: FaceStage | None,
    unmuted: asyncio.Event,
) -> None:
    """Silence audio playback and mouth motion without cancelling agent sessions."""
    unmuted.clear()
    if mixer is not None:
        mixer.clear()
    _stage_reset_heads(stage)
    _stage_set_listening(stage, True)


def _silence_chorus(
    agents: list[Agent],
    mixer: VoiceMixer | None,
    stage: FaceStage | None,
    *,
    director: Session | None = None,
) -> None:
    if director is not None:
        director.cancel()
    for agent in agents:
        agent.session.cancel()
    if mixer is not None:
        mixer.clear()
    _stage_reset_heads(stage)


def _reset_dialogue_sessions(agents: list[Agent], director: Session | None = None) -> None:
    """Clear per-session conversation history while leaving stage props untouched."""
    if director is not None:
        director.history.turns.clear()
    for agent in agents:
        agent.session.history.turns.clear()


async def _collect_utterance(user_events: asyncio.Queue[UserEvent]) -> UserEvent:
    """Wait for the user's finished utterance (or EOF) after barge-in."""
    while True:
        event = await user_events.get()
        if event.kind == "barge_in":
            continue
        return event


def _pause_command(text: str, applied: int) -> tuple[int, bool] | None:
    """Parse a pause event into ``(generation, want_paused)``.

    A stamp older than ``applied`` is ignored so a late pause cannot freeze
    the show after a newer resume. Unstamped ``"1"`` / ``"0"`` events still apply.
    """
    raw = text or ""
    gen = 0
    flag = raw
    colon = raw.find(":")
    if colon > 0 and raw[:colon].isdigit():
        gen = int(raw[:colon])
        flag = raw[colon + 1 :]
    if gen and gen < applied:
        return None
    return (gen or applied, flag != "0")


def _transcript_words(text: str, names: list[str]) -> str:
    """Return cleaned speech, or empty when the transcript has no words."""
    cleaned = normalize_transcript(text, names)
    if not has_speech_words(cleaned):
        return ""
    return cleaned


async def run_chorus(
    agents: list[Agent],
    chunks: list[tuple[str, str]],
    *,
    director: Session | None = None,
    recycle: bool = False,
    synthesize: Synthesize = synthesize_take,
    play: Play | None = None,
    mixer: VoiceMixer | None = None,
    simultaneous: bool = False,
    mode: Literal["channels", "turns"] | None = None,
    show_notes: bool = True,
    write: Writer = _print,
    max_turns: int = 10,
    max_utterances: int | None = None,
    stage: FaceStage | None = None,
    user_events: asyncio.Queue[UserEvent] | None = None,
) -> None:
    """Run the chorus in 3-channel ensemble mode or classic round-robin turns.

    When ``user_events`` is provided, the first captured microphone word
    silences vocalization without cancelling agent sessions; once the full
    utterance finishes, ``("You", text)`` is added to ``chunks`` and the
    chorus resumes vocalizing from there (routing to any singer addressed by
    name). Wordless microphone activity leaves the singers running.
    """
    if not agents:
        raise ValueError("chorus needs at least one agent")

    active_mode: Literal["channels", "turns"] = (
        mode if mode is not None else ("channels" if simultaneous else "turns")
    )
    owned_mixer = _open_default_mixer(agents) if (play is None and mixer is None) else None
    active_mixer = mixer or owned_mixer
    fallback_play = play or play_wav
    spoken = [0]
    addressed_ref: list[str | None] = [None]
    unmuted = asyncio.Event()
    unmuted.set()

    async def run_pass(order: list[Agent]) -> None:
        remaining = None if max_utterances is None else max(0, max_utterances - spoken[0])
        if remaining == 0:
            return
        if active_mode == "channels":
            if director is not None:
                await run_directed_channels(
                    list(agents),
                    director,
                    chunks,
                    synthesize=synthesize,
                    mixer=active_mixer,
                    play=fallback_play,
                    write=write,
                    max_turns=max_turns,
                    max_utterances=remaining,
                    stage=stage,
                    spoken_counter=spoken,
                    unmuted=unmuted,
                    show_notes=show_notes,
                    addressed_speaker=addressed_ref[0],
                    can_yield=(user_events is not None and max_utterances is None and not recycle),
                )
                return
            await run_channels(
                order,
                chunks,
                synthesize=synthesize,
                mixer=active_mixer,
                play=fallback_play,
                write=write,
                max_turns=max_turns,
                max_utterances=remaining,
                stage=stage,
                spoken_counter=spoken,
                unmuted=unmuted,
                show_notes=show_notes,
                addressed_speaker=addressed_ref[0],
            )
            return

        play_queue: asyncio.Queue[Utterance | None] = asyncio.Queue()
        player = asyncio.create_task(
            _play_turns(
                play_queue,
                fallback_play,
                mixer=active_mixer,
                stage=stage,
                unmuted=unmuted,
            )
        )
        background: list[asyncio.Task] = []
        try:
            await _speak_rounds(
                order,
                chunks,
                play_queue=play_queue,
                player=player,
                background=background,
                synthesize=synthesize,
                write=write,
                max_turns=max_turns,
                max_utterances=remaining,
                spoken_counter=spoken,
                unmuted=unmuted,
                stage=stage,
            )
            await play_queue.put(None)
            await asyncio.gather(player, *background)
        except asyncio.CancelledError:
            _cancel(player, background)
            await asyncio.gather(player, *background, return_exceptions=True)
            raise
        except Exception:
            _cancel(player, background)
            await asyncio.gather(player, *background, return_exceptions=True)
            raise

    with owned_mixer if owned_mixer is not None else nullcontext():
        bind = getattr(stage, "bind_chunks", None) if stage is not None else None
        if callable(bind):
            bind(chunks)

        if user_events is None:
            await run_pass(list(agents))
            return

        current_order = list(agents)
        names = [agent.name for agent in agents]
        chorus_task: asyncio.Task[None] | None = None
        paused_for_user = not bool(chunks)
        last_pause_gen = 0

        def _apply_control_event(ctrl: UserEvent) -> None:
            nonlocal current_order, paused_for_user
            _silence_chorus(agents, active_mixer, stage, director=director)
            unmuted.set()
            _stage_set_listening(stage, False)
            addressed_ref[0] = None
            if ctrl.kind in ("new_chat", "select_chat", "delete_chat"):
                _reset_dialogue_sessions(agents, director)
                install = getattr(stage, "install_active_chat", None) if stage is not None else None
                if callable(install):
                    install(chunks)
                else:
                    chunks.clear()
                current_order = list(agents)
                label = "new chat" if ctrl.kind == "new_chat" else ctrl.kind.replace("_", " ")
                write(f"\n[{label}]\n")
            paused_for_user = True

        def _apply_pause(ctrl: UserEvent) -> None:
            nonlocal last_pause_gen
            command = _pause_command(ctrl.text, last_pause_gen)
            if command is None:
                return
            last_pause_gen, want = command
            stage_paused = bool(getattr(stage, "paused", False))
            if stage is not None and stage_paused != want:
                method = getattr(stage, "pause_show" if want else "resume_show", None)
                if callable(method):
                    method()
                    return
            if active_mixer is not None:
                if want:
                    active_mixer.pause()
                else:
                    active_mixer.resume()

        def _resume_performance() -> None:
            if stage is not None and getattr(stage, "paused", False):
                resume_show = getattr(stage, "resume_show", None)
                if callable(resume_show):
                    resume_show()
                    return
            if active_mixer is not None and getattr(active_mixer, "paused", False):
                active_mixer.resume()

        while max_utterances is None or spoken[0] < max_utterances:
            if chorus_task is None and not paused_for_user:
                chorus_task = asyncio.create_task(run_pass(current_order))
            event_task = asyncio.create_task(user_events.get())
            keep_chorus = False
            try:
                wait_set = {event_task} if chorus_task is None else {chorus_task, event_task}
                done, _pending = await asyncio.wait(
                    wait_set,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if chorus_task is not None and chorus_task in done and event_task not in done:
                    event_task.cancel()
                    await asyncio.gather(event_task, return_exceptions=True)
                    _stage_set_listening(stage, False)
                    chorus_task.result()
                    chorus_task = None
                    if max_utterances is not None or stage is None:
                        return
                    paused_for_user = True
                    continue

                event = event_task.result()

                if event.kind == "pause":
                    _apply_pause(event)
                    keep_chorus = True
                    continue

                if event.kind in ("hush", "new_chat", "select_chat", "delete_chat"):
                    if chorus_task is not None:
                        chorus_task.cancel()
                        _silence_chorus(agents, active_mixer, stage, director=director)
                        await asyncio.gather(chorus_task, return_exceptions=True)
                        chorus_task = None
                    _apply_control_event(event)
                    continue

                words = _transcript_words(event.text, names)

                if chorus_task is None:
                    if event.kind == "eof":
                        _stage_set_listening(stage, False)
                        return
                    if event.kind == "barge_in":
                        _stage_set_listening(stage, True)
                        if event.source == "stdin":
                            write("\nyou> ")
                            if event.ready is not None:
                                event.ready.set()
                            event = await _collect_utterance(user_events)
                            _stage_set_listening(stage, False)
                            if event.kind == "eof":
                                return
                            if event.kind == "pause":
                                _apply_pause(event)
                                keep_chorus = True
                                continue
                            if event.kind in ("hush", "new_chat", "select_chat", "delete_chat"):
                                _apply_control_event(event)
                                continue
                            words = _transcript_words(event.text, names)
                        else:
                            continue
                    if not words:
                        _stage_set_listening(stage, False)
                        continue
                    _stage_set_listening(stage, False, user_text=words)
                    if not event.echoed:
                        write(f"\nyou> {words}\n")
                    last_speaker = _last_agent_speaker(chunks, agents)
                    chunks.append(("You", words))
                    if callable(bind):
                        bind(chunks)
                    addressed = pick_addressed_speaker(words, names)
                    addressed_ref[0] = addressed
                    current_order = _rotate_agents(
                        agents,
                        addressed=addressed,
                        after_speaker=last_speaker,
                    )
                    paused_for_user = False
                    _resume_performance()
                    continue

                if event.kind == "barge_in" and event.source != "stdin":
                    if words and unmuted.is_set():
                        _mute_vocalization(active_mixer, stage, unmuted)
                    keep_chorus = True
                    continue

                if event.kind != "eof" and event.kind != "barge_in" and event.source != "stdin" and not words:
                    if not unmuted.is_set():
                        _stage_set_listening(stage, False)
                        unmuted.set()
                    keep_chorus = True
                    continue

                last_before = _last_agent_speaker(chunks, agents)
                chorus_task.cancel()
                _silence_chorus(agents, active_mixer, stage, director=director)
                await asyncio.gather(chorus_task, return_exceptions=True)
                chorus_task = None
                unmuted.set()
                last_speaker = _last_agent_speaker(chunks, agents) or last_before

                if event.kind == "eof":
                    _stage_set_listening(stage, False)
                    return

                if event.kind == "barge_in":
                    _stage_set_listening(stage, True)
                    write("\nyou> ")
                    if event.ready is not None:
                        event.ready.set()
                    event = await _collect_utterance(user_events)
                    _stage_set_listening(stage, False)
                    if event.kind == "eof":
                        return
                    if event.kind == "pause":
                        _apply_pause(event)
                        keep_chorus = True
                        continue
                    if event.kind in ("hush", "new_chat", "select_chat", "delete_chat"):
                        _apply_control_event(event)
                        continue
                    words = _transcript_words(event.text, names)

                if words:
                    _stage_set_listening(stage, False, user_text=words)
                    if not event.echoed:
                        write(f"\nyou> {words}\n")
                    chunks.append(("You", words))
                    if callable(bind):
                        bind(chunks)
                    addressed = pick_addressed_speaker(words, names)
                    addressed_ref[0] = addressed
                    current_order = _rotate_agents(
                        agents,
                        addressed=addressed,
                        after_speaker=last_speaker,
                    )
                    paused_for_user = False
                    _resume_performance()
                else:
                    addressed_ref[0] = None
                    _stage_set_listening(stage, False)
                    current_order = _rotate_agents(agents, after_speaker=last_speaker)
                    paused_for_user = False
                    _resume_performance()
            finally:
                if not event_task.done():
                    event_task.cancel()
                if (
                    not keep_chorus
                    and chorus_task is not None
                    and not chorus_task.done()
                ):
                    chorus_task.cancel()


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
    spoken_counter: list[int] | None = None,
    unmuted: asyncio.Event | None = None,
    stage: FaceStage | None = None,
) -> None:
    inflight: list[Utterance] = []
    spoken = 0
    while max_utterances is None or spoken < max_utterances:
        for agent in agents:
            if max_utterances is not None and spoken >= max_utterances:
                return
            _raise_if_done(player, background)
            await _wait_for_slot(inflight)
            while unmuted is not None and not unmuted.is_set():
                await unmuted.wait()
            utterance = Utterance(agent.name)
            inflight.append(utterance)
            background.append(asyncio.create_task(_synthesize(agent.voice, utterance, synthesize)))
            await play_queue.put(utterance)
            await _generate_text(agent, chunks, utterance, write, max_turns, stage=stage)
            spoken += 1
            if spoken_counter is not None:
                spoken_counter[0] += 1


async def _generate_text(
    agent: Agent,
    chunks: list[tuple[str, str]],
    utterance: Utterance,
    write: Writer,
    max_turns: int,
    stage: FaceStage | None = None,
) -> None:
    segments: list[Segment] = []
    try:
        messages = turn_messages(agent.system_prompt, agent.name, chunks, max_turns)
        tools = _stage_prop_tools(stage)
        turn = agent.session.start_messages(messages, tools=tools)
        write(f"\n{agent.name}> ")
        async for segment in agent.session.iter_segments(turn):
            segments.append(segment)
            write(segment.text + " ")
            for take in takes_for(segment):
                queue_take(utterance, segment, take)
            if segment.kind == "prop" and segment.prop is not None:
                utterance.work.put_nowait(segment.prop)
            if segment.kind == "motion" and segment.motion is not None:
                utterance.work.put_nowait(segment.motion)
            if segment.kind == "place" and segment.place is not None:
                utterance.work.put_nowait(segment.place)
        write("\n")
        text = markup_from_segments(segments)
        if text:
            chunks.append((agent.name, text))
    except asyncio.CancelledError:
        if segments:
            write("...\n")
            partial = markup_from_segments(segments)
            if partial:
                chunks.append((agent.name, partial))
        else:
            write("\n")
        raise
    finally:
        finish_utterance(utterance)


def _render_cue(synthesize: Synthesize, take: Take, voice: str) -> tuple[bytes, list[VisemeSpan]]:
    if synthesize is synthesize_take:
        samples, spans = synthesize_aligned(take, voice)
        return samples_to_wav(samples, SAMPLE_RATE), spans
    return synthesize(take, voice), []


async def _synthesize(voice: str, utterance: Utterance, synthesize: Synthesize) -> None:
    try:
        while True:
            item = await utterance.work.get()
            if item is None:
                return
            if isinstance(item, (PropMove, MotionCue, PlaceCue)):
                utterance.cues.put_nowait(item)
                await utterance.clips.put(b"")
                continue
            take, emotion = item
            wav, spans = await asyncio.to_thread(_render_cue, synthesize, take, voice)
            if not spans:
                spans = spelling_spans(take.text, wav_seconds(wav))
            dur = wav_seconds(wav)
            words = build_clip_meta(take, dur, spans).word_starts
            utterance.cues.put_nowait(MouthPlan(emotion, take.pitch, tuple(spans), words))
            await utterance.clips.put(wav)
    finally:
        utterance.cues.put_nowait(None)
        await utterance.clips.put(None)


async def _play_utterance(
    utterance: Utterance,
    play: Play,
    *,
    mixer: VoiceMixer | None,
    stage: FaceStage | None = None,
    unmuted: asyncio.Event | None = None,
) -> None:
    try:
        if mixer is not None:
            events: list[Event] = []
            while True:
                clip, cue = await next_clip(utterance)
                if clip is None:
                    break
                while unmuted is not None and not unmuted.is_set():
                    await unmuted.wait()
                if isinstance(cue, PropMove):
                    schedule_stage_prop(stage, mixer, utterance.speaker, cue)
                    continue
                if isinstance(cue, MotionCue):
                    schedule_stage_motion(stage, mixer, utterance.speaker, cue)
                    continue
                if isinstance(cue, PlaceCue):
                    schedule_stage_place(stage, mixer, utterance.speaker, cue)
                    continue
                present_cue(stage, mixer, utterance.speaker, cue, clip)
                events.append(mixer.enqueue_wav(utterance.speaker, clip))
            if events:
                sync_dev = getattr(mixer, "sync_output_device", None)
                while not events[-1].is_set():
                    if callable(sync_dev):
                        sync_dev()
                    await asyncio.to_thread(events[-1].wait, 0.25)
            while unmuted is not None and not unmuted.is_set():
                await unmuted.wait()
            return

        while True:
            clip, cue = await next_clip(utterance)
            if clip is None:
                break
            while unmuted is not None and not unmuted.is_set():
                await unmuted.wait()
            if isinstance(cue, PropMove):
                schedule_stage_prop(stage, None, utterance.speaker, cue)
                continue
            if isinstance(cue, MotionCue):
                schedule_stage_motion(stage, None, utterance.speaker, cue)
                continue
            if isinstance(cue, PlaceCue):
                schedule_stage_place(stage, None, utterance.speaker, cue)
                continue
            present_cue(stage, None, utterance.speaker, cue, clip)
            await asyncio.to_thread(play, clip)
        while unmuted is not None and not unmuted.is_set():
            await unmuted.wait()
    finally:
        utterance.played.set()


async def _play_turns(
    queue: asyncio.Queue[Utterance | None],
    play: Play,
    *,
    mixer: VoiceMixer | None = None,
    stage: FaceStage | None = None,
    unmuted: asyncio.Event | None = None,
) -> None:
    while True:
        utterance = await queue.get()
        if utterance is None:
            return
        await _play_utterance(utterance, play, mixer=mixer, stage=stage, unmuted=unmuted)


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


def _make_stdin_reader() -> Callable[[], Awaitable[str]]:
    """Read ``sys.stdin`` on a daemon thread so Ctrl-C never hangs process shutdown."""
    loop = asyncio.get_running_loop()
    lines: asyncio.Queue[str] = asyncio.Queue()

    def _pump() -> None:
        while True:
            try:
                raw = sys.stdin.readline()
            except Exception:
                raw = ""
            try:
                loop.call_soon_threadsafe(lines.put_nowait, raw)
            except RuntimeError:
                return
            if raw == "":
                return

    Thread(target=_pump, name="chorus-stdin", daemon=True).start()
    return lines.get


async def _stdin_user_events(
    events: asyncio.Queue[UserEvent],
    read_line: Callable[[], Awaitable[str]] | None = None,
) -> None:
    """Read stdin interjections. Bare Enter hushes Chorus and opens a ``you>`` prompt."""
    reader = read_line or _make_stdin_reader()
    while True:
        raw = await reader()
        if raw == "":
            return
        line = raw.strip()
        if line.lower() in {"exit", "quit"}:
            await events.put(UserEvent("eof", source="stdin"))
            return
        if line == "":
            ready = asyncio.Event()
            await events.put(UserEvent("barge_in", source="stdin", ready=ready))
            await ready.wait()
            prompt_raw = await reader()
            if prompt_raw == "" or prompt_raw.strip().lower() in {"exit", "quit"}:
                await events.put(UserEvent("eof", source="stdin"))
                return
            await events.put(
                UserEvent("utterance", text=prompt_raw.strip(), source="stdin", echoed=True)
            )
            continue
        await events.put(UserEvent("utterance", text=line, source="stdin", echoed=False))


def _open_mic_listener(
    config: ChatConfig,
    events: asyncio.Queue[UserEvent],
    mixer: VoiceMixer,
    stage: FaceStage | None = None,
) -> MicController | MicListener | None:
    if stage is not None:
        controller = MicController(
            events,
            asyncio.get_running_loop(),
            names=config.chorus_names,
            model=config.stt_model,
            quantization=config.stt_quantization,
            vad_threshold=config.vad_threshold,
            silence_ms=config.silence_ms,
            device=config.listen_device,
            playback_active=mixer.is_playing,
            mixer=mixer,
            voice_processing=config.voice_processing,
        )
        stage.bind_mic(controller)
        if config.listen_enabled:
            snap = controller.set_mode("auto")
            if snap.get("error"):
                _print(f"mic unavailable ({snap['error']}); continuing with browser & keyboard input.\n")
        return controller
    if not config.listen_enabled:
        return None
    listener = MicListener(
        events,
        asyncio.get_running_loop(),
        names=config.chorus_names,
        model=config.stt_model,
        quantization=config.stt_quantization,
        vad_threshold=config.vad_threshold,
        silence_ms=config.silence_ms,
        device=config.listen_device,
        playback_active=mixer.is_playing,
        mixer=mixer,
        voice_processing=config.voice_processing,
    )
    try:
        listener.start()
        return listener
    except Exception as exc:
        _print(f"mic unavailable ({exc}); continuing with keyboard input.\n")
        return None


async def _await_voice_or_text_opening(
    events: asyncio.Queue[UserEvent],
    stage: FaceStage | None,
    names: list[str],
) -> tuple[str, str] | None:
    _print("speak or type topic> ")
    heard_voice = False
    while True:
        event = await events.get()
        if event.kind == "eof":
            return None
        if event.kind == "barge_in":
            if event.source == "stdin":
                _print("topic> ")
                if event.ready is not None:
                    event.ready.set()
                continue
            if not heard_voice:
                heard_voice = True
                _stage_set_listening(stage, True)
                _print("\n[listening…]\n")
            continue
        text = normalize_transcript(event.text, names)
        _stage_set_listening(stage, False, user_text=text or None)
        if not text:
            heard_voice = False
            continue
        if heard_voice:
            _print(f"you> {text}\n")
        return ("You", text)


async def run_from_config(
    config: ChatConfig,
    *,
    topic: str | None = None,
    max_utterances: int | None = None,
    simultaneous: bool | None = None,
) -> None:
    active_mode: Literal["channels", "turns"] = (
        config.chorus_mode
        if simultaneous is None
        else ("channels" if simultaneous else "turns")
    )
    config.chorus_mode = active_mode
    config.chorus_simultaneous = active_mode == "channels"
    agents = build_agents(config)
    director = build_director(config)
    use_channels = active_mode == "channels"
    roster = ", ".join(f"{agent.name} ({agent.voice})" for agent in agents)
    _print(f"provider {config.provider}\n")
    _print(f"model {config.model}\n")
    if director is not None:
        _print(f"director {config.director_model}\n")
    fallback = agents[0].session.provider.fallback if agents else None
    if fallback is not None:
        _print(f"fallback {profile_of(fallback)}\n")
    _print(f"agents {roster}\n")
    if config.listen_enabled:
        guards = ["silero vad"]
        if config.voice_processing and sys.platform == "darwin":
            guards.append("coreaudio voice processing")
        _print(
            f"input microphone ({config.stt_model} {config.stt_quantization or 'fp32'} + {', '.join(guards)})\n"
        )
    else:
        _print("input keyboard (Enter to interject)\n")
    _print("Warming up voices and connection.\n")
    warmups = [
        asyncio.to_thread(warmup_voices, [agent.voice for agent in agents]),
        *(agent.session.warmup() for agent in agents),
    ]
    if director is not None:
        warmups.append(director.warmup())
    if config.listen_enabled:
        warmups.append(
            asyncio.to_thread(warmup_listener, config.stt_model, config.stt_quantization)
        )
    if config.stage_enabled:
        from voice_llm.faces import warmup_stage_assets

        warmups.append(asyncio.to_thread(warmup_stage_assets))
    await asyncio.gather(*warmups)
    stage = _open_stage(config)
    try:
        with VoiceMixer([agent.name for agent in agents]) as mixer:
            if stage is not None and hasattr(stage, "bind_mixer"):
                stage.bind_mixer(mixer)
            if mixer.device_name:
                _print(f"output {mixer.device_name} ({mixer.sample_rate} Hz)\n")
            user_events: asyncio.Queue[UserEvent] = asyncio.Queue()
            _bind_stage_gestures(stage, user_events)
            mic = _open_mic_listener(config, user_events, mixer, stage)
            stdin_reader = _make_stdin_reader()
            stdin_task: asyncio.Task | None = None
            try:
                stdin_task = asyncio.create_task(_stdin_user_events(user_events, stdin_reader))
                if topic is not None:
                    if not topic.strip():
                        return
                    initial_chunks = [("Topic", topic.strip())]
                elif stage is not None:
                    initial_chunks = []
                else:
                    started = await _await_voice_or_text_opening(
                        user_events, stage, config.chorus_names
                    )
                    if started is None:
                        return
                    initial_chunks = [started]
                mixer.sync_output_device()

                gesture_hint = " Camera gestures and browser chat are live." if stage is not None else ""
                hint = (
                    f"Speak, use browser chat, or press Enter to interject, or Ctrl-C to stop.{gesture_hint}\n"
                    if mic is not None
                    else f"Use browser chat or press Enter to interject, or Ctrl-C to stop.{gesture_hint}\n"
                )
                mode_line = (
                    f"They perform on live channels. {hint}"
                    if use_channels
                    else f"They perform in turn. {hint}"
                )
                _print(mode_line)
                if not initial_chunks:
                    _print("speak or type topic> ")
                await run_chorus(
                    agents,
                    initial_chunks,
                    director=director,
                    recycle=config.recycle,
                    mixer=mixer,
                    simultaneous=use_channels,
                    mode=active_mode,
                    show_notes=config.show_notes and config.debug,
                    max_turns=config.max_turns,
                    max_utterances=max_utterances,
                    stage=stage,
                    user_events=user_events,
                )
            finally:
                if stdin_task is not None:
                    stdin_task.cancel()
                if mic is not None:
                    mic.close()
    finally:
        if stage is not None:
            stage.close()


def _bind_stage_gestures(stage: FaceStage | None, events: asyncio.Queue[UserEvent]) -> None:
    """Deliver confirmed camera poses and browser chat commands into ``events``."""
    if stage is None:
        return
    loop = asyncio.get_running_loop()

    def on_gesture(token: str) -> None:
        loop.call_soon_threadsafe(
            events.put_nowait,
            UserEvent("utterance", text=token, source="gesture"),
        )

    def on_chat(kind: str, text: str) -> None:
        loop.call_soon_threadsafe(
            events.put_nowait,
            UserEvent(kind, text=text, source="web"),  # type: ignore[arg-type]
        )

    stage.on_gesture = on_gesture
    if hasattr(stage, "on_chat"):
        stage.on_chat = on_chat


def _open_stage(config: ChatConfig) -> FaceStage | None:
    if not config.stage_enabled:
        return None
    from voice_llm.faces import FaceStage, group_props

    root = _root()
    stage = FaceStage(
        config.chorus_names,
        group_props(config.stage_props),
        models=config.stage_models,
        root=root,
        chat_dir=root / "chats",
        recordings_dir=root / "recordings",
        camera=config.stage_camera,
        gestures=config.stage_gestures,
        place=config.stage_place,
        show_notes=config.show_notes and config.debug,
        debug=config.debug,
        port=config.stage_port,
        persist_custom_vrm=True,
    )
    stage.chats.new_chat()
    url = stage.start()
    _print(f"stage {url}\n")
    return stage


async def _read_topic(read_line: Callable[[], Awaitable[str]] | None = None) -> str | None:
    _print("topic> ")
    reader = read_line or _make_stdin_reader()
    raw = await reader()
    if raw == "":
        return None
    return raw.strip()


def parse_args(argv: list[str] | None = None) -> tuple[ChatConfig, str | None, int | None]:
    parser = argparse.ArgumentParser(description="Agents talk, rap, or sing in turns or simultaneously.")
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
    parser.add_argument(
        "--topic",
        help="Opening line. Read from stdin (or mic with --voice-input) when omitted.",
    )
    parser.add_argument("--max-utterances", type=int, help="Stop after this many turns.")
    parser.add_argument(
        "--channels",
        "--simultaneous",
        dest="chorus_mode",
        action="store_const",
        const="channels",
        default=None,
        help="Run all chorus voices on independent stereo channels with backstage notes.",
    )
    parser.add_argument(
        "--turns",
        dest="chorus_mode",
        action="store_const",
        const="turns",
        help="Run classic one-at-a-time round-robin turns.",
    )
    parser.add_argument(
        "--director",
        dest="director_enabled",
        action="store_const",
        const=True,
        default=None,
        help="Use dedicated backstage Director model for coordination (default).",
    )
    parser.add_argument(
        "--no-director",
        dest="director_enabled",
        action="store_const",
        const=False,
        help="Disable Director model and fall back to peer [note] coordination.",
    )
    parser.add_argument(
        "--director-model",
        help="Model id for backstage Director, overriding config.toml.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show singer name plates and backstage notes on the stage and in the terminal.",
    )
    parser.add_argument(
        "--show-notes",
        dest="show_notes",
        action="store_const",
        const=True,
        default=None,
        help="Show silent [note] coordination in terminal and stage (default).",
    )
    parser.add_argument(
        "--hide-notes",
        "--no-notes",
        dest="show_notes",
        action="store_const",
        const=False,
        help="Hide backstage [note] messages from terminal and stage.",
    )
    parser.add_argument(
        "--no-faces",
        "--no-stage",
        dest="no_stage",
        action="store_true",
        help="Run without faces / browser stage.",
    )
    parser.add_argument(
        "--port",
        type=int,
        help="Browser stage HTTP port on 127.0.0.1 (0 for random).",
    )
    parser.add_argument(
        "--camera",
        action="store_true",
        help="Open the webcam mirror on the stage.",
    )
    parser.add_argument(
        "--no-camera",
        action="store_true",
        help="Keep the stage webcam mirror off.",
    )
    parser.add_argument(
        "--voice-input",
        "--mic",
        "--listen",
        dest="voice_input",
        action="store_true",
        default=None,
        help="Enable microphone VAD + STT for your input (Chorus TTS audio output is always on).",
    )
    parser.add_argument(
        "--no-voice-input",
        "--no-mic",
        "--no-listen",
        dest="no_voice_input",
        action="store_true",
        help="Use keyboard input only; Chorus still speaks/sings out loud.",
    )
    parser.add_argument("--stt-model", help="ONNX ASR model id, overriding config.toml.")
    parser.add_argument("--vad-threshold", type=float, help="Silero VAD speech threshold (0-1).")
    args = parser.parse_args(argv)
    config = load_config(args.config, _root())
    config = apply_overrides(
        config,
        provider=args.provider,
        model=args.model,
        director_model=args.director_model,
        system_prompt=args.system,
        max_tokens=args.max_tokens,
    )
    if args.chorus_mode == "channels":
        config.chorus_mode = "channels"
        config.chorus_simultaneous = True
    elif args.chorus_mode == "turns":
        config.chorus_mode = "turns"
        config.chorus_simultaneous = False
    if args.director_enabled is not None:
        config.director_enabled = bool(args.director_enabled)
    if args.debug:
        config.debug = True
    if args.show_notes is not None:
        config.show_notes = bool(args.show_notes)
    if args.no_stage:
        config.stage_enabled = False
    if args.port is not None:
        if not (0 <= args.port <= 65535):
            parser.error("--port must be between 0 and 65535")
        config.stage_port = args.port
    if args.camera:
        config.stage_camera = True
    if args.no_camera:
        config.stage_camera = False
    if args.voice_input:
        config.listen_enabled = True
    if args.no_voice_input:
        config.listen_enabled = False
    if args.stt_model is not None:
        config.stt_model = args.stt_model
    if args.vad_threshold is not None:
        if not (0.0 < args.vad_threshold < 1.0):
            parser.error("--vad-threshold must be between 0 and 1")
        config.vad_threshold = args.vad_threshold
    return config, args.topic, args.max_utterances


def main(argv: list[str] | None = None) -> None:
    config, topic, max_utterances = parse_args(argv)
    try:
        asyncio.run(run_from_config(config, topic=topic, max_utterances=max_utterances))
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
