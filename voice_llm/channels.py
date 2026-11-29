"""Event-driven 3-channel chorus coordinator with backstage notes, huddles, and song sync."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from threading import Event
from typing import TYPE_CHECKING, Any

from voice_llm.chunker import Segment
from voice_llm.markup import parse_rap, parse_sing
from voice_llm.sing import (
    BEAT_SECONDS,
    RAP_BEAT_SECONDS,
    SAMPLE_RATE,
    MouthPlan,
    Take,
    VisemeSpan,
    VoiceMixer,
    note_hz,
    pitch_ratio,
    play_wav,
    samples_to_wav,
    synthesize_aligned,
    synthesize_take,
    target_seconds,
    wav_seconds,
)
from voice_llm.motions import MotionCue, schedule_stage_motion
from voice_llm.places import PlaceCue, schedule_stage_place
from voice_llm.props import PropMove, format_wardrobe, schedule_stage_prop
from voice_llm.stage_log import (
    ChannelStateKind,
    ChannelView,
    StageLog,
    channel_turn_messages,
    collision_reflex_messages,
)
from voice_llm.transport import (
    ClipMeta,
    SongTransport,
    build_clip_meta,
    truncate_played_clips,
)

if TYPE_CHECKING:
    from voice_llm.chorus import Agent
    from voice_llm.faces import FaceStage

Writer = Callable[[str], None]
Synthesize = Callable[[Take, str], bytes]
Play = Callable[[bytes], None]

MAX_HUDDLE_ROUNDS = 3
LEAD_LOOKAHEAD_SEC = 0.90
PEER_STAGGER_SEC = 0.65
COLLISION_MIN_QUEUED_SEC = 0.20
COLLISION_GRACE_SEC = 0.20


def segments_to_markup(segments: list[Segment]) -> str:
    """Rebuild public spoken, rapped, or sung markup while omitting notes and controls."""
    parts: list[str] = []
    emotion = next(
        (seg.emotion for seg in segments if seg.emotion and seg.kind in ("speech", "rap", "sing")),
        None,
    )
    if emotion:
        parts.append(f"[emotion={emotion}] ")
    active: str | None = None
    active_bar: int | None = None

    def close_active() -> None:
        nonlocal active, active_bar
        if active == "sing":
            parts.append("[/sing]")
        elif active == "rap":
            parts.append("[/rap]")
        active = None
        active_bar = None

    for seg in segments:
        if seg.kind in ("note", "control"):
            continue
        if seg.kind in ("prop", "motion", "place"):
            close_active()
            label = seg.text.strip()
            if not label:
                continue
            if parts and not parts[-1].endswith(" "):
                parts.append(" ")
            parts.append(f"({label})")
            continue
        body = seg.text.strip()
        if not body:
            continue
        if seg.kind == "sing":
            if active != "sing" or seg.bar != active_bar:
                close_active()
                if parts and not parts[-1].endswith(" "):
                    parts.append(" ")
                open_tag = f"[sing bar={seg.bar}]" if seg.bar is not None else "[sing]"
                parts.append(open_tag)
                active = "sing"
                active_bar = seg.bar
            else:
                parts.append(" ")
            parts.append(body)
            continue
        if seg.kind == "rap":
            if active != "rap":
                close_active()
                if parts and not parts[-1].endswith(" "):
                    parts.append(" ")
                parts.append("[rap]")
                active = "rap"
            else:
                parts.append(" / ")
            parts.append(body)
            continue
        close_active()
        if parts and not parts[-1].endswith(" "):
            parts.append(" ")
        parts.append(body)

    close_active()
    return "".join(parts).strip()


def _spelling_spans(text: str, duration: float) -> list[VisemeSpan]:
    if duration <= 0:
        return []
    try:
        from voice_llm.faces import viseme_for
    except Exception:
        return []
    words = [w for w in text.split() if any(c.isalpha() for c in w)]
    if not words:
        return []
    step = duration / len(words)
    return [VisemeSpan(viseme_for(w), idx * step, step) for idx, w in enumerate(words)]


def _render_take_aligned(
    synthesize: Synthesize,
    take: Take,
    voice: str,
) -> tuple[bytes, list[VisemeSpan]]:
    if synthesize is synthesize_take:
        samples, spans = synthesize_aligned(take, voice)
        return samples_to_wav(samples, SAMPLE_RATE), spans
    if take.style == "rest":
        dur = max(0.0, float(take.seconds or 0.0))
        n = max(1, int(round(dur * SAMPLE_RATE))) if dur > 0 else 0
        spans = [VisemeSpan("rest", 0.0, dur, 0.0)] if dur > 0 else []
        return samples_to_wav(samples_zeros(n), SAMPLE_RATE), spans
    wav = synthesize(take, voice)
    return wav, _spelling_spans(take.text, wav_seconds(wav))


def samples_zeros(count: int):
    import numpy as np

    return np.zeros(max(0, count), dtype=np.float32)


def _schedule_stage_cue(
    stage: FaceStage | None,
    mixer: VoiceMixer | None,
    speaker: str,
    cue: MouthPlan | None,
    wav: bytes,
    *,
    start_sample: int | None = None,
) -> None:
    if stage is None or cue is None:
        return
    try:
        from voice_llm.faces import FaceCue
    except Exception:
        return

    delay = (
        0.0
        if mixer is None
        else mixer.enqueue_delay_seconds(speaker, start_sample=start_sample) + mixer.output_latency()
    )
    duration = wav_seconds(wav)
    words = cue.words
    schedule_words = getattr(stage, "schedule_words", None)
    if words and callable(schedule_words):
        schedule_words(speaker, words, delay=delay, duration=duration)
    if cue.spans:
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
        if callable(schedule):
            schedule(speaker, events)
            return
        for item in events:
            stage.show(speaker, item[0], delay=item[1], duration=item[2])
    elif duration > 0:
        stage.show(speaker, FaceCue("rest", cue.emotion, cue.pitch), delay=delay, duration=duration)


def _stage_set_huddling(stage: FaceStage | None, active: bool) -> None:
    if stage is None:
        return
    setter = getattr(stage, "set_huddling", None)
    if callable(setter):
        setter(active)


def _stage_add_note(stage: FaceStage | None, sender: str, target: str, text: str) -> None:
    if stage is None:
        return
    adder = getattr(stage, "add_note", None)
    if callable(adder):
        adder(sender, target, text)


def _stage_reset_head(stage: FaceStage | None, name: str) -> None:
    if stage is None:
        return
    reset_one = getattr(stage, "reset_head", None)
    if callable(reset_one):
        reset_one(name)


@dataclass
class _QueuedWorkItem:
    take: Take | None = None
    emotion: str | None = None
    note_token: str | None = None
    bar: int | None = None
    start_sample: int | None = None
    gain: float = 1.0
    prop: PropMove | None = None
    motion: MotionCue | None = None
    place: PlaceCue | None = None


@dataclass
class _RenderedClipItem:
    wav: bytes
    cue: MouthPlan | None
    meta: ClipMeta | None
    start_sample: int | None = None
    gain: float = 1.0
    prop: PropMove | None = None
    motion: MotionCue | None = None
    place: PlaceCue | None = None


@dataclass
class _ChannelSlot:
    agent: Agent
    llm_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    state: ChannelStateKind = "idle"
    preview_parts: list[str] = field(default_factory=list)
    active_bar: int | None = None
    vocal_segments: list[Segment] = field(default_factory=list)
    enqueued: list[tuple[ClipMeta, Event]] = field(default_factory=list)
    audio_started_at: float | None = None
    dropped: bool = False
    truncated_override: str | None = None
    active_task: asyncio.Task[tuple[str, str, bool]] | None = None
    reflex_task: asyncio.Task[None] | None = None
    utterance_seq: int = 0
    heard_vocal_seq: dict[str, int] = field(default_factory=dict)
    pending_note_wake: bool = False
    pending_clause_wake: bool = False

    def reset_for_run(self) -> None:
        self.state = "idle"
        self.preview_parts.clear()
        self.active_bar = None
        self.vocal_segments.clear()
        self.enqueued.clear()
        self.audio_started_at = None
        self.dropped = False
        self.truncated_override = None

    def view(self) -> ChannelView:
        preview = " ".join(self.preview_parts).strip()
        if len(preview) > 90:
            preview = preview[:87] + "..."
        return ChannelView(
            name=self.agent.name,
            state=self.state,
            preview=preview,
            bar=self.active_bar,
        )


def _plan_segment_items(
    segment: Segment,
    speaker: str,
    *,
    transport: SongTransport,
    mixer: VoiceMixer | None,
    bar_tracker: dict[str, object],
    overlap_gain: float = 1.0,
) -> list[_QueuedWorkItem]:
    """Convert one speech/rap/sing segment into ``_QueuedWorkItem``s with bar scheduling."""
    if segment.kind == "sing":
        parsed = parse_sing(segment.text)
        if not parsed:
            return []
        sr = mixer.sample_rate if mixer is not None else SAMPLE_RATE
        now_frame = mixer.frame_clock if mixer is not None else 0
        after_sample: int | None = None
        if mixer is not None and not bar_tracker.get("in_song"):
            queued_sec = mixer.queued_seconds(speaker)
            if queued_sec > 0.0:
                after_sample = now_frame + int(round(queued_sec * sr))

        seg_bar = segment.bar
        cur_bar = bar_tracker.get("bar")
        need_anchor = (not bar_tracker.get("in_song")) or (
            seg_bar is not None and seg_bar != cur_bar
        )
        bar_beats_total = sum(b for _s, _n, b in parsed if b > 0)
        bars_spanned = max(1, int(math.ceil(max(bar_beats_total, 0.25) / 4.0)))

        first_start: int | None = None
        if need_anchor:
            resolved_bar, first_start = transport.schedule_bar(
                speaker,
                seg_bar,
                bars_spanned=bars_spanned,
                mixer_frame=now_frame,
                sample_rate=sr,
                after_sample=after_sample,
            )
            bar_tracker["in_song"] = True
            bar_tracker["bar"] = resolved_bar
            bar_tracker["cum_beats"] = 0.0
            bar_tracker["cum_samples"] = 0
        else:
            resolved_bar = int(cur_bar) if isinstance(cur_bar, int) else 1

        cum_beats = float(bar_tracker.get("cum_beats", 0.0))  # type: ignore[arg-type]
        cum_samples = int(bar_tracker.get("cum_samples", 0))  # type: ignore[arg-type]
        items: list[_QueuedWorkItem] = []
        for idx, (syllable, note, beats) in enumerate(parsed):
            if beats <= 0:
                continue
            cum_beats += beats
            target_samples = max(
                cum_samples + 1,
                int(round(cum_beats * BEAT_SECONDS * SAMPLE_RATE)),
            )
            exact_sec = (target_samples - cum_samples) / float(SAMPLE_RATE)
            cum_samples = target_samples
            beat_str = f"{beats:g}"
            start_s = first_start if idx == 0 else None
            if note == "R":
                take = Take("_", None, exact_sec, style="rest", ensemble=True)
                token = f"_(R,{beat_str})"
            else:
                take = Take(
                    syllable,
                    pitch_ratio(note_hz(note)),
                    exact_sec,
                    style="sing",
                    ensemble=True,
                )
                token = f"{syllable}({note},{beat_str})"
            items.append(
                _QueuedWorkItem(
                    take=take,
                    emotion=segment.emotion,
                    note_token=token,
                    bar=resolved_bar,
                    start_sample=start_s,
                    gain=1.0,
                )
            )
        bar_tracker["cum_beats"] = cum_beats
        bar_tracker["cum_samples"] = cum_samples
        # Update spanned bars when sing_flush="note" streams multiple syllables in one bar
        total_spanned = max(1, int(math.ceil(cum_beats / 4.0)))
        if total_spanned > 1:
            transport.schedule_bar(
                speaker,
                resolved_bar,
                bars_spanned=total_spanned,
                mixer_frame=now_frame,
                sample_rate=sr,
            )
        return items

    # Leaving sing mode
    bar_tracker["in_song"] = False

    if segment.kind == "rap":
        bars = parse_rap(segment.text)
        return [
            _QueuedWorkItem(
                take=Take(
                    bar_text,
                    None,
                    beats * RAP_BEAT_SECONDS if beats is not None else None,
                    style="rap",
                ),
                emotion=segment.emotion,
                gain=overlap_gain,
            )
            for bar_text, beats in bars
        ]

    text = segment.text.strip()
    if not text:
        return []
    return [
        _QueuedWorkItem(
            take=Take(text, None, None, style="speech"),
            emotion=segment.emotion,
            gain=overlap_gain,
        )
    ]


class _ChannelCoordinator:
    def __init__(
        self,
        agents: list[Agent],
        chunks: list[tuple[str, str]],
        *,
        synthesize: Synthesize,
        mixer: VoiceMixer | None,
        play: Play,
        write: Writer,
        max_turns: int,
        max_utterances: int | None,
        stage: FaceStage | None,
        spoken_counter: list[int] | None,
        unmuted: asyncio.Event | None,
        show_notes: bool,
        lead_lookahead_sec: float,
        addressed_speaker: str | None,
    ) -> None:
        self.agents = list(agents)
        self.slots = {agent.name: _ChannelSlot(agent) for agent in self.agents}
        self.canonical_order = [agent.name for agent in self.agents]
        self.log = StageLog(chunks, self.canonical_order)
        self.transport = SongTransport()
        self.synthesize = synthesize
        self.mixer = mixer
        self.play = play
        self.write = write
        self.max_turns = max_turns
        self.max_utterances = max_utterances
        self.stage = stage
        self.spoken_counter = spoken_counter
        self.unmuted = unmuted
        self.show_notes = show_notes
        self.lead_lookahead_sec = lead_lookahead_sec
        self.addressed_speaker = addressed_speaker

        self.spoken_local = 0
        self.inflight_vocal = 0
        self.last_printed_speaker: str | None = None
        self._bus_event = asyncio.Event()

    def _remaining_budget(self) -> int | None:
        if self.max_utterances is None:
            return None
        return max(0, self.max_utterances - (self.spoken_local + self.inflight_vocal))

    def _budget_exhausted(self) -> bool:
        return self.max_utterances is not None and self.spoken_local >= self.max_utterances

    async def _wait_unmuted(self) -> None:
        while self.unmuted is not None and not self.unmuted.is_set():
            await self.unmuted.wait()

    def _wardrobe_text(self) -> str:
        export = getattr(self.stage, "export_wardrobe", None)
        if not callable(export):
            return ""
        text = format_wardrobe(export(), self.canonical_order)
        current = getattr(self.stage, "current_place", None)
        if callable(current):
            text = f"{text} | place: {current()}"
        return text

    def _prop_tools(self) -> list[dict] | None:
        definitions = getattr(self.stage, "prop_tool_definitions", None)
        if not callable(definitions):
            return None
        tools = definitions()
        return list(tools) if tools else None

    def _channel_views(self) -> list[ChannelView]:
        return [self.slots[name].view() for name in self.canonical_order]

    def _active_song_bar(self) -> int | None:
        if self.mixer is None:
            return None
        self.transport.maybe_expire(self.mixer.frame_clock, self.mixer.sample_rate)
        return self.transport.current_bar(self.mixer.frame_clock, self.mixer.sample_rate)

    def _print_vocal(self, speaker: str, piece: str) -> None:
        text = piece.strip()
        if not text:
            return
        if self.last_printed_speaker != speaker:
            self.write(f"\n{speaker}> {text} ")
            self.last_printed_speaker = speaker
        else:
            self.write(f"{text} ")

    def _print_note(self, sender: str, target_label: str, text: str) -> None:
        if not self.show_notes:
            return
        self.last_printed_speaker = None
        self.write(f"\n  [note {sender} -> {target_label}] {text}\n")
        _stage_add_note(self.stage, sender, target_label, text)

    def _on_note_emitted(self, sender: str, segment: Segment) -> None:
        note = self.log.add_note(sender, segment.text, targets=segment.target)
        if note is None:
            return
        self._print_note(sender, note.target_label(), note.text)
        for name, slot in self.slots.items():
            if name != sender and note.visible_to(name):
                slot.pending_note_wake = True
        self._bus_event.set()

    def _on_vocal_started(self, jumper: _ChannelSlot, first_segment: Segment) -> None:
        _stage_set_huddling(self.stage, False)
        if first_segment.kind in ("speech", "rap"):
            for name, peer in self.slots.items():
                if name == jumper.agent.name:
                    continue
                if peer.heard_vocal_seq.get(jumper.agent.name) != jumper.utterance_seq:
                    peer.pending_clause_wake = True
        self._bus_event.set()

    def _on_audio_entered(self, jumper: _ChannelSlot, first_meta: ClipMeta) -> None:
        """When ``jumper``'s first speech/rap clip hits ``VoiceMixer``, offer active peers a reflex check."""
        if first_meta.kind not in ("speech", "rap") or self.mixer is None:
            return
        preview = " ".join(jumper.preview_parts).strip() or first_meta.text
        for name, peer in self.slots.items():
            if name == jumper.agent.name or peer.dropped:
                continue
            if peer.state not in ("speaking", "rapping"):
                continue
            if self.mixer.queued_seconds(name) < COLLISION_MIN_QUEUED_SEC:
                continue
            if peer.reflex_task is None or peer.reflex_task.done():
                peer.reflex_task = asyncio.create_task(
                    self._run_collision_reflex(peer, jumper.agent.name, preview)
                )

    async def _run_collision_reflex(
        self,
        victim: _ChannelSlot,
        interjector: str,
        interjector_preview: str,
    ) -> None:
        if self.mixer is None:
            return
        async with victim.llm_lock:
            if victim.dropped or self.mixer.queued_seconds(victim.agent.name) < 0.15:
                return
            if self.unmuted is not None and not self.unmuted.is_set():
                return

            heard_parts: list[str] = []
            queued_parts: list[str] = []
            for meta, done_ev in victim.enqueued:
                if done_ev.is_set():
                    heard_parts.append(meta.text)
                else:
                    queued_parts.append(meta.text)
            if not queued_parts:
                return

            msgs = collision_reflex_messages(
                victim.agent.name,
                heard_so_far=" ".join(heard_parts),
                queued_ahead=" ".join(queued_parts),
                interjector=interjector,
                interjector_preview=interjector_preview,
                recent_public=self.log.recent_public(3),
            )
            turn = victim.agent.session.start_messages(msgs)
            saw_drop = False
            trail_segments: list[Segment] = []
            async for seg in victim.agent.session.iter_segments(turn):
                if seg.kind == "note":
                    self._on_note_emitted(victim.agent.name, seg)
                    continue
                if seg.kind == "control" and seg.text == "drop":
                    saw_drop = True
                    continue
                if seg.kind == "control" and seg.text == "hold":
                    return
                if saw_drop and seg.kind == "speech":
                    trail_segments.append(seg)

            if not saw_drop:
                return

            victim.dropped = True
            report = self.mixer.drop_channel(victim.agent.name, fade_ms=30.0)
            _stage_reset_head(self.stage, victim.agent.name)

            # Reconstruct exact audible timeline: completed clips + dropped report
            report_idx = 0
            timeline: list[tuple[ClipMeta, float | None]] = []
            for meta, done_ev in victim.enqueued:
                if report_idx < len(report) and report[report_idx][0] is meta:
                    timeline.append((meta, report[report_idx][1]))
                    report_idx += 1
                elif done_ev.is_set():
                    timeline.append((meta, None))
                else:
                    timeline.append((meta, 0.0))

            truncated, _was_cut = truncate_played_clips(timeline)

            # Synthesize optional short trail-off ("—oh, sorry.")
            if trail_segments:
                trail_words: list[str] = []
                for t_seg in trail_segments[:2]:
                    t_text = t_seg.text.strip()
                    if not t_text:
                        continue
                    trail_words.append(t_text)
                    take = Take(t_text, None, None, style="speech")
                    wav, spans = await asyncio.to_thread(
                        _render_take_aligned, self.synthesize, take, victim.agent.voice
                    )
                    cue = MouthPlan(
                        t_seg.emotion,
                        None,
                        tuple(spans),
                        build_clip_meta(take, wav_seconds(wav), spans).word_starts,
                    )
                    _schedule_stage_cue(self.stage, self.mixer, victim.agent.name, cue, wav)
                    ev = self.mixer.enqueue_wav(victim.agent.name, wav)
                    await asyncio.to_thread(ev.wait, 2.0)
                if trail_words:
                    tail_joined = " ".join(trail_words)
                    truncated = f"{truncated} {tail_joined}".strip() if truncated else tail_joined

            victim.truncated_override = truncated
            self.last_printed_speaker = None
            self.write(f"\n  [{victim.agent.name} dropped off]\n")

    async def _run_agent_step(
        self,
        slot: _ChannelSlot,
        *,
        allow_idle: bool,
        addressed: bool,
        header_ready: asyncio.Event | None = None,
    ) -> tuple[str, str, bool]:
        """Run one channel wakeup for ``slot.agent``. Returns ``(name, public_text, emitted_note)``."""
        agent = slot.agent
        slot.pending_note_wake = False
        slot.pending_clause_wake = False
        work_q: asyncio.Queue[_QueuedWorkItem | None] = asyncio.Queue()
        clip_q: asyncio.Queue[_RenderedClipItem | None] = asyncio.Queue()
        emitted_note = False
        claimed_budget = False
        bar_tracker: dict[str, object] = {"in_song": False}

        async def synth_worker() -> None:
            try:
                while True:
                    item = await work_q.get()
                    if item is None:
                        return
                    if slot.dropped:
                        continue
                    if item.prop is not None:
                        await clip_q.put(
                            _RenderedClipItem(wav=b"", cue=None, meta=None, prop=item.prop)
                        )
                        continue
                    if item.motion is not None:
                        await clip_q.put(
                            _RenderedClipItem(wav=b"", cue=None, meta=None, motion=item.motion)
                        )
                        continue
                    if item.place is not None:
                        await clip_q.put(
                            _RenderedClipItem(wav=b"", cue=None, meta=None, place=item.place)
                        )
                        continue
                    if item.take is None:
                        continue
                    wav, spans = await asyncio.to_thread(
                        _render_take_aligned, self.synthesize, item.take, agent.voice
                    )
                    dur = wav_seconds(wav)
                    meta = build_clip_meta(
                        item.take,
                        dur,
                        spans,
                        note_token=item.note_token,
                        bar=item.bar,
                    )
                    cue = MouthPlan(item.emotion, item.take.pitch, tuple(spans), meta.word_starts)
                    await clip_q.put(
                        _RenderedClipItem(
                            wav=wav,
                            cue=cue,
                            meta=meta,
                            start_sample=item.start_sample,
                            gain=item.gain,
                        )
                    )
            finally:
                await clip_q.put(None)

        async def play_worker() -> None:
            events: list[Event] = []
            while True:
                rendered = await clip_q.get()
                if rendered is None:
                    break
                if slot.dropped:
                    continue
                if rendered.prop is not None:
                    await self._wait_unmuted()
                    schedule_stage_prop(self.stage, self.mixer, agent.name, rendered.prop)
                    continue
                if rendered.motion is not None:
                    await self._wait_unmuted()
                    schedule_stage_motion(self.stage, self.mixer, agent.name, rendered.motion)
                    continue
                if rendered.place is not None:
                    await self._wait_unmuted()
                    schedule_stage_place(self.stage, self.mixer, agent.name, rendered.place)
                    continue
                await self._wait_unmuted()
                if slot.dropped:
                    continue
                if self.mixer is not None:
                    _schedule_stage_cue(
                        self.stage,
                        self.mixer,
                        agent.name,
                        rendered.cue,
                        rendered.wav,
                        start_sample=rendered.start_sample,
                    )
                    ev = self.mixer.enqueue_wav(
                        agent.name,
                        rendered.wav,
                        start_sample=rendered.start_sample,
                        meta=rendered.meta,
                        gain=rendered.gain,
                    )
                    first_audio = slot.audio_started_at is None
                    if first_audio:
                        slot.audio_started_at = time.monotonic()
                    slot.enqueued.append((rendered.meta, ev))
                    events.append(ev)
                    if first_audio:
                        self._on_audio_entered(slot, rendered.meta)
                        self._bus_event.set()
                else:
                    _schedule_stage_cue(self.stage, None, agent.name, rendered.cue, rendered.wav)
                    slot.audio_started_at = slot.audio_started_at or time.monotonic()
                    done = Event()
                    await asyncio.to_thread(self.play, rendered.wav)
                    done.set()
                    slot.enqueued.append((rendered.meta, done))

            if events and self.mixer is not None:
                sync_dev = getattr(self.mixer, "sync_output_device", None)
                while not events[-1].is_set():
                    if callable(sync_dev):
                        sync_dev()
                    await asyncio.to_thread(events[-1].wait, 0.05)
            await self._wait_unmuted()

        synth_task = asyncio.create_task(synth_worker())
        play_task = asyncio.create_task(play_worker())

        try:
            async with slot.llm_lock:
                slot.reset_for_run()
                slot.utterance_seq += 1
                for other_name, other_slot in self.slots.items():
                    if other_name != agent.name and other_slot.vocal_segments:
                        slot.heard_vocal_seq[other_name] = other_slot.utterance_seq
                messages = channel_turn_messages(
                    agent.system_prompt,
                    agent.name,
                    self.log,
                    self._channel_views(),
                    max_turns=self.max_turns,
                    allow_idle=allow_idle,
                    addressed=addressed,
                    active_song_bar=self._active_song_bar(),
                    wardrobe=self._wardrobe_text(),
                )
                turn = agent.session.start_messages(messages, tools=self._prop_tools())
                peers_vocal_at_start = any(
                    s.agent.name != agent.name and s.state in ("speaking", "rapping")
                    for s in self.slots.values()
                )
                overlap_gain = 0.85 if peers_vocal_at_start else 1.0

                async for segment in agent.session.iter_segments(turn):
                    if segment.kind == "note":
                        emitted_note = True
                        self._on_note_emitted(agent.name, segment)
                        if header_ready is not None:
                            header_ready.set()
                        continue

                    if segment.kind == "control":
                        if header_ready is not None:
                            header_ready.set()
                        if segment.text == "idle" and allow_idle and not slot.vocal_segments:
                            agent.session.cancel()
                            break
                        continue

                    if segment.kind == "prop":
                        slot.vocal_segments.append(segment)
                        self._print_vocal(agent.name, f"({segment.text})")
                        if segment.prop is not None:
                            work_q.put_nowait(_QueuedWorkItem(prop=segment.prop))
                        if header_ready is not None:
                            header_ready.set()
                        continue

                    if segment.kind == "motion":
                        slot.vocal_segments.append(segment)
                        self._print_vocal(agent.name, f"({segment.text})")
                        if segment.motion is not None:
                            work_q.put_nowait(_QueuedWorkItem(motion=segment.motion))
                        if header_ready is not None:
                            header_ready.set()
                        continue

                    if segment.kind == "place":
                        slot.vocal_segments.append(segment)
                        self._print_vocal(agent.name, f"({segment.text})")
                        if segment.place is not None:
                            work_q.put_nowait(_QueuedWorkItem(place=segment.place))
                        if header_ready is not None:
                            header_ready.set()
                        continue

                    # Vocal segment ("speech", "rap", "sing")
                    rem = self._remaining_budget()
                    if not claimed_budget:
                        if rem is not None and rem <= 0:
                            agent.session.cancel()
                            break
                        claimed_budget = True
                        self.inflight_vocal += 1

                    first_vocal = len(slot.vocal_segments) == 0
                    slot.vocal_segments.append(segment)
                    slot.preview_parts.append(segment.text)
                    if segment.kind == "sing":
                        slot.state = "singing"
                    elif segment.kind == "rap":
                        slot.state = "rapping"
                    else:
                        slot.state = "speaking"

                    work_items = _plan_segment_items(
                        segment,
                        agent.name,
                        transport=self.transport,
                        mixer=self.mixer,
                        bar_tracker=bar_tracker,
                        overlap_gain=overlap_gain,
                    )
                    if segment.kind == "sing" and isinstance(bar_tracker.get("bar"), int):
                        slot.active_bar = int(bar_tracker["bar"])  # type: ignore[arg-type]

                    self._print_vocal(agent.name, segment.text)
                    for w_item in work_items:
                        work_q.put_nowait(w_item)

                    if first_vocal:
                        if header_ready is not None:
                            header_ready.set()
                        self._on_vocal_started(slot, segment)
                        self._bus_event.set()

            if header_ready is not None:
                header_ready.set()
            work_q.put_nowait(None)

            await asyncio.gather(synth_task, play_task)
            if slot.reflex_task is not None and not slot.reflex_task.done():
                await asyncio.gather(slot.reflex_task, return_exceptions=True)
        except asyncio.CancelledError:
            work_q.put_nowait(None)
            synth_task.cancel()
            play_task.cancel()
            await asyncio.gather(synth_task, play_task, return_exceptions=True)
            if slot.vocal_segments:
                partial = slot.truncated_override or segments_to_markup(slot.vocal_segments)
                if partial:
                    self.log.add_public(agent.name, partial, interrupted=True)
            if claimed_budget:
                self.inflight_vocal = max(0, self.inflight_vocal - 1)
            slot.state = "idle"
            slot.active_bar = None
            raise
        finally:
            if header_ready is not None:
                header_ready.set()
            work_q.put_nowait(None)

        if slot.dropped and slot.truncated_override is not None:
            final_text = slot.truncated_override
        else:
            final_text = segments_to_markup(slot.vocal_segments)

        if claimed_budget:
            self.inflight_vocal = max(0, self.inflight_vocal - 1)
            if final_text:
                self.spoken_local += 1
                if self.spoken_counter is not None:
                    self.spoken_counter[0] += 1

        slot.state = "idle"
        slot.active_bar = None
        self._bus_event.set()
        return agent.name, final_text, emitted_note

    async def run(self) -> None:
        order_names = [agent.name for agent in self.agents]
        huddle_rounds = 0
        empty_curtains = 0
        first_wave = True
        uncommitted_wave: dict[str, tuple[str, str, bool]] = {}

        try:
            while not self._budget_exhausted():
                await self._wait_unmuted()
                if self._budget_exhausted():
                    return

                lead_name = order_names[0]
                peer_names = order_names[1:]
                force_curtain = huddle_rounds >= MAX_HUDDLE_ROUNDS or len(order_names) == 1
                is_addressed = first_wave and (
                    self.addressed_speaker is not None
                    and self.addressed_speaker.casefold() == lead_name.casefold()
                )
                first_wave = False

                lead_slot = self.slots[lead_name]
                header_ev = asyncio.Event()
                lead_slot.state = "starting"
                lead_task = asyncio.create_task(
                    self._run_agent_step(
                        lead_slot,
                        allow_idle=not force_curtain,
                        addressed=is_addressed,
                        header_ready=header_ev,
                    )
                )
                lead_slot.active_task = lead_task

                if peer_names:
                    try:
                        await asyncio.wait_for(header_ev.wait(), timeout=self.lead_lookahead_sec)
                    except asyncio.TimeoutError:
                        pass

                wave_tasks: dict[str, asyncio.Task[tuple[str, str, bool]]] = {lead_name: lead_task}

                for idx, p_name in enumerate(peer_names):
                    rem = self._remaining_budget()
                    if rem is not None and rem <= 0:
                        break
                    p_slot = self.slots[p_name]
                    stagger_next = (
                        idx + 1 < len(peer_names)
                        and lead_slot.state in ("starting", "speaking", "rapping")
                        and not self.transport.active
                    )
                    peer_header_ev = asyncio.Event() if stagger_next else None
                    p_task = asyncio.create_task(
                        self._run_agent_step(
                            p_slot,
                            allow_idle=True,
                            addressed=False,
                            header_ready=peer_header_ev,
                        )
                    )
                    p_slot.active_task = p_task
                    wave_tasks[p_name] = p_task
                    if peer_header_ev is not None:
                        try:
                            await asyncio.wait_for(
                                peer_header_ev.wait(), timeout=PEER_STAGGER_SEC
                            )
                        except asyncio.TimeoutError:
                            pass

                wave_results: dict[str, tuple[str, str, bool]] = {}
                uncommitted_wave = wave_results
                wave_notes = False

                # Event loop while any channel in this wave is streaming or playing
                while wave_tasks:
                    self._bus_event.clear()
                    wait_set: set[asyncio.Task[Any]] = set(wave_tasks.values())
                    bus_waiter = asyncio.create_task(self._bus_event.wait())
                    wait_set.add(bus_waiter)
                    try:
                        done, _pending = await asyncio.wait(
                            wait_set,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        if not bus_waiter.done():
                            bus_waiter.cancel()
                            await asyncio.gather(bus_waiter, return_exceptions=True)

                    finished_names = [
                        name for name, task in list(wave_tasks.items()) if task in done
                    ]
                    for name in finished_names:
                        task = wave_tasks.pop(name)
                        slot = self.slots[name]
                        slot.active_task = None
                        speaker_name, public_text, had_note = task.result()
                        if had_note:
                            wave_notes = True
                        prev_text = wave_results.get(speaker_name, ("", "", False))[1]
                        combined = (
                            f"{prev_text} {public_text}".strip() if prev_text else public_text
                        )
                        wave_results[speaker_name] = (speaker_name, combined, had_note)

                    # Wake any idle channel that received a new [note] or missed an active speaker's words
                    if wave_tasks and not self._budget_exhausted():
                        any_long_speech = self.mixer is not None and any(
                            self.slots[n].state in ("speaking", "rapping")
                            and self.mixer.queued_seconds(n) > 0.45
                            for n in self.canonical_order
                        )
                        for name in order_names:
                            if name in wave_tasks:
                                continue
                            slot = self.slots[name]
                            should_wake = slot.pending_note_wake or (
                                slot.pending_clause_wake and any_long_speech
                            )
                            if not should_wake:
                                continue
                            rem = self._remaining_budget()
                            if rem is not None and rem <= 0:
                                slot.pending_note_wake = False
                                slot.pending_clause_wake = False
                                continue
                            re_task = asyncio.create_task(
                                self._run_agent_step(
                                    slot,
                                    allow_idle=True,
                                    addressed=False,
                                )
                            )
                            slot.active_task = re_task
                            wave_tasks[name] = re_task

                # Commit non-empty vocalizations in canonical roster order when multiple sang/spoke
                vocal_speakers: list[str] = []
                for canonical_name in self.canonical_order:
                    res = wave_results.get(canonical_name)
                    if res is not None and res[1]:
                        vocal_speakers.append(canonical_name)
                        was_dropped = self.slots[canonical_name].dropped
                        self.log.add_public(canonical_name, res[1], interrupted=was_dropped)
                uncommitted_wave = {}

                if self.last_printed_speaker is not None:
                    self.write("\n")
                    self.last_printed_speaker = None

                # Reset song transport & archive song-drafting notes once a song finishes draining
                if self.transport.active:
                    if self.mixer is None or not any(
                        self.mixer.channel_playing(n) for n in self.canonical_order
                    ):
                        self.transport.reset()
                        self.log.archive_song_notes()

                if vocal_speakers:
                    huddle_rounds = 0
                    empty_curtains = 0
                    _stage_set_huddling(self.stage, False)
                    last_v = vocal_speakers[-1]
                    idx = order_names.index(last_v)
                    nxt = (idx + 1) % len(order_names)
                    order_names = order_names[nxt:] + order_names[:nxt]
                else:
                    if force_curtain:
                        empty_curtains += 1
                        if empty_curtains >= len(order_names):
                            return
                    huddle_rounds += 1
                    if wave_notes and huddle_rounds < MAX_HUDDLE_ROUNDS:
                        _stage_set_huddling(self.stage, True)
                    else:
                        huddle_rounds = MAX_HUDDLE_ROUNDS
                        _stage_set_huddling(self.stage, False)
                        if (force_curtain or not wave_notes) and len(order_names) > 1:
                            order_names = order_names[1:] + order_names[:1]
        finally:
            _stage_set_huddling(self.stage, False)
            for canonical_name in self.canonical_order:
                res = uncommitted_wave.get(canonical_name)
                if res is not None and res[1]:
                    self.log.add_public(
                        canonical_name,
                        res[1],
                        interrupted=self.slots[canonical_name].dropped,
                    )
            uncommitted_wave = {}
            active = [
                s.active_task
                for s in self.slots.values()
                if s.active_task is not None and not s.active_task.done()
            ]
            reflexes = [
                s.reflex_task
                for s in self.slots.values()
                if s.reflex_task is not None and not s.reflex_task.done()
            ]
            for task in (*active, *reflexes):
                task.cancel()
            if active or reflexes:
                await asyncio.gather(*active, *reflexes, return_exceptions=True)


async def run_channels(
    agents: list[Agent],
    chunks: list[tuple[str, str]],
    *,
    synthesize: Synthesize = synthesize_take,
    mixer: VoiceMixer | None = None,
    play: Play = play_wav,
    write: Writer = lambda _s: None,
    max_turns: int = 10,
    max_utterances: int | None = None,
    stage: FaceStage | None = None,
    spoken_counter: list[int] | None = None,
    unmuted: asyncio.Event | None = None,
    show_notes: bool = True,
    lead_lookahead_sec: float = LEAD_LOOKAHEAD_SEC,
    addressed_speaker: str | None = None,
) -> None:
    """Run all agents on independent voice channels with silent backstage coordination."""
    if not agents:
        raise ValueError("chorus needs at least one agent")
    coordinator = _ChannelCoordinator(
        agents,
        chunks,
        synthesize=synthesize,
        mixer=mixer,
        play=play,
        write=write,
        max_turns=max_turns,
        max_utterances=max_utterances,
        stage=stage,
        spoken_counter=spoken_counter,
        unmuted=unmuted,
        show_notes=show_notes,
        lead_lookahead_sec=lead_lookahead_sec,
        addressed_speaker=addressed_speaker,
    )
    await coordinator.run()
