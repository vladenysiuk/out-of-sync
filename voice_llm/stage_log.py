"""Dual-track stage log (public transcript + recipient-filtered backstage notes) and prompts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from voice_llm.motions import motion_prompt
from voice_llm.places import place_prompt
from voice_llm.props import PROP_PROMPT

ChannelStateKind = Literal["idle", "starting", "speaking", "singing", "rapping"]

_VOCAL_LANES: tuple[tuple[str, str], ...] = (
    ("lead melody", "A3–E4"),
    ("upper thirds harmony", "C4–F4"),
    ("low harmony / bass & echo", "F3–C4"),
)


@dataclass
class PublicEntry:
    speaker: str
    text: str
    chunk_index: int
    interrupted: bool = False


@dataclass(frozen=True)
class NoteEntry:
    sender: str
    targets: tuple[str, ...] | None
    text: str
    song_epoch: int = 0

    def target_label(self) -> str:
        return "all" if self.targets is None else ",".join(self.targets)

    def visible_to(self, name: str) -> bool:
        folded = name.casefold()
        if self.sender.casefold() == folded:
            return True
        if self.targets is None:
            return True
        return any(item.casefold() == folded for item in self.targets)


@dataclass(frozen=True)
class ChannelView:
    name: str
    state: ChannelStateKind = "idle"
    preview: str = ""
    bar: int | None = None


class StageLog:
    """Separates public spoken/sung turns from backstage ``[note]`` coordination.

    Public entries mirror directly into ``chunks`` so external callers and tests
    observe the exact audible transcript (including mid-sentence cutoffs), while
    backstage notes never evict ``max_turns`` conversation history.
    """

    def __init__(
        self,
        chunks: list[tuple[str, str]],
        names: Sequence[str],
        *,
        max_notes_per_view: int = 10,
    ) -> None:
        self.chunks = chunks
        self.names = list(names)
        self._canonical = {name.casefold(): name for name in self.names}
        self.max_notes_per_view = max(1, max_notes_per_view)
        self.public_entries: list[PublicEntry] = [
            PublicEntry(speaker=speaker, text=text, chunk_index=idx)
            for idx, (speaker, text) in enumerate(chunks)
        ]
        self.note_entries: list[NoteEntry] = []
        self._song_epoch: int = 0

    def sync_from_chunks(self) -> None:
        """Ingest any new external entries (such as ``("You", words)``) appended to ``chunks``."""
        while len(self.public_entries) < len(self.chunks):
            idx = len(self.public_entries)
            speaker, text = self.chunks[idx]
            self.public_entries.append(PublicEntry(speaker=speaker, text=text, chunk_index=idx))

    def normalize_targets(self, raw_targets: Sequence[str] | None) -> tuple[str, ...] | None:
        if not raw_targets:
            return None
        resolved: list[str] = []
        for item in raw_targets:
            key = item.strip().casefold()
            if not key or key in {"all", "everyone", "*"}:
                return None
            canonical = self._canonical.get(key)
            if canonical is not None and canonical not in resolved:
                resolved.append(canonical)
        return tuple(resolved) if resolved else None

    def add_public(self, speaker: str, text: str, *, interrupted: bool = False) -> int:
        self.sync_from_chunks()
        cleaned = text.strip()
        chunk_idx = len(self.chunks)
        self.chunks.append((speaker, cleaned))
        entry_id = len(self.public_entries)
        self.public_entries.append(
            PublicEntry(
                speaker=speaker,
                text=cleaned,
                chunk_index=chunk_idx,
                interrupted=interrupted,
            )
        )
        return entry_id

    def update_public(self, entry_id: int, text: str, *, interrupted: bool = False) -> None:
        """Replace an already-committed public entry when playback is cut short mid-line."""
        if not (0 <= entry_id < len(self.public_entries)):
            return
        entry = self.public_entries[entry_id]
        cleaned = text.strip()
        entry.text = cleaned
        entry.interrupted = interrupted
        if 0 <= entry.chunk_index < len(self.chunks):
            self.chunks[entry.chunk_index] = (entry.speaker, cleaned)

    def add_note(
        self,
        sender: str,
        text: str,
        *,
        targets: Sequence[str] | None = None,
    ) -> NoteEntry | None:
        cleaned = " ".join(text.split())
        if not cleaned:
            return None
        norm_targets = self.normalize_targets(targets)
        # Sending a note only to oneself treats as broadcast if no other valid target matched.
        if norm_targets is not None and all(t.casefold() == sender.casefold() for t in norm_targets):
            norm_targets = None
        note = NoteEntry(
            sender=sender,
            targets=norm_targets,
            text=cleaned,
            song_epoch=self._song_epoch,
        )
        self.note_entries.append(note)
        if len(self.note_entries) > 48:
            self.note_entries = self.note_entries[-48:]
        return note

    def archive_song_notes(self) -> None:
        """Advance song epoch once a song finishes so old bar numbers drop from active view."""
        self._song_epoch += 1

    def recent_public(self, max_turns: int) -> list[PublicEntry]:
        self.sync_from_chunks()
        non_empty = [entry for entry in self.public_entries if entry.text]
        if max_turns <= 0:
            return []
        return non_empty[-max_turns:]

    def visible_notes_for(self, name: str) -> list[NoteEntry]:
        visible = [
            note
            for note in self.note_entries
            if note.visible_to(name)
            and (note.song_epoch == self._song_epoch or note.targets is not None)
        ]
        return visible[-self.max_notes_per_view :]


def performer_identity_prompt(base: str, name: str, names: Sequence[str]) -> str:
    """Pure performer system prompt when a separate Director model handles coordination."""
    roster = list(names)
    try:
        slot = roster.index(name)
    except ValueError:
        slot = 0
    lane_role, lane_range = _VOCAL_LANES[slot % len(_VOCAL_LANES)]
    others = [item for item in roster if item != name]
    who = f"The other members of the trio are {', '.join(others)}. " if others else ""
    rules = (
        f"You are {name}. {who}"
        f"When singing together, your natural vocal register is {lane_role} ({lane_range}). "
        f"Speak and sing strictly in character as {name}—never include your name prefix or "
        "backstage jargon, and follow any stage cue or song sheet cleanly.\n"
        + PROP_PROMPT
        + "\n"
        + motion_prompt()
        + "\n"
        + place_prompt()
    )
    return base.rstrip() + "\n\n" + rules


def channel_identity_prompt(base: str, name: str, names: Sequence[str]) -> str:
    """System prompt equipping ``name`` with an independent voice channel and backstage notes."""
    roster = list(names)
    try:
        slot = roster.index(name)
    except ValueError:
        slot = 0
    lane_role, lane_range = _VOCAL_LANES[slot % len(_VOCAL_LANES)]
    others = [item for item in roster if item != name]
    who = f"The other speakers are {', '.join(others)}. " if others else ""

    rules = (
        f"You are {name}. {who}"
        f"Each speaker owns an independent stereo voice channel; your harmony lane is {lane_role} ({lane_range}).\n"
        "Channel & politeness rules:\n"
        "- Silent backstage notes: Start with [note]plan[/note] (to everyone) or [note to=Name]secret[/note] "
        "(private to Name; hidden from others) to coordinate jokes, hand-offs, or songs.\n"
        "- Default to [idle] when someone is speaking: Whenever another channel is STARTING, SPEAKING, or RAPPING, "
        "stay silent by outputting [idle] (alone or right after [note]...[/note]) and let them finish. Do NOT jump "
        "in to speak unless you genuinely want to interject (e.g. a quick reaction, stopping a mistake, or answering "
        "a direct mid-line question)—never speak in parallel just to deliver your own separate take.\n"
        "- Singing is the exception: Simultaneous voices ARE encouraged for [sing] harmonies on 1-beat words and "
        "1.5–2 beat phrase endings (keep fast 0.5-beat lines solo by ONE singer while others stay [idle]).\n"
        "- No rap: Do not use [rap]; deliver roasts or hype banter as punchy speech or melodic singing.\n"
        "- Never jump in 3rd on speech: Jumping in over one speaker should be rare; jumping in 3rd when TWO speakers "
        "are already talking/overlapping is much worse and creates chaos—strictly output [idle] unless singing.\n"
        "- Get silent if interrupted: If somebody interjects while you are speaking, yield politely with [drop] so "
        "you stop talking instead of talking over them.\n"
        "- Multi-part songs: Coordinate key, 4-beat bars, lyrics, and roles compactly in [note] first (avoid "
        "writing full note tags inside [note]), then perform with [sing bar=1]...[/sing] [sing bar=2]...[/sing] "
        "where each bar totals 4 beats using word(Note,beats) and rests _(R,beats).\n"
        + PROP_PROMPT
        + "\n"
        + motion_prompt()
        + "\n"
        + place_prompt()
    )
    return base.rstrip() + "\n\n" + rules


def _format_channel_view(view: ChannelView) -> str:
    if view.state == "idle":
        return f"- {view.name}: IDLE"
    if view.state == "starting":
        detail = f' ("{view.preview}")' if view.preview else ""
        return f"- {view.name}: STARTING{detail}"
    bar_tag = f" [bar {view.bar}]" if view.bar is not None else ""
    snippet = f': "{view.preview}"' if view.preview else ""
    return f"- {view.name}: {view.state.upper()}{bar_tag}{snippet}"


def channel_turn_messages(
    system: str,
    name: str,
    log: StageLog,
    channels: Sequence[ChannelView],
    *,
    max_turns: int,
    allow_idle: bool = True,
    addressed: bool = False,
    active_song_bar: int | None = None,
    wardrobe: str = "",
) -> list[dict[str, str]]:
    """Build ``[system, user]`` messages with separated public history, private notes, and live channels."""
    sections: list[str] = []

    recent = log.recent_public(max_turns)
    if recent:
        conv_lines = [f"{entry.speaker}: {entry.text}" for entry in recent]
        sections.append("[Conversation]\n" + "\n".join(conv_lines))

    notes = log.visible_notes_for(name)
    if notes:
        note_lines = [
            f"[note {note.sender} -> {note.target_label()}] {note.text}" for note in notes
        ]
        sections.append(f"[Backstage Notes visible to {name}]\n" + "\n".join(note_lines))

    if channels:
        chan_lines = [_format_channel_view(view) for view in channels]
        if active_song_bar is not None:
            chan_lines.append(f"Song transport active: bar {active_song_bar} (4 beats/bar)")
        sections.append("[Live Channels]\n" + "\n".join(chan_lines))

    if wardrobe:
        sections.append("[Wardrobe]\n" + wardrobe)

    peer_views = [view for view in channels if view.name != name]
    active_spoken = sum(
        1 for view in peer_views if view.state in ("starting", "speaking", "rapping")
    )
    song_active = active_song_bar is not None or any(
        view.state == "singing" for view in peer_views
    )
    if not allow_idle:
        cue = (
            f"Curtain is up for {name}—do not output [idle]. "
            "Optionally include a brief [note]...[/note], then speak or [sing bar=1] now."
        )
    elif addressed:
        cue = (
            f"You were addressed, {name}. Optionally send [note]...[/note], "
            "then vocalize on your channel."
        )
    elif song_active:
        cue = (
            f"Song channel check, {name}: join in harmony with [sing bar=...] (or [sing]) "
            "in your vocal lane, or reply [idle] (or [note]...[/note] [idle]) to rest."
        )
    elif active_spoken >= 2:
        cue = (
            f"Channel check, {name}: {active_spoken} speakers are ALREADY talking at once—"
            "jumping in 3rd on speech is much worse and creates chaos. Reply [idle] "
            "(or [note]...[/note] [idle]) unless joining a [sing] harmony."
        )
    elif active_spoken == 1:
        cue = (
            f"Channel check, {name}: another speaker already has the floor. Stay polite and "
            "reply [idle] (or [note]...[/note] [idle])—do NOT jump in to speak unless you "
            "really need to interject briefly, or are singing in [sing]."
        )
    else:
        cue = (
            f"Open floor, {name}: vocalize on your channel (with optional [note]...[/note]), "
            "or output [note]...[/note] [idle] to huddle backstage."
        )
    sections.append(cue)

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def collision_reflex_messages(
    name: str,
    *,
    heard_so_far: str,
    queued_ahead: str,
    interjector: str,
    interjector_preview: str,
    recent_public: Sequence[PublicEntry] = (),
) -> list[dict[str, str]]:
    """Build a fast 1-token reflex check when ``interjector`` jumps in while ``name`` is speaking."""
    system = (
        f"You are {name} speaking on your voice channel. {interjector} just interjected on their "
        "channel while you still have unplayed words queued. Out of politeness, get silent by "
        "replying with [drop] (optionally followed by a brief 1-3 word trail-off like '—go ahead') "
        "so you stop talking and yield the floor. Reply [hold] ONLY in the rare case where "
        "finishing 1-2 final words or refusing to yield is essential to the bit."
    )
    context = "\n".join(f"{e.speaker}: {e.text}" for e in recent_public[-3:])
    body_parts = []
    if context:
        body_parts.append(context)
    body_parts.append(f'Heard from you so far: "{heard_so_far or "..."}"')
    body_parts.append(f'Still queued on your channel: "{queued_ahead}"')
    body_parts.append(f'{interjector} jumped in: "{interjector_preview}"')
    body_parts.append("Decision ([drop] to politely yield, or [hold]):")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(body_parts)},
    ]
