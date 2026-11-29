"""Dedicated Director (Conductor) model with 5-turn lookahead generation and live playback.

Architecture:
- A background **Producer** plans up to ``MAX_LOOKAHEAD_BEATS`` (5) beats ahead of
  the currently vocalizing voice using a **speculative transcript**, rendering
  performer LLM streams + Piper/RubberBand WAVs into memory ahead of time so
  multi-turn banter and multi-verse songs play with zero dead air.
- A foreground **Playback Consumer** pulls ready/streaming beats one by one, emits
  terminal text + ``stage.html`` lip-sync cues strictly at playback time, sample-locks
  3-part ``[sing]`` bars onto ``VoiceMixer``, and commits **only actually heard**
  words to ``chunks`` (discarding unplayed lookahead beats cleanly on user barge-in).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from threading import Event
from typing import TYPE_CHECKING, Literal

from voice_llm.channels import (
    _render_take_aligned,
    _schedule_stage_cue,
    _stage_add_note,
    _stage_reset_head,
    _stage_set_huddling,
    segments_to_markup,
)
from voice_llm.chunker import Segment
from voice_llm.markup import NOTE_RE, parse_rap, parse_sing
from voice_llm.sing import (
    BEAT_SECONDS,
    RAP_BEAT_SECONDS,
    SAMPLE_RATE,
    MouthPlan,
    Take,
    VoiceMixer,
    note_hz,
    pitch_ratio,
    play_wav,
    synthesize_take,
    wav_seconds,
)
from voice_llm.motions import MotionCue, schedule_stage_motion
from voice_llm.places import STUDIO_PLACE, PlaceCue, schedule_stage_place
from voice_llm.props import (
    PropMove,
    apply_prop,
    empty_wardrobe,
    format_wardrobe,
    schedule_stage_prop,
)
from voice_llm.session import FirstTokenTimeout
from voice_llm.stage_log import PublicEntry, StageLog
from voice_llm.transport import (
    DEFAULT_BEATS_PER_BAR,
    ClipMeta,
    SongTransport,
    build_clip_meta,
    truncate_played_clips,
)

if TYPE_CHECKING:
    from voice_llm.chorus import Agent
    from voice_llm.faces import FaceStage
    from voice_llm.session import Session

_FALLBACK_CUE_LIMIT = 160
_EMPTY_BEAT_BACKOFF_SEC = 1.0

log = logging.getLogger("voice_llm")

Writer = Callable[[str], None]
Synthesize = Callable[[Take, str], bytes]
Play = Callable[[bytes], None]

DirectorAction = Literal["speak", "interject", "sing", "yield"]

MAX_LOOKAHEAD_BEATS = 5
SONG_RENDEZVOUS_TIMEOUT_SEC = 3.5
SONG_GATE_LEAD_SEC = 0.05
INTERJECT_MIN_HEARD_SEC = 0.35

_DEFAULT_SONG_LANES: tuple[str, ...] = (
    "lead melody (A3–E4)",
    "upper thirds harmony (C4–F4)",
    "low harmony / bass (F3–C4)",
)

# Allows optional whitespace before parentheses so "Prilo (1)" and "Deck(1)" both parse cleanly.
_SHEET_TOKEN_RE = re.compile(r"([^\s()]+)\s*\(([^()]*)\)")
_JSON_OBJ_RE = re.compile(r"\{[\s\S]*\}")

_CONTINUATION_PHRASES: tuple[str, ...] = (
    "from the top",
    "run it again",
    "one more time",
    "once more",
    "from my bar",
    "pick it up",
    "carry it",
    "next verse",
    "next bar",
    "count us in",
    "let's run it",
    "here we go",
    "encore",
)

_FAREWELL_PHRASES: tuple[str, ...] = (
    "goodnight",
    "good night",
    "goodbye",
    "bye everyone",
    "see you next time",
    "lights out",
)


@dataclass(frozen=True)
class DirectorPlan:
    action: DirectorAction
    speaker: str = ""
    interjector: str = ""
    after_words: int = 5
    cue: str = ""
    title: str = ""
    key: str = "C major"
    bars: tuple[str, ...] = ()
    roles: dict[str, str] = field(default_factory=dict)
    # True when the director model never answered and this beat is rotation.
    fallback: bool = False


def _extract_beat_value(inside: str) -> float:
    """Extract beat count from ``"1"``, ``"G4,1"``, ``"R,2"``, or range ``"1-2"``."""
    parts = [p.strip() for p in inside.split(",") if p.strip()]
    for candidate in reversed(parts):
        try:
            val = float(candidate)
            if val > 0:
                return val
        except ValueError:
            if "-" in candidate:
                sub_parts = [s.strip() for s in candidate.split("-") if s.strip()]
                for sub in reversed(sub_parts):
                    try:
                        val = float(sub)
                        if val > 0:
                            return val
                    except ValueError:
                        continue
    return 1.0


def parse_lead_sheet_bar(
    bar_text: str,
    *,
    beats_per_bar: float = DEFAULT_BEATS_PER_BAR,
) -> list[tuple[str, float]]:
    """Parse ``"Deck(1) the(1) halls(1) with(1)"`` or ``"Prilo (1)"`` into ``[(word, beats), ...]``."""
    cleaned = " ".join(bar_text.strip().split())
    if not cleaned:
        return [("_", beats_per_bar)]

    matches = list(_SHEET_TOKEN_RE.finditer(cleaned))
    if matches:
        tokens: list[tuple[str, float]] = []
        for match in matches:
            raw_word = match.group(1).strip().strip(",.;:!?\"'") or "_"
            inside = match.group(2).strip()
            beats = _extract_beat_value(inside)
            is_rest = raw_word.lower() in {"_", "-", "rest", "r"}
            tokens.append(("_" if is_rest else raw_word, beats))
        if tokens:
            return _fit_bar_beats(tokens, beats_per_bar)

    # Fallback when Director wrote plain lyrics without (beats): distribute evenly across 4 beats
    words = [w.strip(",.;:!?\"'") for w in cleaned.split()]
    words = [w for w in words if w]
    if not words:
        return [("_", beats_per_bar)]
    n = len(words)
    if n == 1:
        return [(words[0], beats_per_bar)]
    if n == 2:
        return [(words[0], beats_per_bar / 2.0), (words[1], beats_per_bar / 2.0)]
    if n == 3:
        unit = beats_per_bar / 4.0
        return [(words[0], unit), (words[1], unit), (words[2], unit * 2.0)]
    step = round(beats_per_bar / n, 3)
    out = [(w, step) for w in words[:-1]]
    rem = max(0.25, round(beats_per_bar - step * (n - 1), 3))
    out.append((words[-1], rem))
    return out


def _fit_bar_beats(
    tokens: list[tuple[str, float]],
    beats_per_bar: float,
) -> list[tuple[str, float]]:
    total = sum(b for _w, b in tokens)
    if total <= 0:
        return [("_", beats_per_bar)]
    if abs(total - beats_per_bar) <= 1e-3:
        return tokens
    if total < beats_per_bar:
        pad = round(beats_per_bar - total, 4)
        return [*tokens, ("_", pad)]
    fitted: list[tuple[str, float]] = []
    used = 0.0
    for word, beats in tokens:
        avail = round(beats_per_bar - used, 4)
        if avail <= 1e-4:
            break
        take_b = min(beats, avail)
        fitted.append((word, take_b))
        used += take_b
    return fitted


def format_bar_template(tokens: Sequence[tuple[str, float]]) -> str:
    parts: list[str] = []
    for word, beats in tokens:
        b_str = f"{beats:g}"
        if word == "_":
            parts.append(f"_(R,{b_str})")
        else:
            parts.append(f"{word}(Note,{b_str})")
    return " ".join(parts)


def align_sung_bar_to_template(
    parsed: list[tuple[str, str, float]],
    template: Sequence[tuple[str, float]] | None,
    *,
    beats_per_bar: float = DEFAULT_BEATS_PER_BAR,
) -> list[tuple[str, str, float]]:
    """Keep singer's chosen pitches while snapping durations to the shared bar beat grid."""
    if not parsed:
        return [("_", "R", beats_per_bar)]

    aligned = list(parsed)
    if template and len(aligned) == len(template):
        snapped: list[tuple[str, str, float]] = []
        for (syllable, note, _b), (tmpl_word, tmpl_beats) in zip(aligned, template, strict=True):
            if tmpl_word == "_" or note == "R":
                snapped.append(("_", "R", tmpl_beats))
            else:
                snapped.append((syllable, note, tmpl_beats))
        aligned = snapped

    total = sum(b for _s, _n, b in aligned if b > 0)
    if total < beats_per_bar - 1e-3:
        aligned.append(("_", "R", round(beats_per_bar - total, 4)))
    elif total > beats_per_bar + 1e-3:
        trimmed: list[tuple[str, str, float]] = []
        used = 0.0
        for syllable, note, beats in aligned:
            avail = round(beats_per_bar - used, 4)
            if avail <= 1e-4:
                break
            b = min(beats, avail)
            trimmed.append((syllable, note, b))
            used += b
        aligned = trimmed
    return aligned


def _resolve_name(raw: object, names: Sequence[str]) -> str | None:
    if not isinstance(raw, str):
        return None
    target = raw.strip().casefold()
    for name in names:
        if name.casefold() == target:
            return name
    return None


def has_continuation_cue(recent_public: Sequence[PublicEntry]) -> bool:
    """Return True if the latest performer line explicitly cues another bar, verse, or take."""
    for entry in reversed(recent_public[-2:]):
        if entry.speaker in {"You", "Topic"}:
            break
        lowered = entry.text.lower()
        if any(phrase in lowered for phrase in _CONTINUATION_PHRASES):
            return True
    return False


def is_yield_permitted(
    recent_public: Sequence[PublicEntry],
    names: Sequence[str],
    *,
    can_yield: bool,
    beats_since_user: int,
) -> bool:
    """Allow ``yield`` only on genuine farewells, direct user questions, or after a full arc."""
    if not can_yield or beats_since_user < 1:
        return False
    if has_continuation_cue(recent_public):
        return False

    last_agent: PublicEntry | None = None
    for entry in reversed(recent_public):
        if entry.speaker in names:
            last_agent = entry
            break
    if last_agent is not None:
        lowered = last_agent.text.lower()
        if any(phrase in lowered for phrase in _FAREWELL_PHRASES):
            return True
        # Direct clarifying question to the user (not addressed to another singer)
        if "?" in lowered and beats_since_user <= 2 and "[sing" not in lowered:
            other_names = [n.lower() for n in names if n != last_agent.speaker]
            if not any(other in lowered for other in other_names):
                return True

    return beats_since_user >= 6


def _bars_have_short_notes(bars: Sequence[str], *, min_choir_beats: float = 1.0) -> bool:
    """Return True if any non-rest lyric token in ``bars`` is shorter than ``min_choir_beats``."""
    for bar in bars:
        for word, beats in parse_lead_sheet_bar(bar):
            if word != "_" and beats < min_choir_beats - 1e-3:
                return True
    return False


def _narrow_to_solo_role(roles: dict[str, str], fallback_speaker: str) -> dict[str, str]:
    """Keep only one soloist when short notes (<1 beat) were scheduled for multiple singers."""
    if len(roles) <= 1:
        return roles
    for name, role in roles.items():
        if "solo" in role.lower():
            return {name: role}
    for name, role in roles.items():
        low = role.lower()
        if "lead" in low or "melody" in low:
            return {name: role}
    if fallback_speaker in roles:
        return {fallback_speaker: "solo melody (C4–G4)"}
    first_name = next(iter(roles))
    return {first_name: roles[first_name]}


def parse_director_plan(
    raw: str,
    names: Sequence[str],
    *,
    fallback_speaker: str,
    can_yield: bool = False,
    beats_since_user: int = 0,
    recent_public: Sequence[PublicEntry] = (),
) -> DirectorPlan:
    """Parse Director JSON output with resilient fallbacks and anti-stall guards."""
    roster = list(names)
    default_speaker = (
        fallback_speaker if fallback_speaker in roster else (roster[0] if roster else "")
    )
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

    data: dict | None = None
    if cleaned:
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                data = parsed
        except json.JSONDecodeError:
            match = _JSON_OBJ_RE.search(cleaned)
            if match:
                snippet = re.sub(r",\s*([}\]])", r"\1", match.group(0))
                try:
                    parsed = json.loads(snippet)
                    if isinstance(parsed, dict):
                        data = parsed
                except json.JSONDecodeError:
                    pass

    if data is None:
        return DirectorPlan(action="speak", speaker=default_speaker)

    raw_action = str(data.get("action") or data.get("mode") or "speak").strip().lower()
    cue = str(data.get("cue") or data.get("reason") or "").strip()

    if raw_action in {"yield", "wait", "stop", "yield_to_user", "pause"}:
        if is_yield_permitted(
            recent_public,
            roster,
            can_yield=can_yield,
            beats_since_user=beats_since_user,
        ):
            return DirectorPlan(action="yield", cue=cue or "waiting for you")
        return DirectorPlan(action="speak", speaker=default_speaker, cue="keep momentum going")

    if raw_action == "sing":
        key = str(data.get("key") or "C major").strip()
        title = str(data.get("title") or "").strip()
        raw_bars = data.get("bars")
        bars: list[str] = []
        if isinstance(raw_bars, list):
            bars = [str(item).strip() for item in raw_bars if str(item).strip()]
        elif isinstance(raw_bars, str) and raw_bars.strip():
            bars = [part.strip() for part in raw_bars.split("|") if part.strip()]
        if not bars:
            bars = ["La(1) la(1) la(2)"]

        raw_roles = data.get("roles")
        roles: dict[str, str] = {}
        if isinstance(raw_roles, dict):
            for k, v in raw_roles.items():
                resolved = _resolve_name(k, roster)
                if resolved is not None and isinstance(v, str) and v.strip():
                    role_txt = v.strip()
                    if role_txt.lower() not in {"off", "idle", "none", "silent"}:
                        roles[resolved] = role_txt
        if not roles:
            for idx, name in enumerate(roster):
                roles[name] = _DEFAULT_SONG_LANES[idx % len(_DEFAULT_SONG_LANES)]
        capped_bars = tuple(bars[:8])
        if len(roles) > 1 and _bars_have_short_notes(capped_bars):
            roles = _narrow_to_solo_role(roles, default_speaker)
        return DirectorPlan(
            action="sing",
            key=key,
            title=title,
            bars=capped_bars,
            roles=roles,
            cue=cue,
        )

    if raw_action == "interject" and len(roster) >= 2:
        speaker = _resolve_name(data.get("speaker"), roster) or default_speaker
        interjector = _resolve_name(data.get("interjector"), roster)
        if interjector is None or interjector == speaker:
            interjector = next((n for n in roster if n != speaker), "")
        raw_after = data.get("after_words", 5)
        try:
            after_words = max(2, min(14, int(raw_after)))
        except (TypeError, ValueError):
            after_words = 5
        if interjector and interjector != speaker:
            return DirectorPlan(
                action="interject",
                speaker=speaker,
                interjector=interjector,
                after_words=after_words,
                cue=cue,
            )

    speaker = _resolve_name(data.get("speaker"), roster) or default_speaker
    return DirectorPlan(action="speak", speaker=speaker, cue=cue)


def director_messages(
    names: Sequence[str],
    recent_public: Sequence[PublicEntry],
    *,
    addressed_speaker: str | None = None,
    last_speaker: str | None = None,
    beats_since_user: int = 0,
    can_yield: bool = False,
    wardrobe: str = "",
) -> list[dict[str, str]]:
    """Build compact messages for the fast backstage Director model."""
    roster = ", ".join(names)
    allow_yield_now = is_yield_permitted(
        recent_public,
        names,
        can_yield=can_yield,
        beats_since_user=beats_since_user,
    )
    yield_rule = (
        '- "yield" (RARE—do NOT pause early!): {"action":"yield","cue":"short reason"} — ONLY use '
        "if a singer just asked the user a direct question that cannot proceed without the user's "
        "answer, OR if the entire show/farewell has completely wrapped up. NEVER yield after a "
        "song intro, mid-song, or when a singer says 'from the top' / 'run it again'!\n"
        if allow_yield_now
        else ""
    )
    system = (
        f"You are the backstage Director for a live female vocal trio ({roster}). "
        "Keep the flow lively, continuous, and free of awkward pauses! "
        "Never ask the girls to rap (they do not rap—use witty spoken banter or melodic singing for roasts and hype). "
        "Never cue a crafted prop. Hats and glasses already in storage can be [move]d. "
        "A [craft] is allowed only when the user explicitly asked for a new prop. "
        "Output ONLY a single compact JSON object choosing the next beat—no prose, no markdown.\n"
        "Actions:\n"
        '- "speak" (default for conversation, jokes & roasts): {"action":"speak","speaker":"NAME","cue":"brief 3-8 word stage direction"}. '
        "Only ONE person speaks; never write their dialogue. Rotate naturally or pick whoever was addressed.\n"
        '- "interject" (occasional—when cutting someone off mid-sentence is funny or urgent): '
        '{"action":"interject","speaker":"NAME1","interjector":"NAME2","after_words":5,"cue":"why NAME2 cuts in"}. '
        "NAME1 will automatically yield politely when NAME2 jumps in.\n"
        '- "sing" (for songs, carols, verses & hooks — write 2–4 bars per beat; chain multiple `sing` beats for full songs!): '
        "Format every word strictly as `word(beats)` with NO space before `(` and `_(R,beats)` for rests so each bar totals 4 beats in one shared warm chest key (prefer `F major` or `G major` so all parts sit in `F3`–`F4` and never screech into `G4`–`B4`). "
        "Keep real song rhythms natural (`1` beat on normal words and `1.5`–`2` beats only on phrase endings—do NOT stretch multi-syllable words to 2–4 beats!):\n"
        "  1) SOLO VERSE (1 singer in `roles`, others `\"off\"` — preferred for verses or any fast `0.5`-beat words): "
        '{"action":"sing","title":"Twinkle","key":"F major","bars":["Twinkle(1) twinkle(1) little(1) star(1)","How(1) I(1) wonder(2)"],'
        '"roles":{"Ada":"solo melody F3-D4","Bea":"off","Cal":"off"}}.\n'
        "  2) CHOIR HOOK (2–3 singers in `roles` — for choruses & endings, using `1`-beat words and `2`-beat phrase endings, never `0.5` beats): "
        '{"action":"sing","title":"Song","key":"F major","bars":["word(1) word(1) word(2)","word(1) word(1) word(2)"],'
        '"roles":{"Ada":"lead melody A3-E4","Bea":"upper thirds C4-F4","Cal":"low harmony F3-C4"}}.\n'
        "  Alternate 2–4 bar SOLO verses (rotating Ada, Bea, Cal) with 2–4 bar CHOIR hooks; if the user asks for one voice at a time, keep `roles` to 1 singer! "
        "If a singer just asked to run it again or sing the next verse, immediately schedule the `sing` beat!\n"
        + yield_rule
    )

    conv = "\n".join(f"{e.speaker}: {e.text}" for e in recent_public[-10:]) or "(empty)"
    hints = [f"Turns since user spoke: {beats_since_user}"]
    if last_speaker:
        hints.append(f"Last speaker: {last_speaker}")
    if addressed_speaker and beats_since_user == 0:
        hints.append(f"User directly addressed: {addressed_speaker} (prefer waking {addressed_speaker})")
    if wardrobe:
        hints.append(
            "Singers may [move] props already in the wardrobe or storage, and [travel] the backdrop. "
            "Do not cue a new [craft] unless the user's own words asked for a new prop."
        )

    user = f"[Conversation]\n{conv}\n\n"
    if wardrobe:
        user += f"[Wardrobe]\n{wardrobe}\n\n"
    user += " | ".join(hints) + "\nNext beat JSON:"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def performer_speak_messages(
    system: str,
    name: str,
    recent_public: Sequence[PublicEntry],
    *,
    cue: str = "",
    wardrobe: str = "",
) -> list[dict[str, str]]:
    sections: list[str] = []
    if recent_public:
        sections.append("[Conversation]\n" + "\n".join(f"{e.speaker}: {e.text}" for e in recent_public))
    if wardrobe:
        sections.append("[Wardrobe]\n" + wardrobe)
    direction = f" ({cue})" if cue else ""
    sections.append(
        f"Your turn on mic, {name}{direction}. Reply naturally in 1–2 short spoken sentences (do not rap). "
        "Do not [craft] a new prop unless the user explicitly asked for one. A stage cue is not a request to craft."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def performer_interject_messages(
    system: str,
    interjector: str,
    recent_public: Sequence[PublicEntry],
    *,
    victim: str,
    victim_opening: str,
    cue: str = "",
    wardrobe: str = "",
) -> list[dict[str, str]]:
    sections: list[str] = []
    if recent_public:
        sections.append("[Conversation]\n" + "\n".join(f"{e.speaker}: {e.text}" for e in recent_public))
    if wardrobe:
        sections.append("[Wardrobe]\n" + wardrobe)
    reason = f" Direction: {cue}." if cue else ""
    sections.append(
        f'{victim} is mid-sentence saying: "{victim_opening}"\n'
        f"Cut in right now as {interjector} with one punchy, natural interjection (1 short sentence).{reason} "
        "Do not [craft] a new prop unless the user explicitly asked for one. A stage cue is not a request to craft."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def performer_sing_messages(
    system: str,
    name: str,
    recent_public: Sequence[PublicEntry],
    *,
    title: str,
    key: str,
    bar_templates: Sequence[Sequence[tuple[str, float]]],
    role: str,
    ensemble: bool = True,
) -> list[dict[str, str]]:
    sections: list[str] = []
    if recent_public:
        sections.append("[Conversation]\n" + "\n".join(f"{e.speaker}: {e.text}" for e in recent_public[-6:]))
    kind_label = "Ensemble choir song" if ensemble else "Solo vocal verse"
    header = f"{kind_label}{f' ({title})' if title else ''} in {key} — your part: {role}."
    template_lines = [
        f"  [sing bar={idx}] {format_bar_template(bar)} [/sing]"
        for idx, bar in enumerate(bar_templates, start=1)
    ]
    lock_rule = (
        "Keep the EXACT words, bar numbers, and beat numbers so all voices lock together in smooth sustained harmony. "
        if ensemble
        else "Keep the EXACT words, bar numbers, and beat numbers with smooth, expressive stepwise phrasing. "
    )
    instructions = (
        f"{header}\n"
        "Replace every `Note` in the lead sheet below with smooth, warm chest-register note names "
        f"(within F3–F4, such as G3, A3, Bb3, C4, D4, E4, F4—never high shrill G4–B4) fitting {key} and your role ({role}); avoid wide pitch jumps. "
        + lock_rule
        + "Output ONLY the `[sing bar=N]...[/sing]` blocks (optional `[emotion=...]` first, no spoken text):\n"
        + "\n".join(template_lines)
    )
    sections.append(instructions)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def format_director_summary(plan: DirectorPlan) -> tuple[str, str]:
    """Return ``(target_label, summary_text)`` for terminal and stage display."""
    if plan.action == "speak":
        detail = f"speak — {plan.cue}" if plan.cue else "speak"
        return plan.speaker, detail
    if plan.action == "interject":
        detail = f"interject over {plan.speaker}" + (f" — {plan.cue}" if plan.cue else "")
        return f"{plan.speaker}->{plan.interjector}", detail
    if plan.action == "sing":
        targets = ",".join(plan.roles.keys()) or "all"
        bar_preview = " | ".join(plan.bars[:2])
        if len(plan.bars) > 2:
            bar_preview += " | …"
        title_part = f'"{plan.title}" ' if plan.title else ""
        return targets, f"sing {title_part}({plan.key}, {len(plan.bars)} bars): {bar_preview}"
    return "all", f"pause — {plan.cue or 'waiting for you'}"


@dataclass
class _SynthItem:
    take: Take | None = None
    emotion: str | None = None
    display_text: str = ""
    segment: Segment | None = None
    note_token: str | None = None
    bar: int | None = None
    prop: PropMove | None = None
    motion: MotionCue | None = None
    place: PlaceCue | None = None


@dataclass
class _ReadyClip:
    wav: bytes = b""
    cue: MouthPlan | None = None
    meta: ClipMeta | None = None
    display_text: str = ""
    segment: Segment | None = None
    bar: int | None = None
    prop: PropMove | None = None
    motion: MotionCue | None = None
    place: PlaceCue | None = None


@dataclass
class _QueuedBeat:
    """One pre-planned (or actively streaming) beat passed from Producer to Consumer."""

    plan: DirectorPlan
    # speak
    clip_q: asyncio.Queue[_ReadyClip | None] = field(default_factory=asyncio.Queue)
    # interject
    victim_q: asyncio.Queue[_ReadyClip | None] = field(default_factory=asyncio.Queue)
    jumper_q: asyncio.Queue[_ReadyClip | None] = field(default_factory=asyncio.Queue)
    victim_dropped: bool = False
    # sing
    active_singers: list[str] = field(default_factory=list)
    bar_count: int = 1
    first_ready_events: dict[str, asyncio.Event] = field(default_factory=dict)
    singer_queues: dict[str, asyncio.Queue[_ReadyClip | None]] = field(default_factory=dict)


def _speculative_interject_cutoff(
    metas: Sequence[ClipMeta],
    *,
    after_words: int,
) -> str:
    """Estimate what words of ``victim`` play before ``interjector`` cuts in."""
    if not metas:
        return ""
    total_dur = sum(m.duration for m in metas)
    # Walk word onset timestamps to find ~after_words target
    seen_words = 0
    target_sec = INTERJECT_MIN_HEARD_SEC
    elapsed = 0.0
    for meta in metas:
        for _w, onset in meta.word_starts:
            seen_words += 1
            if seen_words >= after_words:
                target_sec = max(INTERJECT_MIN_HEARD_SEC, elapsed + onset + 0.08)
                break
        if seen_words >= after_words:
            break
        elapsed += meta.duration

    if total_dur > INTERJECT_MIN_HEARD_SEC + 0.15:
        target_sec = min(target_sec, total_dur - 0.12)
    else:
        return " ".join(m.text for m in metas).strip()

    rem = target_sec
    timeline: list[tuple[ClipMeta, float | None]] = []
    for meta in metas:
        if rem >= meta.duration:
            timeline.append((meta, None))
            rem -= meta.duration
        elif rem > 0.0:
            timeline.append((meta, rem))
            rem = 0.0
        else:
            timeline.append((meta, 0.0))
    text, _cut = truncate_played_clips(timeline)
    return text


class _DirectedCoordinator:
    def __init__(
        self,
        agents: Sequence[Agent],
        director: Session,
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
        addressed_speaker: str | None,
        can_yield: bool,
        lookahead_beats: int = MAX_LOOKAHEAD_BEATS,
    ) -> None:
        self.agents = list(agents)
        self.by_name = {agent.name: agent for agent in self.agents}
        self.names = [agent.name for agent in self.agents]
        self.director = director
        self.log = StageLog(chunks, self.names)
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
        self.addressed_speaker = addressed_speaker
        self.can_yield = can_yield
        self.lookahead_beats = max(1, lookahead_beats)

        # Audible state (updated ONLY by Consumer as audio actually plays)
        self.spoken_local = 0
        self.last_printed_speaker: str | None = None

        # Speculative state (updated by Producer up to 5 beats ahead of playback)
        self.log.sync_from_chunks()
        self.spec_entries: list[PublicEntry] = list(self.log.public_entries)
        export = getattr(stage, "export_wardrobe", None)
        self.spec_wardrobe = export() if callable(export) else empty_wardrobe(self.names)
        current_place = getattr(stage, "current_place", None)
        self.spec_place = current_place() if callable(current_place) else STUDIO_PLACE
        self.spec_last_speaker: str | None = self._initial_last_speaker()
        self.spec_beats_since_user = 0
        self.planned_utterances = 0

        self.beat_queue: asyncio.Queue[_QueuedBeat | None] = asyncio.Queue()
        # 1 currently vocalizing beat + lookahead_beats (5) pre-generated ahead in RAM
        self._ahead_sem = asyncio.Semaphore(self.lookahead_beats + 1)
        self._director_lock = asyncio.Lock()
        self._agent_locks = {agent.name: asyncio.Lock() for agent in self.agents}

    def _initial_last_speaker(self) -> str | None:
        known = set(self.names)
        for speaker, _text in reversed(self.log.chunks):
            if speaker in known:
                return speaker
        return None

    def _planned_remaining(self) -> int | None:
        if self.max_utterances is None:
            return None
        return max(0, self.max_utterances - self.planned_utterances)

    def _planned_exhausted(self) -> bool:
        return self.max_utterances is not None and self.planned_utterances >= self.max_utterances

    def _record_audible_utterance(self, count: int = 1) -> None:
        self.spoken_local += count
        if self.spoken_counter is not None:
            self.spoken_counter[0] += count

    def _append_speculative(self, speaker: str, text: str, *, interrupted: bool = False) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        self.spec_entries.append(
            PublicEntry(speaker=speaker, text=cleaned, chunk_index=-1, interrupted=interrupted)
        )
        if len(self.spec_entries) > max(40, self.max_turns * 3):
            self.spec_entries = self.spec_entries[-max(40, self.max_turns * 3) :]

    def _wardrobe_text(self) -> str:
        wardrobe = format_wardrobe(self.spec_wardrobe, self.names)
        return f"{wardrobe} | place: {self.spec_place}"

    def _apply_spec_place(self, cue: PlaceCue | None) -> None:
        if cue is None:
            return
        self.spec_place = cue.place

    def _prop_tools(self) -> list[dict] | None:
        definitions = getattr(self.stage, "prop_tool_definitions", None)
        if not callable(definitions):
            return None
        tools = definitions()
        return list(tools) if tools else None

    def _apply_spec_prop(self, move: PropMove | None) -> None:
        if move is None:
            return
        try:
            self.spec_wardrobe = apply_prop(self.spec_wardrobe, move, self.names)
        except ValueError:
            return

    def _recent_speculative(self) -> list[PublicEntry]:
        non_empty = [e for e in self.spec_entries if e.text]
        return non_empty[-self.max_turns :] if self.max_turns > 0 else []

    async def _wait_unmuted(self) -> None:
        while self.unmuted is not None and not self.unmuted.is_set():
            await self.unmuted.wait()

    def _latest_user_cue(self) -> str:
        """Stage direction for a rotation beat: the latest thing the user said."""
        for entry in reversed(self.spec_entries):
            if entry.speaker in self.by_name:
                continue
            text = " ".join(entry.text.split())
            if not text:
                continue
            if len(text) > _FALLBACK_CUE_LIMIT:
                text = text[: _FALLBACK_CUE_LIMIT - 3].rstrip() + "..."
            return text
        return "keep the show going"

    def _rotation_plan(self, speaker: str) -> DirectorPlan:
        return DirectorPlan(
            action="speak",
            speaker=speaker,
            cue=self._latest_user_cue(),
            fallback=True,
        )

    def _next_spec_speaker(self) -> str:
        if self.spec_beats_since_user == 0 and self.addressed_speaker in self.by_name:
            return self.addressed_speaker
        if self.spec_last_speaker in self.by_name:
            idx = self.names.index(self.spec_last_speaker)
            return self.names[(idx + 1) % len(self.names)]
        return self.names[0]

    def _emit_director_note(self, plan: DirectorPlan) -> None:
        if not self.show_notes:
            return
        target, summary = format_director_summary(plan)
        self.last_printed_speaker = None
        self.write(f"  [director -> {target}] {summary}\n")
        _stage_add_note(self.stage, "director", target, summary)

    def _print_vocal(self, speaker: str, text: str) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        if self.last_printed_speaker != speaker:
            self.write(f"\n{speaker}> {cleaned} ")
            self.last_printed_speaker = speaker
        else:
            self.write(f"{cleaned} ")

    async def _ask_director(self) -> DirectorPlan:
        recent_snapshot = self._recent_speculative()
        fallback = self._next_spec_speaker()
        msgs = director_messages(
            self.names,
            recent_snapshot,
            addressed_speaker=self.addressed_speaker if self.spec_beats_since_user == 0 else None,
            last_speaker=self.spec_last_speaker,
            beats_since_user=self.spec_beats_since_user,
            can_yield=self.can_yield,
            wardrobe=self._wardrobe_text(),
        )
        try:
            async with self._director_lock:
                raw = await self.director.complete_text(msgs)
        except asyncio.CancelledError:
            raise
        except FirstTokenTimeout:
            log.warning("director timed out before first token; rotating")
            return self._rotation_plan(fallback)
        except Exception:
            log.warning("director call failed; falling back to rotation", exc_info=True)
            return self._rotation_plan(fallback)

        return parse_director_plan(
            raw,
            self.names,
            fallback_speaker=fallback,
            can_yield=self.can_yield,
            beats_since_user=self.spec_beats_since_user,
            recent_public=recent_snapshot,
        )

    @staticmethod
    def _speech_or_rap_items(segment: Segment) -> list[_SynthItem]:
        if segment.kind == "sing":
            parsed = parse_sing(segment.text)
            out: list[_SynthItem] = []
            for idx, (syllable, note, beats) in enumerate(parsed):
                if beats <= 0:
                    continue
                sec = beats * BEAT_SECONDS
                tok = f"_(R,{beats:g})" if note == "R" else f"{syllable}({note},{beats:g})"
                take = (
                    Take("_", None, sec, style="rest", ensemble=True)
                    if note == "R"
                    else Take(syllable, pitch_ratio(note_hz(note)), sec, style="sing", ensemble=True)
                )
                out.append(
                    _SynthItem(
                        take=take,
                        emotion=segment.emotion,
                        display_text=tok,
                        segment=segment if idx == 0 else None,
                        note_token=tok,
                    )
                )
            return out
        if segment.kind == "rap":
            bars = parse_rap(segment.text)
            return [
                _SynthItem(
                    take=Take(
                        bar_text,
                        None,
                        beats * RAP_BEAT_SECONDS if beats is not None else None,
                        style="rap",
                    ),
                    emotion=segment.emotion,
                    display_text=bar_text,
                    segment=segment if idx == 0 else None,
                )
                for idx, (bar_text, beats) in enumerate(bars)
            ]
        text = segment.text.strip()
        if not text:
            return []
        return [
            _SynthItem(
                take=Take(text, None, None, style="speech"),
                emotion=segment.emotion,
                display_text=text,
                segment=segment,
            )
        ]

    # ------------------------------------------------------------------
    # Background Producer (runs up to MAX_LOOKAHEAD_BEATS ahead in RAM)
    # ------------------------------------------------------------------

    async def _produce_speak(self, beat: _QueuedBeat) -> bool:
        agent = self.by_name[beat.plan.speaker]
        work_q: asyncio.Queue[_SynthItem | None] = asyncio.Queue()
        segments: list[Segment] = []

        async def synth_worker() -> None:
            try:
                while True:
                    item = await work_q.get()
                    if item is None:
                        return
                    if item.prop is not None:
                        await beat.clip_q.put(
                            _ReadyClip(prop=item.prop, display_text=item.display_text, segment=item.segment)
                        )
                        continue
                    if item.motion is not None:
                        await beat.clip_q.put(
                            _ReadyClip(motion=item.motion, display_text=item.display_text, segment=item.segment)
                        )
                        continue
                    if item.place is not None:
                        await beat.clip_q.put(
                            _ReadyClip(place=item.place, display_text=item.display_text, segment=item.segment)
                        )
                        continue
                    if item.take is None:
                        continue
                    wav, spans = await asyncio.to_thread(
                        _render_take_aligned, self.synthesize, item.take, agent.voice
                    )
                    dur = wav_seconds(wav)
                    meta = build_clip_meta(item.take, dur, spans, note_token=item.note_token)
                    cue = MouthPlan(item.emotion, item.take.pitch, tuple(spans), meta.word_starts)
                    await beat.clip_q.put(
                        _ReadyClip(
                            wav=wav,
                            cue=cue,
                            meta=meta,
                            display_text=item.display_text,
                            segment=item.segment,
                        )
                    )
            finally:
                await beat.clip_q.put(None)

        synth_task = asyncio.create_task(synth_worker())
        try:
            async with self._agent_locks[agent.name]:
                msgs = performer_speak_messages(
                    agent.system_prompt,
                    agent.name,
                    self._recent_speculative(),
                    cue=beat.plan.cue,
                    wardrobe=self._wardrobe_text(),
                )
                turn = agent.session.start_messages(msgs, tools=self._prop_tools())
                async for seg in agent.session.iter_segments(turn):
                    if seg.kind in ("note", "control"):
                        continue
                    if seg.kind == "prop":
                        segments.append(seg)
                        self._apply_spec_prop(seg.prop)
                        if seg.prop is not None:
                            work_q.put_nowait(
                                _SynthItem(prop=seg.prop, display_text=seg.text, segment=seg)
                            )
                        continue
                    if seg.kind == "motion":
                        segments.append(seg)
                        if seg.motion is not None:
                            work_q.put_nowait(
                                _SynthItem(motion=seg.motion, display_text=seg.text, segment=seg)
                            )
                        continue
                    if seg.kind == "place":
                        segments.append(seg)
                        self._apply_spec_place(seg.place)
                        if seg.place is not None:
                            work_q.put_nowait(
                                _SynthItem(place=seg.place, display_text=seg.text, segment=seg)
                            )
                        continue
                    segments.append(seg)
                    for item in self._speech_or_rap_items(seg):
                        work_q.put_nowait(item)
            work_q.put_nowait(None)
            await synth_task
        except asyncio.CancelledError:
            work_q.put_nowait(None)
            synth_task.cancel()
            await asyncio.gather(synth_task, return_exceptions=True)
            raise

        spec_text = segments_to_markup(segments)
        # An empty line still spends the turn, so the next miss rotates instead
        # of calling the same singer with a blank cue again.
        self.spec_last_speaker = agent.name
        self.spec_beats_since_user += 1
        if spec_text:
            self._append_speculative(agent.name, spec_text)
            self.planned_utterances += 1
        return bool(spec_text)

    async def _produce_interject(self, beat: _QueuedBeat) -> None:
        victim = self.by_name[beat.plan.speaker]
        jumper = self.by_name[beat.plan.interjector]
        snapshot = self._recent_speculative()

        victim_segments: list[Segment] = []
        victim_metas: list[ClipMeta] = []
        jumper_segments: list[Segment] = []
        first_clause_ev = asyncio.Event()
        v_work_q: asyncio.Queue[_SynthItem | None] = asyncio.Queue()

        async def v_synth() -> None:
            rendered_dur = 0.0
            try:
                while True:
                    item = await v_work_q.get()
                    if item is None:
                        return
                    if beat.victim_dropped:
                        continue
                    if item.prop is not None:
                        await beat.victim_q.put(
                            _ReadyClip(prop=item.prop, display_text=item.display_text, segment=item.segment)
                        )
                        continue
                    if item.motion is not None:
                        await beat.victim_q.put(
                            _ReadyClip(motion=item.motion, display_text=item.display_text, segment=item.segment)
                        )
                        continue
                    if item.place is not None:
                        await beat.victim_q.put(
                            _ReadyClip(place=item.place, display_text=item.display_text, segment=item.segment)
                        )
                        continue
                    if item.take is None:
                        continue
                    wav, spans = await asyncio.to_thread(
                        _render_take_aligned, self.synthesize, item.take, victim.voice
                    )
                    dur = wav_seconds(wav)
                    meta = build_clip_meta(item.take, dur, spans, note_token=item.note_token)
                    victim_metas.append(meta)
                    rendered_dur += dur
                    cue = MouthPlan(item.emotion, item.take.pitch, tuple(spans), meta.word_starts)
                    await beat.victim_q.put(
                        _ReadyClip(
                            wav=wav,
                            cue=cue,
                            meta=meta,
                            display_text=item.display_text,
                            segment=item.segment,
                        )
                    )
            finally:
                await beat.victim_q.put(None)

        async def produce_victim() -> None:
            try:
                async with self._agent_locks[victim.name]:
                    msgs = performer_speak_messages(
                        victim.system_prompt,
                        victim.name,
                        snapshot,
                        wardrobe=self._wardrobe_text(),
                    )
                    turn = victim.session.start_messages(msgs, tools=self._prop_tools())
                    async for seg in victim.session.iter_segments(turn):
                        if beat.victim_dropped:
                            victim.session.cancel()
                            break
                        if seg.kind in ("note", "control"):
                            continue
                        if seg.kind == "prop":
                            victim_segments.append(seg)
                            self._apply_spec_prop(seg.prop)
                            if seg.prop is not None:
                                v_work_q.put_nowait(
                                    _SynthItem(prop=seg.prop, display_text=seg.text, segment=seg)
                                )
                            first_clause_ev.set()
                            continue
                        if seg.kind == "motion":
                            victim_segments.append(seg)
                            if seg.motion is not None:
                                v_work_q.put_nowait(
                                    _SynthItem(motion=seg.motion, display_text=seg.text, segment=seg)
                                )
                            first_clause_ev.set()
                            continue
                        if seg.kind == "place":
                            victim_segments.append(seg)
                            self._apply_spec_place(seg.place)
                            if seg.place is not None:
                                v_work_q.put_nowait(
                                    _SynthItem(place=seg.place, display_text=seg.text, segment=seg)
                                )
                            first_clause_ev.set()
                            continue
                        victim_segments.append(seg)
                        for item in self._speech_or_rap_items(seg):
                            v_work_q.put_nowait(item)
                        first_clause_ev.set()
            finally:
                first_clause_ev.set()
                v_work_q.put_nowait(None)

        async def produce_jumper() -> None:
            await first_clause_ev.wait()
            opening = " ".join(s.text for s in victim_segments).strip() or "..."
            try:
                async with self._agent_locks[jumper.name]:
                    msgs = performer_interject_messages(
                        jumper.system_prompt,
                        jumper.name,
                        snapshot,
                        victim=victim.name,
                        victim_opening=opening,
                        cue=beat.plan.cue,
                        wardrobe=self._wardrobe_text(),
                    )
                    turn = jumper.session.start_messages(msgs, tools=self._prop_tools())
                    async for seg in jumper.session.iter_segments(turn):
                        if seg.kind in ("note", "control"):
                            continue
                        if seg.kind == "prop":
                            jumper_segments.append(seg)
                            self._apply_spec_prop(seg.prop)
                            if seg.prop is not None:
                                await beat.jumper_q.put(
                                    _ReadyClip(prop=seg.prop, display_text=seg.text, segment=seg)
                                )
                            continue
                        if seg.kind == "motion":
                            jumper_segments.append(seg)
                            if seg.motion is not None:
                                await beat.jumper_q.put(
                                    _ReadyClip(motion=seg.motion, display_text=seg.text, segment=seg)
                                )
                            continue
                        if seg.kind == "place":
                            jumper_segments.append(seg)
                            self._apply_spec_place(seg.place)
                            if seg.place is not None:
                                await beat.jumper_q.put(
                                    _ReadyClip(place=seg.place, display_text=seg.text, segment=seg)
                                )
                            continue
                        jumper_segments.append(seg)
                        for item in self._speech_or_rap_items(seg):
                            if item.take is None:
                                continue
                            wav, spans = await asyncio.to_thread(
                                _render_take_aligned, self.synthesize, item.take, jumper.voice
                            )
                            dur = wav_seconds(wav)
                            meta = build_clip_meta(item.take, dur, spans, note_token=item.note_token)
                            cue = MouthPlan(item.emotion, item.take.pitch, tuple(spans), meta.word_starts)
                            await beat.jumper_q.put(
                                _ReadyClip(
                                    wav=wav,
                                    cue=cue,
                                    meta=meta,
                                    display_text=item.display_text,
                                    segment=item.segment,
                                )
                            )
            finally:
                await beat.jumper_q.put(None)

        vs_task = asyncio.create_task(v_synth())
        pv_task = asyncio.create_task(produce_victim())
        pj_task = asyncio.create_task(produce_jumper())
        try:
            await asyncio.gather(pv_task, vs_task, pj_task)
        except asyncio.CancelledError:
            v_work_q.put_nowait(None)
            for t in (pv_task, vs_task, pj_task):
                if not t.done():
                    t.cancel()
            await asyncio.gather(pv_task, vs_task, pj_task, return_exceptions=True)
            raise

        spec_v = _speculative_interject_cutoff(
            victim_metas, after_words=beat.plan.after_words
        ) or segments_to_markup(victim_segments)
        spec_j = segments_to_markup(jumper_segments)
        if spec_v:
            self._append_speculative(victim.name, spec_v, interrupted=True)
            self.spec_last_speaker = victim.name
            self.planned_utterances += 1
        if spec_j:
            self._append_speculative(jumper.name, spec_j)
            self.spec_last_speaker = jumper.name
            self.planned_utterances += 1
        if spec_v or spec_j:
            self.spec_beats_since_user += 1

    async def _produce_sing(self, beat: _QueuedBeat) -> None:
        plan = beat.plan
        bar_templates = [parse_lead_sheet_bar(bar) for bar in plan.bars]
        snapshot = self._recent_speculative()
        spec_sung: dict[str, str] = {}
        is_ensemble = len(beat.active_singers) > 1

        async def produce_singer(name: str) -> None:
            agent = self.by_name[name]
            role = plan.roles.get(name, _DEFAULT_SONG_LANES[0])
            out_q = beat.singer_queues[name]
            first_ev = beat.first_ready_events[name]
            raw_sing_tokens: list[tuple[int, str]] = []
            bar_buckets: dict[int, list[tuple[str, str, float]]] = {}
            bar_emotions: dict[int, str | None] = {}
            next_auto_bar = 1
            singer_pitch_mul: float | None = None

            async def flush_bar(bar_idx: int) -> None:
                nonlocal singer_pitch_mul
                raw_notes = bar_buckets.pop(bar_idx, [])
                if not raw_notes:
                    return
                tmpl = (
                    bar_templates[bar_idx - 1]
                    if 1 <= bar_idx <= len(bar_templates)
                    else None
                )
                aligned = align_sung_bar_to_template(raw_notes, tmpl)
                if singer_pitch_mul is None:
                    pitched_hz = [
                        note_hz(note) for _syl, note, beats in aligned if beats > 0 and note != "R"
                    ]
                    if pitched_hz:
                        singer_pitch_mul = (
                            0.5
                            if max(pitched_hz) > 370.0 and min(pitched_hz) * 0.5 >= 110.0
                            else 1.0
                        )
                p_mul = singer_pitch_mul if singer_pitch_mul is not None else 1.0
                emotion = bar_emotions.get(bar_idx)
                cum_beats = 0.0
                cum_samples = 0
                planned_bar: list[tuple[Take, str]] = []
                for syllable, note, beats in aligned:
                    cum_beats += beats
                    target_samples = max(
                        cum_samples + 1,
                        int(round(cum_beats * BEAT_SECONDS * SAMPLE_RATE)),
                    )
                    exact_sec = (target_samples - cum_samples) / float(SAMPLE_RATE)
                    cum_samples = target_samples
                    b_str = f"{beats:g}"
                    if note == "R":
                        take = Take("_", None, exact_sec, style="rest", ensemble=is_ensemble)
                        tok = f"_(R,{b_str})"
                    else:
                        take = Take(
                            syllable,
                            pitch_ratio(note_hz(note) * p_mul),
                            exact_sec,
                            style="sing",
                            ensemble=is_ensemble,
                        )
                        tok = f"{syllable}({note},{b_str})"
                    planned_bar.append((take, tok))

                rendered_bar = await asyncio.gather(
                    *(
                        asyncio.to_thread(_render_take_aligned, self.synthesize, take, agent.voice)
                        for take, _tok in planned_bar
                    )
                )
                bar_token_strs: list[str] = []
                for (take, tok), (wav, spans) in zip(planned_bar, rendered_bar, strict=True):
                    bar_token_strs.append(tok)
                    dur = wav_seconds(wav)
                    meta = build_clip_meta(take, dur, spans, note_token=tok, bar=bar_idx)
                    cue = MouthPlan(emotion, take.pitch, tuple(spans), meta.word_starts)
                    await out_q.put(
                        _ReadyClip(
                            wav=wav,
                            cue=cue,
                            meta=meta,
                            display_text=tok,
                            bar=bar_idx,
                        )
                    )
                ready_bar_target = min(2, max(1, len(bar_templates))) if is_ensemble else 1
                if bar_idx >= ready_bar_target:
                    first_ev.set()
                raw_sing_tokens.append((bar_idx, " ".join(bar_token_strs)))

            try:
                async with self._agent_locks[name]:
                    msgs = performer_sing_messages(
                        agent.system_prompt,
                        name,
                        snapshot,
                        title=plan.title,
                        key=plan.key,
                        bar_templates=bar_templates,
                        role=role,
                        ensemble=is_ensemble,
                    )
                    turn = agent.session.start_messages(msgs)
                    current_bar: int | None = None
                    current_beats = 0.0
                    async for seg in agent.session.iter_segments(turn):
                        if seg.kind != "sing":
                            if seg.kind == "speech" and NOTE_RE.search(seg.text):
                                seg = Segment("sing", seg.text, seg.emotion)
                            else:
                                continue
                        target_bar = seg.bar if seg.bar is not None else (current_bar or next_auto_bar)
                        if current_bar is not None and target_bar != current_bar:
                            await flush_bar(current_bar)
                            current_beats = 0.0
                        current_bar = target_bar
                        next_auto_bar = max(next_auto_bar, current_bar + 1)
                        if seg.emotion and current_bar not in bar_emotions:
                            bar_emotions[current_bar] = seg.emotion
                        for item in parse_sing(seg.text):
                            bar_buckets.setdefault(current_bar, []).append(item)
                            current_beats += item[2]
                            if seg.bar is None and current_beats >= DEFAULT_BEATS_PER_BAR - 1e-3:
                                await flush_bar(current_bar)
                                current_bar += 1
                                next_auto_bar = max(next_auto_bar, current_bar + 1)
                                current_beats = 0.0

                    if current_bar is not None and bar_buckets.get(current_bar):
                        await flush_bar(current_bar)
            finally:
                first_ev.set()
                await out_q.put(None)

            if raw_sing_tokens:
                blocks = [f"[sing bar={b}]{txt}[/sing]" for b, txt in raw_sing_tokens]
                spec_sung[name] = " ".join(blocks)

        tasks = [asyncio.create_task(produce_singer(n)) for n in beat.active_singers]
        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        sang_any = False
        for name in beat.active_singers:
            markup = spec_sung.get(name)
            if markup:
                sang_any = True
                self._append_speculative(name, markup)
                self.spec_last_speaker = name
                self.planned_utterances += 1
        if sang_any:
            self.spec_beats_since_user += 1

    async def _producer_loop(self) -> None:
        try:
            while not self._planned_exhausted():
                await self._ahead_sem.acquire()
                if self._planned_exhausted():
                    self._ahead_sem.release()
                    break

                plan = await self._ask_director()

                if plan.action == "yield":
                    self.beat_queue.put_nowait(_QueuedBeat(plan=plan))
                    return

                rem = self._planned_remaining()
                if plan.action == "interject" and (rem is None or rem >= 2):
                    beat = _QueuedBeat(plan=plan)
                    self.beat_queue.put_nowait(beat)
                    await self._produce_interject(beat)
                elif plan.action == "sing":
                    active = [n for n in self.names if n in plan.roles] or list(self.names)
                    if rem is not None:
                        active = active[: max(1, rem)]
                    beat = _QueuedBeat(
                        plan=plan,
                        active_singers=active,
                        bar_count=max(1, len(plan.bars)),
                        first_ready_events={n: asyncio.Event() for n in active},
                        singer_queues={n: asyncio.Queue() for n in active},
                    )
                    self.beat_queue.put_nowait(beat)
                    await self._produce_sing(beat)
                else:
                    speak_plan = (
                        plan
                        if plan.action == "speak"
                        else DirectorPlan(
                            action="speak",
                            speaker=plan.speaker,
                            cue=plan.cue,
                            fallback=plan.fallback,
                        )
                    )
                    beat = _QueuedBeat(plan=speak_plan)
                    self.beat_queue.put_nowait(beat)
                    spoke = await self._produce_speak(beat)
                    if spoke:
                        continue
                    if speak_plan.fallback:
                        await self._ahead_sem.acquire()
                        self.beat_queue.put_nowait(
                            _QueuedBeat(
                                plan=DirectorPlan(action="yield", cue="director timed out")
                            )
                        )
                        return
                    await asyncio.sleep(_EMPTY_BEAT_BACKOFF_SEC)
        finally:
            self.beat_queue.put_nowait(None)

    # ------------------------------------------------------------------
    # Foreground Playback Consumer (plays audio & updates real chunks)
    # ------------------------------------------------------------------

    def _mixer_timeline_on_cancel(
        self,
        enqueued: Sequence[tuple[ClipMeta, int]],
    ) -> str:
        if not enqueued:
            return ""
        if self.mixer is None:
            return " ".join(meta.text for meta, _sf in enqueued).strip()
        now_frame = self.mixer.frame_clock
        sr = float(max(1, self.mixer.sample_rate))
        timeline: list[tuple[ClipMeta, float | None]] = []
        for meta, start_frame in enqueued:
            played_sec = max(0.0, (now_frame - start_frame) / sr)
            if played_sec >= meta.duration - 1e-3:
                timeline.append((meta, None))
            else:
                timeline.append((meta, played_sec))
        text, _cut = truncate_played_clips(timeline)
        return text

    async def _consume_speak(self, beat: _QueuedBeat) -> None:
        speaker = beat.plan.speaker
        played_segments: list[Segment] = []
        enqueued_frames: list[tuple[ClipMeta, int]] = []
        done_events: list[Event] = []
        committed = False

        try:
            while True:
                clip = await beat.clip_q.get()
                if clip is None:
                    break
                await self._wait_unmuted()
                if clip.prop is not None:
                    schedule_stage_prop(self.stage, self.mixer, speaker, clip.prop)
                    if clip.segment is not None:
                        played_segments.append(clip.segment)
                    self._print_vocal(speaker, f"({clip.display_text})")
                    continue
                if clip.motion is not None:
                    schedule_stage_motion(self.stage, self.mixer, speaker, clip.motion)
                    if clip.segment is not None:
                        played_segments.append(clip.segment)
                    self._print_vocal(speaker, f"({clip.display_text})")
                    continue
                if clip.place is not None:
                    schedule_stage_place(self.stage, self.mixer, speaker, clip.place)
                    if clip.segment is not None:
                        played_segments.append(clip.segment)
                    self._print_vocal(speaker, f"({clip.display_text})")
                    continue
                if clip.meta is None or clip.cue is None:
                    continue
                if clip.segment is not None:
                    played_segments.append(clip.segment)
                self._print_vocal(speaker, clip.display_text)
                _schedule_stage_cue(self.stage, self.mixer, speaker, clip.cue, clip.wav)
                if self.mixer is not None:
                    delay_sec = self.mixer.enqueue_delay_seconds(speaker)
                    start_f = self.mixer.frame_clock + int(round(delay_sec * self.mixer.sample_rate))
                    ev = self.mixer.enqueue_wav(speaker, clip.wav, meta=clip.meta)
                    enqueued_frames.append((clip.meta, start_f))
                    done_events.append(ev)
                else:
                    await asyncio.to_thread(self.play, clip.wav)
                    enqueued_frames.append((clip.meta, 0))

            for ev in done_events:
                while not ev.is_set():
                    await asyncio.to_thread(ev.wait, 0.08)

            if self.last_printed_speaker is not None:
                self.write("\n")
                self.last_printed_speaker = None

            final_text = segments_to_markup(played_segments)
            if final_text:
                self.log.add_public(speaker, final_text)
                committed = True
                self._record_audible_utterance(1)
        except asyncio.CancelledError:
            if not committed:
                partial = (
                    self._mixer_timeline_on_cancel(enqueued_frames)
                    if self.mixer is not None
                    else segments_to_markup(played_segments)
                )
                if partial:
                    self.log.add_public(speaker, partial, interrupted=True)
            raise

    async def _consume_interject(self, beat: _QueuedBeat) -> None:
        victim_name = beat.plan.speaker
        jumper_name = beat.plan.interjector

        victim_segments: list[Segment] = []
        jumper_segments: list[Segment] = []
        victim_enqueued: list[tuple[ClipMeta, Event, int]] = []
        jumper_enqueued: list[tuple[ClipMeta, int]] = []
        jumper_done: list[Event] = []
        victim_truncated: str | None = None
        victim_started_at: float | None = None
        committed = False

        async def play_victim() -> None:
            nonlocal victim_started_at
            while True:
                clip = await beat.victim_q.get()
                if clip is None:
                    break
                if beat.victim_dropped:
                    continue
                await self._wait_unmuted()
                if beat.victim_dropped:
                    continue
                if clip.prop is not None:
                    schedule_stage_prop(self.stage, self.mixer, victim_name, clip.prop)
                    if clip.segment is not None:
                        victim_segments.append(clip.segment)
                    self._print_vocal(victim_name, f"({clip.display_text})")
                    continue
                if clip.motion is not None:
                    schedule_stage_motion(self.stage, self.mixer, victim_name, clip.motion)
                    if clip.segment is not None:
                        victim_segments.append(clip.segment)
                    self._print_vocal(victim_name, f"({clip.display_text})")
                    continue
                if clip.place is not None:
                    schedule_stage_place(self.stage, self.mixer, victim_name, clip.place)
                    if clip.segment is not None:
                        victim_segments.append(clip.segment)
                    self._print_vocal(victim_name, f"({clip.display_text})")
                    continue
                if clip.meta is None or clip.cue is None:
                    continue
                if clip.segment is not None:
                    victim_segments.append(clip.segment)
                self._print_vocal(victim_name, clip.display_text)
                _schedule_stage_cue(self.stage, self.mixer, victim_name, clip.cue, clip.wav)
                if self.mixer is not None:
                    if victim_started_at is None:
                        victim_started_at = asyncio.get_running_loop().time()
                    delay_sec = self.mixer.enqueue_delay_seconds(victim_name)
                    start_f = self.mixer.frame_clock + int(round(delay_sec * self.mixer.sample_rate))
                    ev = self.mixer.enqueue_wav(victim_name, clip.wav, meta=clip.meta)
                    victim_enqueued.append((clip.meta, ev, start_f))
                else:
                    await asyncio.to_thread(self.play, clip.wav)
                    victim_enqueued.append((clip.meta, Event(), 0))
                    victim_enqueued[-1][1].set()

            for _meta, ev, _sf in victim_enqueued:
                if beat.victim_dropped:
                    break
                while not ev.is_set() and not beat.victim_dropped:
                    await asyncio.to_thread(ev.wait, 0.05)

        async def play_jumper() -> None:
            nonlocal victim_truncated
            first = True
            while True:
                clip = await beat.jumper_q.get()
                if clip is None:
                    break
                if first:
                    first = False
                    # Wait briefly until victim has actually started speaking on the mixer
                    for _ in range(30):
                        if victim_started_at is not None or self.mixer is None:
                            break
                        await asyncio.sleep(0.02)
                    if victim_started_at is not None:
                        elapsed = asyncio.get_running_loop().time() - victim_started_at
                        if elapsed < INTERJECT_MIN_HEARD_SEC:
                            await asyncio.sleep(INTERJECT_MIN_HEARD_SEC - elapsed)
                    await self._wait_unmuted()
                    if self.mixer is not None and self.mixer.queued_seconds(victim_name) > 0.10:
                        beat.victim_dropped = True
                        self.by_name[victim_name].session.cancel()
                        report = self.mixer.drop_channel(victim_name, fade_ms=35.0)
                        _stage_reset_head(self.stage, victim_name)
                        r_idx = 0
                        timeline: list[tuple[ClipMeta, float | None]] = []
                        for meta, done_ev, _sf in victim_enqueued:
                            if r_idx < len(report) and report[r_idx][0] is meta:
                                timeline.append((meta, report[r_idx][1]))
                                r_idx += 1
                            elif done_ev.is_set():
                                timeline.append((meta, None))
                            else:
                                timeline.append((meta, 0.0))
                        victim_truncated, _cut = truncate_played_clips(timeline)
                        self.last_printed_speaker = None
                        self.write(f"\n  [{victim_name} yielded politely]\n")
                await self._wait_unmuted()
                if clip.prop is not None:
                    schedule_stage_prop(self.stage, self.mixer, jumper_name, clip.prop)
                    if clip.segment is not None:
                        jumper_segments.append(clip.segment)
                    self._print_vocal(jumper_name, f"({clip.display_text})")
                    continue
                if clip.motion is not None:
                    schedule_stage_motion(self.stage, self.mixer, jumper_name, clip.motion)
                    if clip.segment is not None:
                        jumper_segments.append(clip.segment)
                    self._print_vocal(jumper_name, f"({clip.display_text})")
                    continue
                if clip.place is not None:
                    schedule_stage_place(self.stage, self.mixer, jumper_name, clip.place)
                    if clip.segment is not None:
                        jumper_segments.append(clip.segment)
                    self._print_vocal(jumper_name, f"({clip.display_text})")
                    continue
                if clip.meta is None or clip.cue is None:
                    continue
                if clip.segment is not None:
                    jumper_segments.append(clip.segment)
                self._print_vocal(jumper_name, clip.display_text)
                _schedule_stage_cue(self.stage, self.mixer, jumper_name, clip.cue, clip.wav)
                if self.mixer is not None:
                    delay_sec = self.mixer.enqueue_delay_seconds(jumper_name)
                    start_f = self.mixer.frame_clock + int(round(delay_sec * self.mixer.sample_rate))
                    ev = self.mixer.enqueue_wav(jumper_name, clip.wav, meta=clip.meta)
                    jumper_enqueued.append((clip.meta, start_f))
                    jumper_done.append(ev)
                else:
                    await asyncio.to_thread(self.play, clip.wav)
                    jumper_enqueued.append((clip.meta, 0))

        vp_task = asyncio.create_task(play_victim())
        jp_task = asyncio.create_task(play_jumper())
        try:
            await asyncio.gather(vp_task, jp_task)
            for ev in jumper_done:
                while not ev.is_set():
                    await asyncio.to_thread(ev.wait, 0.08)
            if self.last_printed_speaker is not None:
                self.write("\n")
                self.last_printed_speaker = None

            v_text = (
                victim_truncated
                if (beat.victim_dropped and victim_truncated is not None)
                else segments_to_markup(victim_segments)
            )
            j_text = segments_to_markup(jumper_segments)
            if v_text:
                self.log.add_public(victim_name, v_text, interrupted=beat.victim_dropped)
                self._record_audible_utterance(1)
            if j_text:
                self.log.add_public(jumper_name, j_text)
                self._record_audible_utterance(1)
            committed = True
        except asyncio.CancelledError:
            for t in (vp_task, jp_task):
                if not t.done():
                    t.cancel()
            await asyncio.gather(vp_task, jp_task, return_exceptions=True)
            if not committed:
                v_part = victim_truncated or self._mixer_timeline_on_cancel(
                    [(m, sf) for m, _ev, sf in victim_enqueued]
                )
                if v_part:
                    self.log.add_public(victim_name, v_part, interrupted=True)
                j_part = self._mixer_timeline_on_cancel(jumper_enqueued)
                if j_part:
                    self.log.add_public(jumper_name, j_part, interrupted=True)
            raise

    async def _consume_sing(self, beat: _QueuedBeat) -> None:
        active = beat.active_singers
        all_ready_now = all(ev.is_set() for ev in beat.first_ready_events.values())
        if not all_ready_now:
            _stage_set_huddling(self.stage, True)
            try:
                await asyncio.wait_for(
                    asyncio.gather(*(ev.wait() for ev in beat.first_ready_events.values())),
                    timeout=SONG_RENDEZVOUS_TIMEOUT_SEC,
                )
            except asyncio.TimeoutError:
                pass
            _stage_set_huddling(self.stage, False)

        # Anchor SongTransport at actual Consumer playback time so pre-buffered songs lock cleanly!
        transport = SongTransport(pre_roll_sec=SONG_GATE_LEAD_SEC)
        if self.mixer is not None and active:
            transport.schedule_bar(
                active[0],
                1,
                bars_spanned=beat.bar_count,
                mixer_frame=self.mixer.frame_clock,
                sample_rate=self.mixer.sample_rate,
            )

        done_by_singer: dict[str, list[Event]] = {name: [] for name in active}
        sung_bars_by_singer: dict[str, dict[int, list[str]]] = {name: {} for name in active}
        committed = False

        async def play_singer(name: str) -> None:
            q = beat.singer_queues[name]
            anchored_bars: set[int] = set()
            while True:
                clip = await q.get()
                if clip is None:
                    break
                await self._wait_unmuted()
                bar_num = clip.bar or 1
                start_sample: int | None = None
                if self.mixer is not None and bar_num not in anchored_bars:
                    anchored_bars.add(bar_num)
                    _, start_sample = transport.schedule_bar(
                        name,
                        bar_num,
                        bars_spanned=1,
                        mixer_frame=self.mixer.frame_clock,
                        sample_rate=self.mixer.sample_rate,
                    )
                sung_bars_by_singer[name].setdefault(bar_num, []).append(clip.display_text)
                self._print_vocal(name, clip.display_text)
                _schedule_stage_cue(
                    self.stage,
                    self.mixer,
                    name,
                    clip.cue,
                    clip.wav,
                    start_sample=start_sample,
                )
                if self.mixer is not None:
                    ev = self.mixer.enqueue_wav(
                        name,
                        clip.wav,
                        start_sample=start_sample,
                        meta=clip.meta,
                    )
                    done_by_singer[name].append(ev)
                else:
                    await asyncio.to_thread(self.play, clip.wav)

        tasks = [asyncio.create_task(play_singer(n)) for n in active]
        try:
            await asyncio.gather(*tasks)
            for name in active:
                for ev in done_by_singer[name]:
                    while not ev.is_set():
                        await asyncio.to_thread(ev.wait, 0.08)
            if self.last_printed_speaker is not None:
                self.write("\n")
                self.last_printed_speaker = None

            for name in active:
                bars_map = sung_bars_by_singer[name]
                if bars_map:
                    blocks = [
                        f"[sing bar={b}]{' '.join(toks)}[/sing]"
                        for b, toks in sorted(bars_map.items())
                    ]
                    self.log.add_public(name, " ".join(blocks))
                    self._record_audible_utterance(1)
            committed = True
        except asyncio.CancelledError:
            _stage_set_huddling(self.stage, False)
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if not committed:
                for name in active:
                    bars_map = sung_bars_by_singer[name]
                    if bars_map:
                        blocks = [
                            f"[sing bar={b}]{' '.join(toks)}[/sing]"
                            for b, toks in sorted(bars_map.items())
                        ]
                        self.log.add_public(name, " ".join(blocks), interrupted=True)
            raise

    async def _consumer_loop(self) -> None:
        while True:
            beat = await self.beat_queue.get()
            if beat is None:
                return
            try:
                await self._wait_unmuted()
                self._emit_director_note(beat.plan)

                if beat.plan.action == "yield":
                    self.last_printed_speaker = None
                    self.write("  [your turn — speak or press Enter]\n")
                    _stage_add_note(self.stage, "stage", "you", "your turn — speak or press Enter")
                    await asyncio.Future()
                    return

                if beat.plan.action == "sing":
                    await self._consume_sing(beat)
                elif beat.plan.action == "interject":
                    await self._consume_interject(beat)
                else:
                    await self._consume_speak(beat)
            finally:
                self._ahead_sem.release()

    async def run(self) -> None:
        producer_task = asyncio.create_task(self._producer_loop())
        consumer_task = asyncio.create_task(self._consumer_loop())
        try:
            await consumer_task
            if not producer_task.done():
                producer_task.cancel()
            await asyncio.gather(producer_task, return_exceptions=True)
        except asyncio.CancelledError:
            for t in (producer_task, consumer_task):
                if not t.done():
                    t.cancel()
            await asyncio.gather(producer_task, consumer_task, return_exceptions=True)
            raise
        finally:
            _stage_set_huddling(self.stage, False)


async def run_directed_channels(
    agents: list[Agent],
    director: Session,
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
    addressed_speaker: str | None = None,
    can_yield: bool = False,
    lookahead_beats: int = MAX_LOOKAHEAD_BEATS,
) -> None:
    """Coordinate ``agents`` across 3 stereo channels with 5-turn lookahead generation."""
    if not agents:
        raise ValueError("run_directed_channels needs at least one agent")
    coordinator = _DirectedCoordinator(
        agents,
        director,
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
        addressed_speaker=addressed_speaker,
        can_yield=can_yield,
        lookahead_beats=lookahead_beats,
    )
    await coordinator.run()
