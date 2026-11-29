"""Emotion tags, rap bars, and sung-syllable markup."""

from __future__ import annotations

import re

EMOTION_RE = re.compile(r"\[emotion=([^\]]+)\]", re.IGNORECASE)
TAG_RE = re.compile(r"\[([A-Za-z_][A-Za-z0-9_]*)=([^\]]*)\]")
NOTE_RE = re.compile(
    r"(?:(?:_|-|~|[Rr][Ee][Ss][Tt])\s*\(\s*(?:[Rr]\s*[,;:\s]\s*)?(\d+(?:\.\d+)?|\.\d+)\s*\))"
    r"|(?:([^\s()\[\]|,.;:!?]+)\s*\(\s*([A-Ga-g][#bB♯♭♮]{0,2}[0-8]|[A-Ga-g][#bB♯♭♮]{1,2}|[Rr])\s*[,;:\s]\s*(\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*(\d+(?:\.\d+)?))?\s*\))"
)
SING_TOKEN_RE = re.compile(
    r"(?:_|-|~|[Rr][Ee][Ss][Tt])\s*\(\s*[^()]*?\)"
    r"|[^\s()\[\]|,.;:!?]+\s*\(\s*[^()]*?\)"
)
_UNCLOSED_SING_TAIL_RE = re.compile(r"([^\s()\[\]|,.;:!?]+)\s*\(\s*([^()]*)$")
_BROKEN_PAREN_NOTE_RE = re.compile(
    r"(?:_|-|~|\b[Rr][Ee][Ss][Tt])\s*\(\s*(?:[Rr]\b|[0-9.\s,;:]*)\)?|"
    r"\(\s*(?:[A-Ga-g][#bB♯♭♮]{0,2}[0-8]?|[Rr]|[Nn][Oo][Tt][Ee])\s*(?:[,;:\s]\s*[0-9./]*)?\s*\)?"
)
RAP_BEAT_RE = re.compile(r"(\S+?)\(\s*(\d+(?:\.\d+)?)\s*\)")
RAP_SPLIT_RE = re.compile(r"\s*(?:/|\n)+\s*")

_LETTER_SEMITONES: dict[str, int] = {
    "C": 0,
    "D": 2,
    "E": 4,
    "F": 5,
    "G": 7,
    "A": 9,
    "B": 11,
}
_CANONICAL_CHROMA: tuple[str, ...] = (
    "C",
    "C#",
    "D",
    "Eb",
    "E",
    "F",
    "F#",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
)
_NOTE_SPELLING_RE = re.compile(r"^([A-Ga-g])\s*([#bB♯♭♮]{0,2})\s*(-?\d)?$")
_MERGED_NOTE_BEAT_RE = re.compile(
    r"^([A-Ga-g][#bB♯♭♮]{0,2})([0-8])(\d+(?:\.\d+)?|\.\d+)$"
)
_BEAT_NUM_RE = re.compile(r"^(\d+(?:\.\d+)?|\.\d+)(?:\s*/\s*(\d+(?:\.\d+)?))?(?:b|beats?)?$", re.IGNORECASE)
_CLEAN_SYLLABLE_EDGE_RE = re.compile(r"^[,.;:!?\"'“”‘’()\[\]|]+|[,.;:!?\"'“”‘’()\[\]|]+$")

SING_OPEN = "[sing]"
SING_CLOSE = "[/sing]"
RAP_OPEN = "[rap]"
RAP_CLOSE = "[/rap]"
NOTE_OPEN = "[note]"
NOTE_CLOSE = "[/note]"

SING_OPEN_RE = re.compile(r"\[sing(?:\s+([^\]]*))?\]", re.IGNORECASE)
RAP_OPEN_RE = re.compile(r"\[rap(?:\s+([^\]]*))?\]", re.IGNORECASE)
NOTE_OPEN_RE = re.compile(r"\[note(?:\s+([^\]]*))?\]", re.IGNORECASE)
CONTROL_TAG_RE = re.compile(r"\[(idle|hold|drop|listen|pass)\]", re.IGNORECASE)
_ATTR_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\]]+))")
_BROADCAST_TARGETS = frozenset({"all", "everyone", "*"})


def _parse_attrs(attr_str: str | None) -> dict[str, str]:
    if not attr_str:
        return {}
    attrs: dict[str, str] = {}
    for match in _ATTR_RE.finditer(attr_str):
        key = match.group(1).lower()
        val = match.group(2) if match.group(2) is not None else (
            match.group(3) if match.group(3) is not None else (match.group(4) or "")
        )
        attrs[key] = val.strip()
    return attrs


def parse_sing_open(buf: str) -> tuple[int, int | None] | None:
    """Match ``[sing]`` or ``[sing bar=N]`` at ``buf`` start; return ``(end_idx, bar)``."""
    match = SING_OPEN_RE.match(buf)
    if match is None:
        return None
    attrs = _parse_attrs(match.group(1))
    bar: int | None = None
    raw_bar = attrs.get("bar")
    if raw_bar is not None:
        try:
            parsed = int(raw_bar)
            if parsed >= 1:
                bar = parsed
        except ValueError:
            bar = None
    return match.end(), bar


def parse_note_open(buf: str) -> tuple[int, tuple[str, ...] | None] | None:
    """Match ``[note]`` or ``[note to=Bea,Cal]`` at ``buf`` start; return ``(end_idx, targets)``."""
    match = NOTE_OPEN_RE.match(buf)
    if match is None:
        return None
    attrs = _parse_attrs(match.group(1))
    raw_to = attrs.get("to") or attrs.get("target")
    if not raw_to:
        return match.end(), None
    parts = [item.strip() for item in re.split(r"[,;/\s]+", raw_to) if item.strip()]
    if not parts or any(item.lower() in _BROADCAST_TARGETS for item in parts):
        return match.end(), None
    return match.end(), tuple(dict.fromkeys(parts))


def parse_control_tag(buf: str) -> tuple[int, str] | None:
    """Match ``[idle]``, ``[hold]``, or ``[drop]`` (plus ``[listen]``/``[pass]`` aliases)."""
    match = CONTROL_TAG_RE.match(buf)
    if match is None:
        return None
    raw = match.group(1).lower()
    if raw in {"listen", "pass"}:
        raw = "idle"
    return match.end(), raw


def note_midi_and_name(raw: str) -> tuple[int, str]:
    """Parse ``raw`` into ``(midi, canonical_name)``, supporting ``BB3``, ``B♭3``, ``Cb4``, ``Bb``."""
    cleaned = raw.strip().replace("♯", "#").replace("♭", "b").replace("♮", "")
    match = _NOTE_SPELLING_RE.fullmatch(cleaned)
    if match is None:
        raise ValueError(f"unknown note {raw}")
    letter = match.group(1).upper()
    acc_raw = match.group(2)
    oct_raw = match.group(3)
    acc_offset = acc_raw.count("#") - (acc_raw.count("b") + acc_raw.count("B"))
    octave = int(oct_raw) if oct_raw is not None else (3 if letter in {"G", "A", "B"} else 4)
    octave = max(0, min(8, octave))
    midi = max(12, min(108, (octave + 1) * 12 + _LETTER_SEMITONES[letter] + acc_offset))

    if oct_raw is not None and 0 <= int(oct_raw) <= 8:
        if acc_offset == 0:
            return midi, f"{letter}{octave}"
        if acc_offset == 1 and letter not in {"E", "B"}:
            return midi, f"{letter}#{octave}"
        if acc_offset == -1 and letter not in {"C", "F"}:
            return midi, f"{letter}b{octave}"

    canon_oct = (midi // 12) - 1
    canon_name = f"{_CANONICAL_CHROMA[midi % 12]}{canon_oct}"
    return midi, canon_name


def normalize_note_name(raw: str, *, default_note: str = "C4") -> str:
    """Return canonical note spelling (``Bb3``, ``F#4``, ``R``), repairing LLM typos."""
    token = raw.strip()
    if not token or token in {"_", "-", "~"} or token.lower() in {"r", "rest"}:
        return "R"
    if token.lower() in {"note", "?", "x"}:
        return default_note
    _midi, canon = note_midi_and_name(token)
    return canon


def _parse_beat_token(raw: str) -> float | None:
    match = _BEAT_NUM_RE.fullmatch(raw.strip())
    if match is None:
        return None
    num = float(match.group(1))
    den = float(match.group(2)) if match.group(2) is not None else 1.0
    if den <= 0 or num <= 0:
        return None
    return round(min(max(num / den, 0.125), 8.0), 4)


def _clean_sing_syllable(raw: str) -> str:
    cleaned = _BROKEN_PAREN_NOTE_RE.sub("", raw).strip()
    cleaned = _CLEAN_SYLLABLE_EDGE_RE.sub("", cleaned).strip()
    return cleaned


def _parse_sing_inside(
    syllable_raw: str,
    inside_raw: str,
    *,
    fallback_note: str,
) -> tuple[str, str, float] | None:
    is_rest_word = syllable_raw in {"_", "-", "~"} or syllable_raw.lower() == "rest"
    syllable = "_" if is_rest_word else _clean_sing_syllable(syllable_raw)
    inside = inside_raw.strip()

    if not inside:
        return ("_", "R", 1.0) if is_rest_word else ((syllable, fallback_note, 1.0) if syllable else None)

    parts = [p.strip() for p in re.split(r"[,;:\s]+", inside) if p.strip()]
    if not parts:
        return None

    # Handle missing comma like C41 -> ("C4", "1")
    if len(parts) == 1:
        merged = _MERGED_NOTE_BEAT_RE.fullmatch(parts[0])
        if merged is not None:
            parts = [f"{merged.group(1)}{merged.group(2)}", merged.group(3)]

    note_val: str | None = None
    beat_val: float | None = None
    for part in parts:
        if beat_val is None:
            b = _parse_beat_token(part)
            if b is not None:
                beat_val = b
                continue
        if note_val is None:
            if part.lower() in {"r", "rest"} or part in {"_", "-", "~"}:
                note_val = "R"
                continue
            if part.lower() in {"note", "?", "x"}:
                note_val = fallback_note
                continue
            try:
                note_val = normalize_note_name(part, default_note=fallback_note)
            except ValueError:
                continue

    beats = beat_val if beat_val is not None else 1.0
    if is_rest_word or note_val == "R":
        return ("_", "R", beats)
    if not syllable:
        return None
    if note_val is None and beat_val is not None:
        note_val = fallback_note
    if note_val is None:
        return None
    return (syllable, note_val, beats)


def parse_sing(body: str) -> list[tuple[str, str, float]]:
    """Parse ``hel(C4,1) _(R,0.5) this(BB3,1)`` into canonical ``(syllable, note, beats)``."""
    notes: list[tuple[str, str, float]] = []
    last_note = "C4"
    last_end = 0

    for match in SING_TOKEN_RE.finditer(body):
        token = match.group(0)
        open_idx = token.find("(")
        if open_idx < 0:
            continue
        syl_raw = token[:open_idx].strip()
        inside_raw = token[open_idx + 1 : token.rfind(")")]
        parsed = _parse_sing_inside(syl_raw, inside_raw, fallback_note=last_note)
        if parsed is not None:
            notes.append(parsed)
            if parsed[1] != "R":
                last_note = parsed[1]
        last_end = match.end()

    # Salvage a truncated trailing note like "this(BB3,1" or "this(BB3" if stream cut before ")"
    tail = body[last_end:].strip().strip("|").strip()
    if tail:
        tail_match = _UNCLOSED_SING_TAIL_RE.search(tail)
        if tail_match is not None:
            salvaged = _parse_sing_inside(
                tail_match.group(1),
                tail_match.group(2),
                fallback_note=last_note,
            )
            if salvaged is not None:
                notes.append(salvaged)

    return notes


def strip_broken_note_markup(text: str) -> str:
    """Strip raw or truncated ``(C4,1)`` / ``(BB3,`` / ``_(R,1)`` tokens so speech TTS never reads note codes."""
    cleaned = _BROKEN_PAREN_NOTE_RE.sub("", text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return cleaned.strip()


def parse_rap(body: str) -> list[tuple[str, float | None]]:
    """Parse ``[rap]`` content as either ``word(beats)`` items or ``/``-separated bars."""
    beat_items = list(RAP_BEAT_RE.finditer(body))
    if beat_items:
        return [(match.group(1), float(match.group(2))) for match in beat_items]
    bars: list[tuple[str, float | None]] = []
    for raw_bar in RAP_SPLIT_RE.split(body):
        cleaned = " ".join(TAG_RE.sub("", raw_bar).split())
        if cleaned:
            bars.append((cleaned, None))
    return bars


def emotion_from_tag(tag: str) -> str | None:
    match = EMOTION_RE.fullmatch(tag.strip())
    if not match:
        return None
    return match.group(1).strip()
