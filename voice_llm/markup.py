"""Emotion tags, rap bars, and sung-syllable markup."""

from __future__ import annotations

import re

EMOTION_RE = re.compile(r"\[emotion=([^\]]+)\]", re.IGNORECASE)
TAG_RE = re.compile(r"\[([A-Za-z_][A-Za-z0-9_]*)=([^\]]*)\]")
NOTE_RE = re.compile(
    r"(?:(?:_|-|~|[Rr][Ee][Ss][Tt])\(\s*(?:[Rr]\s*,\s*)?(\d+(?:\.\d+)?)\s*\))"
    r"|(?:(\S+?)\(\s*([A-Ga-g](?:#|b)?\d+|[Rr])\s*,\s*(\d+(?:\.\d+)?)\s*\))"
)
RAP_BEAT_RE = re.compile(r"(\S+?)\(\s*(\d+(?:\.\d+)?)\s*\)")
RAP_SPLIT_RE = re.compile(r"\s*(?:/|\n)+\s*")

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


def parse_sing(body: str) -> list[tuple[str, str, float]]:
    """Parse ``hel(C4,1) _(R,0.5) lo(E4,1)`` into ``(syllable, note, beats)``."""
    notes: list[tuple[str, str, float]] = []
    for match in NOTE_RE.finditer(body):
        if match.group(1) is not None:
            notes.append(("_", "R", float(match.group(1))))
            continue
        syllable, note, beats = match.group(2), match.group(3), match.group(4)
        upper_note = note.upper()
        if upper_note == "R" or syllable in {"_", "-", "~"} or syllable.lower() == "rest":
            notes.append(("_", "R", float(beats)))
        else:
            notes.append((syllable, upper_note, float(beats)))
    return notes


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
