"""Emotion tags and sung-syllable markup."""

from __future__ import annotations

import re

EMOTION_RE = re.compile(r"\[emotion=([^\]]+)\]", re.IGNORECASE)
TAG_RE = re.compile(r"\[([A-Za-z_][A-Za-z0-9_]*)=([^\]]*)\]")
NOTE_RE = re.compile(
    r"(\S+?)\(\s*([A-Ga-g](?:#|b)?\d+)\s*,\s*(\d+(?:\.\d+)?)\s*\)"
)

SING_OPEN = "[sing]"
SING_CLOSE = "[/sing]"


def parse_sing(body: str) -> list[tuple[str, str, float]]:
    """Parse ``hel(C4,1) lo(E4,1)`` into ``(syllable, note, beats)``."""
    notes: list[tuple[str, str, float]] = []
    for match in NOTE_RE.finditer(body):
        syllable, note, beats = match.group(1), match.group(2), match.group(3)
        notes.append((syllable, note.upper(), float(beats)))
    return notes


def emotion_from_tag(tag: str) -> str | None:
    match = EMOTION_RE.fullmatch(tag.strip())
    if not match:
        return None
    return match.group(1).strip()
