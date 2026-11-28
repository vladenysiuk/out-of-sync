"""Emotion tags, rap bars, and sung-syllable markup."""

from __future__ import annotations

import re

EMOTION_RE = re.compile(r"\[emotion=([^\]]+)\]", re.IGNORECASE)
TAG_RE = re.compile(r"\[([A-Za-z_][A-Za-z0-9_]*)=([^\]]*)\]")
NOTE_RE = re.compile(
    r"(\S+?)\(\s*([A-Ga-g](?:#|b)?\d+)\s*,\s*(\d+(?:\.\d+)?)\s*\)"
)
RAP_BEAT_RE = re.compile(r"(\S+?)\(\s*(\d+(?:\.\d+)?)\s*\)")
RAP_SPLIT_RE = re.compile(r"\s*(?:/|\n)+\s*")

SING_OPEN = "[sing]"
SING_CLOSE = "[/sing]"
RAP_OPEN = "[rap]"
RAP_CLOSE = "[/rap]"


def parse_sing(body: str) -> list[tuple[str, str, float]]:
    """Parse ``hel(C4,1) lo(E4,1)`` into ``(syllable, note, beats)``."""
    notes: list[tuple[str, str, float]] = []
    for match in NOTE_RE.finditer(body):
        syllable, note, beats = match.group(1), match.group(2), match.group(3)
        notes.append((syllable, note.upper(), float(beats)))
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
