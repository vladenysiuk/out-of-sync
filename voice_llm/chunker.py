"""Turn a token stream into speakable, rappable, or singable segments."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from voice_llm.markup import (
    CONTROL_TAG_RE,
    NOTE_CLOSE,
    NOTE_OPEN,
    NOTE_OPEN_RE,
    NOTE_RE,
    RAP_CLOSE,
    RAP_OPEN,
    RAP_OPEN_RE,
    SING_CLOSE,
    SING_OPEN,
    SING_OPEN_RE,
    emotion_from_tag,
    parse_control_tag,
    parse_note_open,
    parse_sing_open,
)
from voice_llm.motions import MotionCue, motion_tag_at
from voice_llm.places import PlaceCue, travel_tag_at
from voice_llm.props import PropMove, prop_tag_at

SingFlush = Literal["block", "note"]
SegmentKind = Literal["speech", "sing", "rap", "note", "control", "prop", "motion", "place"]

ABBREVIATIONS = {
    "mr",
    "mrs",
    "ms",
    "dr",
    "prof",
    "sr",
    "jr",
    "st",
    "vs",
    "etc",
    "eg",
    "ie",
    "us",
    "uk",
}

FIRST_FLUSH = 25
SOFT_FLUSH = 40
HARD_FLUSH = 120

_TAG_COMPLETE = re.compile(r"\[([A-Za-z_][A-Za-z0-9_]*)=([^\]]*)\]")
_TAG_OPEN = re.compile(r"\[[A-Za-z_][A-Za-z0-9_]*=[^\]]*$")
_TAG_NAME = re.compile(r"\[[A-Za-z_]*$")
_TAG_ATTR_OPEN = re.compile(
    r"\[(?:sing|rap|note|move|craft|motion|travel)\s+[^\]]*$", re.IGNORECASE
)
_STRIP_TAGS = re.compile(r"\[[A-Za-z_][A-Za-z0-9_]*=[^\]]*\]")
_RAP_BAR_SEP = re.compile(r"[/\n]+")


@dataclass(frozen=True)
class Segment:
    kind: SegmentKind
    text: str
    emotion: str | None
    index: int
    target: tuple[str, ...] | None = None
    bar: int | None = None
    prop: PropMove | None = None
    motion: MotionCue | None = None
    place: PlaceCue | None = None


def _classify_period(text: str, index: int) -> str:
    """Return ``yes``, ``no``, or ``wait`` for a sentence mark at ``index``."""
    char = text[index]
    if char == "\n":
        return "yes"
    if char in "!?…":
        return "yes"
    if char != ".":
        return "no"
    prev = text[index - 1] if index else ""
    nxt = text[index + 1] if index + 1 < len(text) else ""
    if prev.isdigit() and nxt.isdigit():
        return "no"
    if prev.isdigit() and nxt == "":
        return "wait"
    start = index - 1
    while start >= 0 and (text[start].isalpha() or text[start] == "."):
        start -= 1
    word = text[start + 1 : index]
    norm = word.replace(".", "").lower()
    if norm in ABBREVIATIONS or (len(norm) == 1 and norm.isalpha()):
        if nxt == "" and norm in {"e", "i", "u"}:
            return "wait"
        return "no"
    return "yes"


def _word_boundary(text: str, limit: int) -> int:
    window = text[:limit]
    cut = max(window.rfind(" "), window.rfind("\n"), window.rfind("\t"))
    if cut >= 8:
        return cut
    return limit


def cut_index(text: str, *, first: bool, final: bool) -> int | None:
    """Exclusive end index of the next speakable prefix, or None to keep buffering."""
    if not text:
        return None
    punct: int | None = None
    for index, char in enumerate(text):
        decision = "no"
        if char in ".!?…\n":
            decision = _classify_period(text, index)
        elif char == ",":
            if first or (index + 1) >= SOFT_FLUSH:
                decision = "yes"
        elif char in ";:":
            if (not first) and (index + 1) >= SOFT_FLUSH:
                decision = "yes"
        if decision == "wait":
            break
        if decision == "yes":
            punct = index + 1
            break

    limit = FIRST_FLUSH if first else HARD_FLUSH
    length_cut = _word_boundary(text, limit) if len(text) >= limit else None
    if punct is not None and length_cut is not None:
        return min(punct, length_cut)
    if punct is not None:
        return punct
    if length_cut is not None:
        return length_cut
    if final and text.strip():
        return len(text)
    return None


def _suffix_prefix_len(text: str, marker: str) -> int:
    limit = min(len(text), len(marker) - 1)
    for size in range(limit, 0, -1):
        if marker.startswith(text[-size:]):
            return size
    return 0


def _split_notes(text: str, *, final: bool) -> tuple[list[str], str]:
    """Split complete ``word(Note,beats)`` or ``_(R,beats)`` tokens off the front of ``text``."""
    notes: list[str] = []
    cursor = 0
    while cursor < len(text):
        if text[cursor].isspace() or text[cursor] == "|":
            cursor += 1
            continue
        match = NOTE_RE.match(text, cursor)
        if match is None:
            break
        notes.append(match.group(0))
        cursor = match.end()
    rest = text[cursor:]
    if final and rest.strip().strip("|").strip():
        notes.append(rest.strip().strip("|").strip())
        rest = ""
    return notes, rest


class Chunker:
    """Accumulate tokens and emit speech, rap, sing, note, or control segments.

    ``sing_flush="block"`` waits for ``[/sing]``. ``sing_flush="note"`` emits
    each complete syllable as soon as it arrives. ``[rap]...[/rap]`` flushes
    each ``/``- or newline-delimited bar as soon as it completes.
    ``[note]...[/note]`` flushes as soon as ``[/note]`` arrives.
    """

    def __init__(self, *, sing_flush: SingFlush = "block") -> None:
        self.buf = ""
        self.emotion: str | None = None
        self._count = 0
        self._spoken_count = 0
        self._in_sing = False
        self._sing_bar: int | None = None
        self._in_rap = False
        self._in_note = False
        self._note_target: tuple[str, ...] | None = None
        self.sing_flush: SingFlush = sing_flush

    def push(self, token: str) -> list[Segment]:
        if token:
            self.buf += token
        return self._drain(final=False)

    def finish(self) -> list[Segment]:
        return self._drain(final=True)

    def _emit(
        self,
        kind: SegmentKind,
        text: str,
        *,
        target: tuple[str, ...] | None = None,
        bar: int | None = None,
        prop: PropMove | None = None,
        motion: MotionCue | None = None,
        place: PlaceCue | None = None,
    ) -> Segment | None:
        cleaned = text.strip()
        if kind in ("speech", "rap"):
            cleaned = _STRIP_TAGS.sub("", cleaned)
            cleaned = SING_OPEN_RE.sub("", cleaned)
            cleaned = RAP_OPEN_RE.sub("", cleaned)
            cleaned = NOTE_OPEN_RE.sub("", cleaned)
            cleaned = CONTROL_TAG_RE.sub("", cleaned)
            for marker in (SING_CLOSE, RAP_CLOSE, NOTE_CLOSE):
                cleaned = re.sub(re.escape(marker), "", cleaned, flags=re.IGNORECASE)
            cleaned = cleaned.strip()
        if not cleaned:
            return None
        segment = Segment(
            kind,
            cleaned,
            self.emotion,
            self._count,
            target=target,
            bar=bar,
            prop=prop,
            motion=motion,
            place=place,
        )
        self._count += 1
        if kind in ("speech", "sing", "rap"):
            self._spoken_count += 1
        return segment

    def _inspect_tag(self, buf: str) -> str:
        low = buf.lower()
        if not low.startswith("["):
            return "literal"
        if parse_sing_open(buf) is not None:
            return "sing"
        if low.startswith(SING_CLOSE):
            return "close_sing"
        if RAP_OPEN_RE.match(buf) is not None:
            return "rap"
        if low.startswith(RAP_CLOSE):
            return "close_rap"
        if parse_note_open(buf) is not None:
            return "note"
        if low.startswith(NOTE_CLOSE):
            return "close_note"
        if parse_control_tag(buf) is not None:
            return "control"
        prop_tag = prop_tag_at(buf)
        if prop_tag is not None:
            return "wait" if prop_tag[0] == "wait" else "prop"
        motion_tag = motion_tag_at(buf)
        if motion_tag is not None:
            return "wait" if motion_tag[0] == "wait" else "motion"
        travel_tag = travel_tag_at(buf)
        if travel_tag is not None:
            return "wait" if travel_tag[0] == "wait" else "place"
        if (
            SING_OPEN.startswith(low)
            or SING_CLOSE.startswith(low)
            or RAP_OPEN.startswith(low)
            or RAP_CLOSE.startswith(low)
            or NOTE_OPEN.startswith(low)
            or NOTE_CLOSE.startswith(low)
            or _TAG_ATTR_OPEN.match(buf) is not None
        ):
            return "wait"
        if _TAG_COMPLETE.match(buf):
            return "tag"
        if _TAG_OPEN.match(buf) or _TAG_NAME.match(buf):
            return "wait"
        return "literal"

    def _next_hold(self, text: str) -> int | None:
        start = 0
        while True:
            index = text.find("[", start)
            if index < 0:
                return None
            if self._inspect_tag(text[index:]) != "literal":
                return index
            start = index + 1

    def _consume_tag(self) -> None:
        match = _TAG_COMPLETE.match(self.buf)
        if not match:
            return
        tag = match.group(0)
        emotion = emotion_from_tag(tag)
        if emotion is not None:
            self.emotion = emotion
        self.buf = self.buf[match.end() :]

    def _drain(self, *, final: bool) -> list[Segment]:
        out: list[Segment] = []
        while True:
            if self._in_note:
                end = self.buf.lower().find(NOTE_CLOSE)
                if end < 0:
                    if final and self.buf.strip():
                        segment = self._emit("note", self.buf, target=self._note_target)
                        self.buf = ""
                        self._in_note = False
                        self._note_target = None
                        if segment:
                            out.append(segment)
                    return out
                body = self.buf[:end]
                self.buf = self.buf[end + len(NOTE_CLOSE) :]
                target = self._note_target
                self._in_note = False
                self._note_target = None
                segment = self._emit("note", body, target=target)
                if segment:
                    out.append(segment)
                continue

            if self._in_sing:
                if self.sing_flush == "note":
                    if self._drain_notes(out, final=final):
                        continue
                    return out
                end = self.buf.lower().find(SING_CLOSE)
                if end < 0:
                    if final and self.buf.strip():
                        bar = self._sing_bar
                        self._in_sing = False
                        self._sing_bar = None
                        segment = self._emit("sing", self.buf, bar=bar)
                        self.buf = ""
                        if segment:
                            out.append(segment)
                    return out
                body = self.buf[:end]
                self.buf = self.buf[end + len(SING_CLOSE) :]
                bar = self._sing_bar
                self._in_sing = False
                self._sing_bar = None
                segment = self._emit("sing", body, bar=bar)
                if segment:
                    out.append(segment)
                continue

            if self._in_rap:
                if self._drain_rap(out, final=final):
                    continue
                return out

            if self.buf.startswith("["):
                status = self._inspect_tag(self.buf)
                if status == "wait":
                    if final:
                        self.buf = ""
                    return out
                if status == "sing":
                    sing_open = parse_sing_open(self.buf)
                    assert sing_open is not None
                    end_idx, bar = sing_open
                    self.buf = self.buf[end_idx:]
                    self._in_sing = True
                    self._sing_bar = bar
                    continue
                if status == "close_sing":
                    self.buf = self.buf[len(SING_CLOSE) :]
                    continue
                if status == "rap":
                    rap_match = RAP_OPEN_RE.match(self.buf)
                    assert rap_match is not None
                    self.buf = self.buf[rap_match.end() :]
                    self._in_rap = True
                    continue
                if status == "close_rap":
                    self.buf = self.buf[len(RAP_CLOSE) :]
                    continue
                if status == "note":
                    note_open = parse_note_open(self.buf)
                    assert note_open is not None
                    end_idx, target = note_open
                    self.buf = self.buf[end_idx:]
                    self._in_note = True
                    self._note_target = target
                    continue
                if status == "close_note":
                    self.buf = self.buf[len(NOTE_CLOSE) :]
                    continue
                if status == "control":
                    ctrl = parse_control_tag(self.buf)
                    assert ctrl is not None
                    end_idx, action = ctrl
                    self.buf = self.buf[end_idx:]
                    segment = self._emit("control", action)
                    if segment:
                        out.append(segment)
                    continue
                if status == "prop":
                    prop_tag = prop_tag_at(self.buf)
                    assert prop_tag is not None and prop_tag[0] == "ready"
                    _state, end_idx, move = prop_tag
                    self.buf = self.buf[end_idx:]
                    if move is not None:
                        segment = self._emit("prop", move.summary, prop=move)
                        if segment:
                            out.append(segment)
                    continue
                if status == "motion":
                    motion_tag = motion_tag_at(self.buf)
                    assert motion_tag is not None and motion_tag[0] == "ready"
                    _state, end_idx, cue = motion_tag
                    self.buf = self.buf[end_idx:]
                    if cue is not None:
                        segment = self._emit("motion", cue.summary, motion=cue)
                        if segment:
                            out.append(segment)
                    continue
                if status == "place":
                    travel_tag = travel_tag_at(self.buf)
                    assert travel_tag is not None and travel_tag[0] == "ready"
                    _state, end_idx, cue = travel_tag
                    self.buf = self.buf[end_idx:]
                    if cue is not None:
                        segment = self._emit("place", cue.summary, place=cue)
                        if segment:
                            out.append(segment)
                    continue
                if status == "tag":
                    self._consume_tag()
                    continue

            split = self._next_hold(self.buf)
            region = self.buf if split is None else self.buf[:split]
            cut = cut_index(region, first=self._spoken_count == 0, final=final and split is None)
            if cut is None:
                if split is not None and region.strip():
                    pending = self._emit("speech", region)
                    if pending:
                        out.append(pending)
                    self.buf = self.buf[len(region) :]
                    continue
                if split is not None:
                    self.buf = self.buf[split:]
                    continue
                return out
            if cut <= 0:
                return out
            segment = self._emit("speech", region[:cut])
            self.buf = self.buf[cut:]
            if segment:
                out.append(segment)

    def _emit_notes(self, out: list[Segment], notes: list[str]) -> None:
        for note in notes:
            segment = self._emit("sing", note, bar=self._sing_bar)
            if segment:
                out.append(segment)

    def _drain_notes(self, out: list[Segment], *, final: bool) -> bool:
        """Emit complete syllables. Return True when ``[/sing]`` has closed."""
        close_at = self.buf.lower().find(SING_CLOSE)
        if close_at >= 0:
            notes, _rest = _split_notes(self.buf[:close_at], final=True)
            self._emit_notes(out, notes)
            self.buf = self.buf[close_at + len(SING_CLOSE) :]
            self._in_sing = False
            self._sing_bar = None
            return True
        hold = 0 if final else _suffix_prefix_len(self.buf.lower(), SING_CLOSE)
        region = self.buf[:-hold] if hold else self.buf
        notes, rest = _split_notes(region, final=final)
        self._emit_notes(out, notes)
        if final:
            self.buf = ""
            self._in_sing = False
            self._sing_bar = None
            return False
        self.buf = rest + (self.buf[-hold:] if hold else "")
        return False

    def _emit_bars(self, out: list[Segment], raw: str) -> None:
        for bar in _RAP_BAR_SEP.split(raw):
            segment = self._emit("rap", bar)
            if segment:
                out.append(segment)

    def _drain_rap(self, out: list[Segment], *, final: bool) -> bool:
        """Emit completed rap bars. Return True when ``[/rap]`` has closed."""
        close_at = self.buf.lower().find(RAP_CLOSE)
        if close_at >= 0:
            self._emit_bars(out, self.buf[:close_at])
            self.buf = self.buf[close_at + len(RAP_CLOSE) :]
            self._in_rap = False
            return True

        hold = 0 if final else _suffix_prefix_len(self.buf.lower(), RAP_CLOSE)
        region = self.buf[:-hold] if hold else self.buf
        if final:
            self._emit_bars(out, region)
            self.buf = ""
            self._in_rap = False
            return False

        last_sep = max(region.rfind("/"), region.rfind("\n"))
        if last_sep >= 0:
            self._emit_bars(out, region[:last_sep])
            tail = region[last_sep + 1 :]
            self.buf = tail + (self.buf[-hold:] if hold else "")
        return False
