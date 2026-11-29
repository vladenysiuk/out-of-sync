"""Persistent multi-chat store and clean display formatting for Chorus transcripts."""

from __future__ import annotations

import json
import re
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

from voice_llm.markup import CONTROL_TAG_RE, parse_rap, strip_broken_note_markup

_EMOTION_RE = re.compile(r"\[emotion=([a-zA-Z0-9_-]+)\]\s*", re.IGNORECASE)
_NOTE_BLOCK_RE = re.compile(r"\[note(?:\s+[^\]]*)?\].*?\[/note\]", re.IGNORECASE | re.DOTALL)
_SING_BLOCK_RE = re.compile(r"\[sing(?:\s+[^\]]*)?\](.*?)\[/sing\]", re.IGNORECASE | re.DOTALL)
_RAP_BLOCK_RE = re.compile(r"\[rap(?:\s+[^\]]*)?\](.*?)\[/rap\]", re.IGNORECASE | re.DOTALL)
_GESTURE_RE = re.compile(r"^\[gesture:\s*([a-z0-9_]+)\]$", re.IGNORECASE)
_ACTION_PAREN_RE = re.compile(
    r"\(((?:[a-z0-9_]+\s*->\s*[a-z0-9_]+)|(?:craft\s+[^)]+)|(?:place\s+[^)]+)|(?:rest|[a-z0-9_]+(?:\s+on\s+[A-Za-z0-9_]+)?(?:\s+x-?\d+(?:\.\d+)?)?))\)",
    re.IGNORECASE,
)

_GESTURE_TITLES = {
    "open_palm": "Open palm",
    "closed_fist": "Fist",
    "thumb_up": "Thumbs up",
    "thumb_down": "Thumbs down",
    "pointing_up": "Point up",
    "victory": "Peace sign",
    "i_love_you": "I love you",
}


def format_chat_message(speaker: str, raw_text: str) -> dict[str, object]:
    """Convert one ``(speaker, markup)`` chunk into structured UI & caption fields."""
    role = "user" if speaker in ("You", "Topic") else "singer"
    display_speaker = "You" if role == "user" else speaker
    body = raw_text.strip()

    gesture_match = _GESTURE_RE.match(body)
    if gesture_match is not None:
        gid = gesture_match.group(1).lower()
        label = _GESTURE_TITLES.get(gid, gid.replace("_", " ").title())
        return {
            "speaker": display_speaker,
            "role": role,
            "kind": "gesture",
            "emotion": None,
            "actions": [],
            "text": f"Gesture: {label}",
            "raw": raw_text,
        }

    body = _NOTE_BLOCK_RE.sub("", body)
    body = CONTROL_TAG_RE.sub("", body).strip()

    emotion: str | None = None
    emo_match = _EMOTION_RE.search(body)
    if emo_match is not None:
        emotion = emo_match.group(1).lower()
        body = _EMOTION_RE.sub("", body).strip()

    has_sing = bool(_SING_BLOCK_RE.search(body))
    has_rap = bool(_RAP_BLOCK_RE.search(body))

    def _clean_sing(match: re.Match[str]) -> str:
        inner = strip_broken_note_markup(match.group(1))
        inner = re.sub(r"\s*\|\s*", " ", inner)
        inner = re.sub(r"-\s+", "", inner)
        return " ".join(inner.split())

    def _clean_rap(match: re.Match[str]) -> str:
        bars = parse_rap(match.group(1))
        if not bars:
            return match.group(1).strip()
        return " / ".join(bar for bar, _beats in bars if bar.strip())

    cleaned = _SING_BLOCK_RE.sub(_clean_sing, body)
    cleaned = _RAP_BLOCK_RE.sub(_clean_rap, cleaned)

    actions: list[str] = []

    def _pull_action(match: re.Match[str]) -> str:
        act = " ".join(match.group(1).split())
        actions.append(act)
        return ""

    cleaned = _ACTION_PAREN_RE.sub(_pull_action, cleaned)
    cleaned = " ".join(cleaned.split()).strip()

    kind = "sing" if has_sing else ("rap" if has_rap else "speech")
    return {
        "speaker": display_speaker,
        "role": role,
        "kind": kind,
        "emotion": emotion,
        "actions": actions,
        "text": cleaned or (f"({', '.join(actions)})" if actions else body),
        "raw": raw_text,
    }


def _derive_title(chunks: Sequence[tuple[str, str]]) -> str:
    for speaker, text in chunks:
        if speaker in ("You", "Topic"):
            msg = format_chat_message(speaker, text)
            candidate = str(msg.get("text") or "").strip()
            if candidate:
                return candidate[:40] + ("…" if len(candidate) > 40 else "")
    for speaker, text in chunks:
        msg = format_chat_message(speaker, text)
        candidate = str(msg.get("text") or "").strip()
        if candidate:
            return f"{speaker}: {candidate[:32]}" + ("…" if len(candidate) > 32 else "")
    return "New Chat"


@dataclass
class ChatRecord:
    id: str
    title: str = "New Chat"
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    chunks: list[tuple[str, str]] = field(default_factory=list)

    def summary(self) -> dict[str, object]:
        return {
            "id": self.id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "count": len(self.chunks),
        }


class ChatStore:
    """Thread-safe chat session manager with optional JSON persistence on disk."""

    def __init__(self, folder: Path | None = None) -> None:
        self._folder = folder
        self._lock = Lock()
        self._records: dict[str, ChatRecord] = {}
        self._active_id: str = ""
        if self._folder is not None:
            self._folder.mkdir(parents=True, exist_ok=True)
            self._load_disk_locked()
        if not self._records:
            created = self._create_locked()
            self._active_id = created.id
        elif not self._active_id or self._active_id not in self._records:
            newest = max(self._records.values(), key=lambda r: r.updated_at)
            self._active_id = newest.id

    @property
    def active_id(self) -> str:
        with self._lock:
            return self._active_id

    def active_chunks(self) -> list[tuple[str, str]]:
        with self._lock:
            rec = self._records[self._active_id]
            return list(rec.chunks)

    def list_chats(self) -> list[dict[str, object]]:
        with self._lock:
            ordered = sorted(
                self._records.values(),
                key=lambda r: (r.id == self._active_id and not r.chunks, r.updated_at),
                reverse=True,
            )
            return [rec.summary() for rec in ordered]

    def formatted_messages(self) -> list[dict[str, object]]:
        with self._lock:
            rec = self._records[self._active_id]
            snapshot_chunks = list(rec.chunks)
        return [format_chat_message(speaker, text) for speaker, text in snapshot_chunks]

    def append(self, speaker: str, text: str) -> None:
        with self._lock:
            rec = self._records[self._active_id]
            rec.chunks.append((speaker, text))
            if rec.title == "New Chat":
                rec.title = _derive_title(rec.chunks)
            rec.updated_at = time.time()
            self._save_record_locked(rec)

    def sync(self, chunks: Sequence[tuple[str, str]]) -> None:
        incoming = [(str(s), str(t)) for s, t in chunks]
        with self._lock:
            rec = self._records[self._active_id]
            if rec.chunks == incoming:
                return
            rec.chunks = incoming
            if rec.title == "New Chat" and incoming:
                rec.title = _derive_title(incoming)
            rec.updated_at = time.time()
            self._save_record_locked(rec)

    def new_chat(self) -> ChatRecord:
        with self._lock:
            # If the current active chat is already completely empty, just reset its timestamp.
            current = self._records.get(self._active_id)
            if current is not None and not current.chunks and current.title == "New Chat":
                current.updated_at = time.time()
                self._save_record_locked(current)
                return ChatRecord(
                    id=current.id,
                    title=current.title,
                    created_at=current.created_at,
                    updated_at=current.updated_at,
                    chunks=[],
                )
            created = self._create_locked()
            self._active_id = created.id
            return ChatRecord(
                id=created.id,
                title=created.title,
                created_at=created.created_at,
                updated_at=created.updated_at,
                chunks=[],
            )

    def select_chat(self, chat_id: str) -> ChatRecord:
        key = chat_id.strip()
        with self._lock:
            rec = self._records.get(key)
            if rec is None:
                raise ValueError(f"unknown chat {chat_id!r}")
            self._active_id = rec.id
            self._save_state_locked()
            return ChatRecord(
                id=rec.id,
                title=rec.title,
                created_at=rec.created_at,
                updated_at=rec.updated_at,
                chunks=list(rec.chunks),
            )

    def delete_chat(self, chat_id: str | None = None) -> ChatRecord:
        with self._lock:
            target = (chat_id or self._active_id).strip()
            if target not in self._records:
                raise ValueError(f"unknown chat {target!r}")
            del self._records[target]
            if self._folder is not None:
                (self._folder / f"{target}.json").unlink(missing_ok=True)
            if not self._records:
                replacement = self._create_locked()
                self._active_id = replacement.id
            elif self._active_id == target:
                newest = max(self._records.values(), key=lambda r: r.updated_at)
                self._active_id = newest.id
                self._save_state_locked()
            active = self._records[self._active_id]
            return ChatRecord(
                id=active.id,
                title=active.title,
                created_at=active.created_at,
                updated_at=active.updated_at,
                chunks=list(active.chunks),
            )

    def _create_locked(self) -> ChatRecord:
        now = time.time()
        chat_id = uuid.uuid4().hex[:12]
        while chat_id in self._records:
            chat_id = uuid.uuid4().hex[:12]
        rec = ChatRecord(id=chat_id, title="New Chat", created_at=now, updated_at=now, chunks=[])
        self._records[chat_id] = rec
        self._save_record_locked(rec)
        return rec

    def _save_record_locked(self, rec: ChatRecord) -> None:
        if self._folder is None:
            return
        payload = {
            "id": rec.id,
            "title": rec.title,
            "created_at": rec.created_at,
            "updated_at": rec.updated_at,
            "chunks": [[s, t] for s, t in rec.chunks],
        }
        path = self._folder / f"{rec.id}.json"
        tmp = self._folder / f".{rec.id}.json.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
        self._save_state_locked()

    def _save_state_locked(self) -> None:
        if self._folder is None or not self._active_id:
            return
        meta_path = self._folder / "_index.json"
        tmp = self._folder / "._index.json.tmp"
        tmp.write_text(json.dumps({"active_id": self._active_id}), encoding="utf-8")
        tmp.replace(meta_path)

    def _load_disk_locked(self) -> None:
        if self._folder is None or not self._folder.is_dir():
            return
        for path in sorted(self._folder.glob("*.json")):
            if path.name.startswith("_") or path.name.startswith("."):
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
                    continue
                raw_chunks = raw.get("chunks") or []
                chunks = [
                    (str(item[0]), str(item[1]))
                    for item in raw_chunks
                    if isinstance(item, list) and len(item) == 2
                ]
                rec = ChatRecord(
                    id=raw["id"],
                    title=str(raw.get("title") or _derive_title(chunks)),
                    created_at=float(raw.get("created_at") or time.time()),
                    updated_at=float(raw.get("updated_at") or time.time()),
                    chunks=chunks,
                )
                self._records[rec.id] = rec
            except Exception:
                continue
        meta_path = self._folder / "_index.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(meta, dict) and isinstance(meta.get("active_id"), str):
                    self._active_id = meta["active_id"]
            except Exception:
                pass
