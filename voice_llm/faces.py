"""3D VRM Vocaloid chorus stage and the sockets a hat or glasses attach to.

Socket space is shared with a future camera face: origin at the nose bridge,
+y up, +z forward out of the face, face width about 1. Landmark numbers are the
MediaPipe face mesh:

- crown: landmark 10
- nose_bridge: landmark 168
- left_ear: landmark 127
- right_ear: landmark 356
"""

from __future__ import annotations

import errno
import json
import os
import re
import sys
import threading
import time
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Timer
from urllib.parse import urlsplit

from voice_llm.props import (
    EYEWEAR_NAMES,
    HAT_NAMES,
    PROP_NAMES,
    STORAGE_NAME,
    PropMove,
    PropSpec,
    Wardrobe,
    apply_prop,
    category_of,
    craft_from_arguments,
    move_from_arguments,
)
from voice_llm.motions import motion_tool_definitions
from voice_llm.places import STUDIO_PLACE, canonical_place, place_snapshot, place_tool_definitions
from voice_llm.props import prop_tool_definitions as build_prop_tools
_PROP_ACTIONS = frozenset({"toggle", "add", "remove", "clear"})
_USER_PROP_KEYS = frozenset({"you", "me"})
_ALL_TARGETS = frozenset({"all", "everyone"})
DEFAULT_PROPS = (("Ada", "hat"), ("Bea", "glasses"))

# MediaPipe GestureRecognizer labels, stored as chat tokens ``[gesture: name]``.
GESTURE_NAMES = (
    "open_palm",
    "closed_fist",
    "thumb_up",
    "thumb_down",
    "pointing_up",
    "victory",
    "i_love_you",
)
_GESTURE_FROM_LABEL = {
    "openpalm": "open_palm",
    "closedfist": "closed_fist",
    "thumbup": "thumb_up",
    "thumbdown": "thumb_down",
    "pointingup": "pointing_up",
    "victory": "victory",
    "iloveyou": "i_love_you",
}

# Official CC0 VRoid Studio beta sample models.
VRM_CATALOG: dict[str, str] = {
    "vita": "https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Vita.vrm",
    "shibu": "https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Sendagaya_Shibu.vrm",
    "shino": "https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Sendagaya_Shino.vrm",
}
DEFAULT_VRM_ORDER = ("vita", "shibu", "shino")

# CC0 prop meshes. ``top_hat`` and ``beret`` ship as bundled files under voice_llm/props.
PROP_MODEL_CATALOG: dict[str, str] = {
    "wizard_hat": "https://grab3d.com/dl/wizard-hat/wizard-hat.glb",
    "hat": "https://grab3d.com/dl/fedora/fedora.glb",
    "beanie": "https://cdn.3dassets.dev/assets/27164/v1/model.glb",
    "glasses": "https://grab3d.com/dl/glasses/glasses.glb",
    "sunglasses": "https://grab3d.com/dl/sunglasses/sunglasses.glb",
}
_BUNDLED_PROPS = ("top_hat", "beret")

_MODEL_ROUTE_RE = re.compile(r"^/models/(\d+)\.vrm$")
_PROP_MODEL_ROUTE_RE = re.compile(r"^/prop-models/([a-z0-9_]+)\.glb$")
_MOTION_ROUTE_RE = re.compile(r"^/motions/([A-Za-z0-9_]+)\.vrma$")
_PLACE_ROUTE_RE = re.compile(r"^/places/([A-Za-z0-9_]+\.(?:jpg|jpeg|png|webp))$", re.IGNORECASE)
_PLACE_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}

# id, button label, filename under voice_llm/places.
# Add a row after dropping a wide photo in that folder. The tool only offers files that exist.
# These five are CC0 on Wikimedia Commons.
PLACE_CATALOG: tuple[tuple[str, str, str], ...] = (
    ("tokyo", "Tokyo", "tokyo.jpg"),
    ("seoul", "Seoul", "seoul.jpg"),
    ("taipei", "Taipei", "taipei.jpg"),
    ("singapore", "Singapore", "singapore.jpg"),
    ("hong_kong", "Hong Kong", "hong_kong.jpg"),
    ("cambridge_river", "Cambridge River", "cambridge_river.jpg"),
    ("cambridge_kings", "Cambridge King's", "cambridge_kings.jpg"),
    ("guangzhou", "Guangzhou", "guangzhou.jpg"),
)

# id, button label, filename under voice_llm/motions.
# idle, walk, and dance are CC0. VRMA_01–07 are the VRoid motion pack.
MOTION_CATALOG: tuple[tuple[str, str, str], ...] = (
    ("idle", "Idle", "idle.vrma"),
    ("walk", "Walk", "walk.vrma"),
    ("dance", "Dance", "dance.vrma"),
    ("show", "Show", "VRMA_01.vrma"),
    ("wave", "Wave", "VRMA_02.vrma"),
    ("peace", "Peace", "VRMA_03.vrma"),
    ("shoot", "Shoot", "VRMA_04.vrma"),
    ("spin", "Spin", "VRMA_05.vrma"),
    ("pose", "Pose", "VRMA_06.vrma"),
    ("squat", "Squat", "VRMA_07.vrma"),
)
# Screen overlays the singers can call with the same [motion] tag. No clip file.
SCREEN_EFFECTS: tuple[tuple[str, str], ...] = (("nyancat", "Nyan Cat"),)
_VRM_DOWNLOAD_LOCK = Lock()
_PROP_DOWNLOAD_LOCK = Lock()


_TRANSIENT_SOCKET_ERRNOS = frozenset(
    code
    for code in (
        getattr(errno, "ENOBUFS", None),
        getattr(errno, "EAGAIN", None),
        getattr(errno, "EWOULDBLOCK", None),
    )
    if code is not None
)
_STREAM_CHUNK_BYTES = 65536


def _write_http_body(wfile: object, body: bytes) -> None:
    """Write ``body`` in 64 KiB chunks, retrying transient macOS ``ENOBUFS`` backpressure."""
    view = memoryview(body)
    offset = 0
    total = len(view)
    while offset < total:
        end = min(total, offset + _STREAM_CHUNK_BYTES)
        retries = 0
        while True:
            try:
                written = wfile.write(view[offset:end])  # type: ignore[attr-defined]
                break
            except OSError as exc:
                if exc.errno in _TRANSIENT_SOCKET_ERRNOS and retries < 200:
                    retries += 1
                    time.sleep(0.005)
                    continue
                raise
        offset += end - offset if written is None else max(1, int(written))
    wfile.flush()  # type: ignore[attr-defined]


def _page_bytes() -> bytes:
    return Path(__file__).with_name("stage.html").read_bytes()


def _vrm_cache_dir(override: Path | None = None) -> Path:
    if override is not None:
        folder = override.expanduser()
    else:
        env_dir = os.environ.get("VOICE_LLM_VRM_DIR")
        folder = (
            Path(env_dir).expanduser()
            if env_dir
            else Path.home() / ".cache" / "voice_llm" / "vrm"
        )
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def load_vrm_bytes(
    spec: str,
    *,
    root: Path | None = None,
    cache_dir: Path | None = None,
) -> bytes:
    """Resolve a VRM catalog alias, local file path, or URL into raw ``.vrm`` bytes."""
    candidate = Path(spec).expanduser()
    if not candidate.is_absolute() and root is not None:
        rooted = root / candidate
        if rooted.is_file():
            return rooted.read_bytes()
    if candidate.is_file():
        return candidate.read_bytes()

    alias = spec.lower()
    if alias in VRM_CATALOG:
        url = VRM_CATALOG[alias]
        filename = f"{alias}.vrm"
    elif spec.startswith(("http://", "https://")):
        url = spec
        filename = Path(urlsplit(spec).path).name or "avatar.vrm"
    else:
        known = ", ".join(sorted(VRM_CATALOG))
        raise FileNotFoundError(
            f"VRM model {spec!r} was not found as a file or catalog name ({known})"
        )

    folder = _vrm_cache_dir(cache_dir)
    target = folder / filename
    if target.is_file():
        return target.read_bytes()

    with _VRM_DOWNLOAD_LOCK:
        if target.is_file():
            return target.read_bytes()
        tmp = folder / f".{filename}.{threading.get_ident()}.part"
        try:
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(target)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    return target.read_bytes()


def _prop_cache_dir(override: Path | None = None) -> Path:
    if override is not None:
        folder = override.expanduser()
    else:
        env_dir = os.environ.get("VOICE_LLM_PROP_DIR")
        folder = (
            Path(env_dir).expanduser()
            if env_dir
            else Path.home() / ".cache" / "voice_llm" / "props"
        )
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _bundled_prop_path(prop: str) -> Path:
    return Path(__file__).with_name("props") / f"{prop}.glb"


def prop_model_urls() -> dict[str, str]:
    """Public routes for props that have a remote model or a bundled ``.glb``."""
    urls: dict[str, str] = {}
    for name in (*HAT_NAMES, *EYEWEAR_NAMES):
        if name in PROP_MODEL_CATALOG or name in _BUNDLED_PROPS:
            urls[name] = f"/prop-models/{name}.glb"
    return urls


def _motions_dir() -> Path:
    return Path(__file__).with_name("motions")


def motion_catalog() -> list[dict[str, str | None]]:
    """Button list for body clips and screen effects.

    A clip's ``url`` is set only when its file is on disk. Effects are always offered.
    """
    folder = _motions_dir()
    catalog: list[dict[str, str | None]] = []
    for motion_id, label, filename in MOTION_CATALOG:
        present = (folder / filename).is_file()
        catalog.append(
            {
                "id": motion_id,
                "label": label,
                "file": filename,
                "url": f"/motions/{filename}" if present else None,
                "kind": "clip",
            }
        )
    for effect_id, label in SCREEN_EFFECTS:
        catalog.append(
            {
                "id": effect_id,
                "label": label,
                "file": None,
                "url": None,
                "kind": "effect",
            }
        )
    return catalog


def _places_dir() -> Path:
    return Path(__file__).with_name("places")


def place_catalog() -> list[dict[str, str | None]]:
    """Button list for backdrops. ``url`` is set only when the file is on disk."""
    folder = _places_dir()
    catalog: list[dict[str, str | None]] = []
    for place_id, label, filename in PLACE_CATALOG:
        present = (folder / filename).is_file()
        catalog.append(
            {
                "id": place_id,
                "label": label,
                "file": filename,
                "url": f"/places/{filename}" if present else None,
            }
        )
    return catalog


def load_place_bytes(filename: str) -> bytes:
    """Read one catalogued backdrop from ``voice_llm/places``."""
    allowed = {item[2] for item in PLACE_CATALOG}
    cleaned = filename.lower()
    if cleaned not in allowed:
        raise FileNotFoundError(f"place {filename!r} was not found")
    path = _places_dir() / cleaned
    if not path.is_file():
        raise FileNotFoundError(f"place {filename!r} was not found")
    return path.read_bytes()


def load_motion_bytes(filename: str) -> bytes:
    """Read one catalogued ``.vrma`` file from ``voice_llm/motions``."""
    allowed = {item[2] for item in MOTION_CATALOG}
    if filename not in allowed:
        raise FileNotFoundError(f"motion {filename!r} was not found")
    path = _motions_dir() / filename
    if not path.is_file():
        raise FileNotFoundError(f"motion {filename!r} was not found")
    return path.read_bytes()


def load_prop_bytes(prop: str, *, cache_dir: Path | None = None) -> bytes:
    """Resolve a stage prop to cached, bundled, or downloaded ``.glb`` bytes."""
    if prop not in PROP_NAMES:
        raise FileNotFoundError(f"prop model {prop!r} was not found")

    folder = _prop_cache_dir(cache_dir)
    target = folder / f"{prop}.glb"
    if target.is_file():
        return target.read_bytes()

    bundled = _bundled_prop_path(prop)
    if bundled.is_file():
        return bundled.read_bytes()

    url = PROP_MODEL_CATALOG.get(prop) or ""
    if not url:
        raise FileNotFoundError(f"prop model {prop!r} was not found")

    with _PROP_DOWNLOAD_LOCK:
        if target.is_file():
            return target.read_bytes()
        tmp = folder / f".{prop}.glb.{threading.get_ident()}.part"
        try:
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(target)
        except Exception as exc:
            raise FileNotFoundError(f"prop model {prop!r} was not found") from exc
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    return target.read_bytes()


def warmup_stage_assets(*, cache_dir: Path | None = None) -> None:
    """Read or download every catalog prop mesh before the stage page opens."""
    names = list(prop_model_urls())
    if not names:
        return
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        futures = [pool.submit(load_prop_bytes, name, cache_dir=cache_dir) for name in names]
        for future in futures:
            try:
                future.result()
            except FileNotFoundError:
                pass


@dataclass(frozen=True)
class HeadSockets:
    """Four 3D attachment points in normalized face space (+y up, +z forward)."""

    crown: tuple[float, float, float] = (0.0, 0.55, -0.32)
    nose_bridge: tuple[float, float, float] = (0.0, 0.0, 0.0)
    left_ear: tuple[float, float, float] = (-0.55, 0.05, -0.42)
    right_ear: tuple[float, float, float] = (0.55, 0.05, -0.42)

    def as_dict(self) -> dict[str, list[float]]:
        return {
            "crown": list(self.crown),
            "nose_bridge": list(self.nose_bridge),
            "left_ear": list(self.left_ear),
            "right_ear": list(self.right_ear),
        }


DEFAULT_SOCKETS = HeadSockets()


@dataclass(frozen=True)
class FaceCue:
    """One syllable shown on a head while its clip plays."""

    viseme: str
    emotion: str | None = None
    pitch: float | None = None


_SKIP_PHONEMES = {"^", "$", "_", " ", "", "ˈ", "ˌ", "'", "ˑ", "ː", ".", ",", "?", "!", ";", ":", "-"}
_DIPHTHONGS = {
    "aɪ": ("aa", 1.0),
    "eɪ": ("ee", 1.0),
    "ɔɪ": ("oh", 1.0),
    "aʊ": ("ou", 1.0),
    "oʊ": ("ou", 1.0),
    "əʊ": ("ou", 1.0),
}
_VOWELS = {
    "a": "aa",
    "ɑ": "aa",
    "æ": "aa",
    "ʌ": "aa",
    "ɒ": "aa",
    "e": "ee",
    "ɛ": "ee",
    "ə": "ee",
    "ɜ": "ee",
    "i": "ih",
    "ɪ": "ih",
    "o": "oh",
    "ɔ": "oh",
    "u": "ou",
    "ʊ": "ou",
}
_CLOSED = set("pbm")
# Scales the ``ih`` opening down to about 0.2 on the stage.
_CONSONANT_WEIGHT = 0.36


def viseme_for_phoneme(phoneme: str) -> tuple[str, float] | None:
    """Map one eSpeak phoneme to a viseme and an opening weight.

    ``None`` means the phoneme has no mouth shape (silence, stress, padding).
    ``mm`` is a closed mouth. Other consonants use a small ``ih`` opening.
    """
    token = phoneme.strip()
    if not token or token in _SKIP_PHONEMES:
        return None
    if token in _DIPHTHONGS:
        return _DIPHTHONGS[token]
    if all(char in _SKIP_PHONEMES for char in token):
        return None
    head = token[0]
    if head in _CLOSED:
        return ("mm", 1.0)
    if head in _VOWELS:
        return (_VOWELS[head], 1.0)
    if head.isalpha() or head in "θðʃʒŋɹɾɫ":
        return ("ih", _CONSONANT_WEIGHT)
    return None


def viseme_for(text: str) -> str:
    """Map a syllable to a mouth shape from its vowel."""
    word = "".join(char for char in text.lower() if char.isalpha())
    if not word:
        return "rest"
    if all(char in "mbp" for char in word):
        return "mm"
    for pattern, viseme in (
        ("oo", "ou"),
        ("ou", "ou"),
        ("ow", "ou"),
        ("ee", "ee"),
        ("ea", "ee"),
        ("ie", "ee"),
        ("ai", "aa"),
        ("ay", "aa"),
        ("oh", "oh"),
        ("oa", "oh"),
    ):
        if pattern in word:
            return viseme
    for char in word:
        if char in "aeiouy":
            return {"a": "aa", "e": "ee", "i": "ih", "o": "oh", "u": "ou", "y": "ih"}[char]
    return "rest"


def canonical_gesture(name: str) -> str:
    """Map a MediaPipe label or snake_case name to a known gesture id."""
    compact = "".join(char for char in name.strip().lower() if char.isalnum())
    found = _GESTURE_FROM_LABEL.get(compact)
    if found is None:
        raise ValueError(f"unknown gesture {name!r}")
    return found


def gesture_utterance(name: str) -> str:
    """Chat token for one confirmed static hand pose."""
    return f"[gesture: {canonical_gesture(name)}]"


def group_props(entries: Sequence[tuple[str, str]]) -> dict[str, list[str]]:
    """Group ``(singer, prop)`` rows for valid stage accessories."""
    grouped: dict[str, list[str]] = {}
    for name, prop in entries:
        if prop not in PROP_NAMES:
            raise ValueError(f"unknown stage prop {prop!r}")
        grouped.setdefault(name, []).append(prop)
    return grouped


def _apply_prop_action(
    props: Sequence[str],
    prop: str | None,
    action: str,
    custom: Mapping[str, PropSpec] | None = None,
) -> list[str]:
    """Equip, remove, or clear one accessory slot.

    Hats replace other hats, and eyewear replaces other eyewear. ``clear`` with
    a prop drops that whole category; ``clear`` without one empties the list.
    """
    current = list(props)
    if action == "clear":
        if prop is None:
            return []
        category = category_of(prop, custom)
        return [item for item in current if category_of(item, custom) != category]
    if prop is None or prop not in PROP_NAMES:
        raise ValueError("prop is required" if prop is None else f"unknown stage prop {prop!r}")
    if action == "remove":
        return [item for item in current if item != prop]
    if action == "add":
        category = category_of(prop, custom)
        kept = [item for item in current if category_of(item, custom) != category]
        kept.append(prop)
        return kept
    if action == "toggle":
        if prop in current:
            return [item for item in current if item != prop]
        category = category_of(prop, custom)
        kept = [item for item in current if category_of(item, custom) != category]
        kept.append(prop)
        return kept
    raise ValueError(f"unknown prop action {action!r}")


@dataclass(frozen=True)
class _MouthEvent:
    viseme: str
    emotion: str | None
    pitch: float | None
    weight: float
    start: float
    end: float


@dataclass
class _Head:
    name: str
    model: str
    props: list[str]
    viseme: str = "rest"
    emotion: str | None = None
    pitch: float | None = None
    singing: bool = False
    generation: int = 0
    timeline: list[_MouthEvent] | None = None
    motion_id: str | None = None
    motion_token: int = 0
    motion_speed: float = 1.0

    def __post_init__(self) -> None:
        if self.timeline is None:
            self.timeline = []


class FaceStage:
    """Local 3D VRM chorus stage. ``/state`` is the live snapshot."""

    def __init__(
        self,
        names: Sequence[str],
        props: Mapping[str, Sequence[str]] | None = None,
        sockets: HeadSockets = DEFAULT_SOCKETS,
        *,
        models: Sequence[str] | None = None,
        root: Path | None = None,
        vrm_dir: Path | None = None,
        prop_dir: Path | None = None,
        camera: bool = False,
        show_notes: bool = True,
    ) -> None:
        wardrobe = props or {}
        for worn in wardrobe.values():
            for prop in worn:
                if prop not in PROP_NAMES:
                    raise ValueError(f"unknown stage prop {prop!r}")
        if models is not None and len(models) == 0 and len(names) > 0:
            raise ValueError("stage models cannot be empty")
        roster_models = list(models) if models is not None else list(DEFAULT_VRM_ORDER)
        roster = set(names)
        user_props: list[str] = []
        for key, worn in wardrobe.items():
            if key in roster or key.casefold() not in _USER_PROP_KEYS:
                continue
            for prop in worn:
                if prop not in user_props:
                    user_props.append(prop)
        self.sockets = sockets
        self._camera = bool(camera)
        self._user_props = user_props
        self._storage: list[str] = []
        self._custom: dict[str, PropSpec] = {}
        self._root = root
        self._vrm_dir = vrm_dir
        self._prop_dir = prop_dir
        self._heads = [
            _Head(
                name=name,
                model=roster_models[index % len(roster_models)],
                props=list(wardrobe.get(name, ())),
            )
            for index, name in enumerate(names)
        ]
        self._lock = Lock()
        self._motion_seq = 0
        self._timers: list[Timer] = []
        self._closed = False
        self._listening = False
        self._huddling = False
        self._show_notes = bool(show_notes)
        self._place = STUDIO_PLACE
        self._notes: deque[tuple[str, str, str, float]] = deque(maxlen=6)
        self._user_text: str | None = None
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.on_gesture: Callable[[str], None] | None = None

    def snapshot(self) -> dict:
        """JSON-ready heads, VRM routes, 3D sockets, and prop names."""
        sockets = self.sockets.as_dict()
        now = time.monotonic()
        with self._lock:
            heads = []
            for index, head in enumerate(self._heads):
                timeline = [event for event in (head.timeline or []) if event.end > now]
                head.timeline = timeline
                active = next(
                    (event for event in reversed(timeline) if event.start <= now < event.end),
                    None,
                )
                upcoming = [
                    {
                        "viseme": event.viseme,
                        "t": round(event.start - now, 4),
                        "duration": round(event.end - event.start, 4),
                        "weight": event.weight,
                        "emotion": event.emotion,
                        "pitch": event.pitch,
                    }
                    for event in timeline[:48]
                ]
                heads.append(
                    {
                        "name": head.name,
                        "model": f"/models/{index}.vrm",
                        "model_id": head.model,
                        "viseme": active.viseme if active is not None else head.viseme,
                        "emotion": active.emotion if active is not None else head.emotion,
                        "pitch": active.pitch if active is not None else head.pitch,
                        "singing": active is not None or head.singing,
                        "weight": active.weight if active is not None else 1.0,
                        "timeline": upcoming,
                        "sockets": sockets,
                        "props": list(head.props),
                        "motion": (
                            {
                                "id": head.motion_id,
                                "token": head.motion_token,
                                "speed": head.motion_speed,
                            }
                            if head.motion_id and head.motion_token
                            else None
                        ),
                    }
                )
            listening = self._listening
            huddling = self._huddling
            user_text = self._user_text
            you_props = list(self._user_props)
            camera = self._camera
            custom_props = {name: spec.as_dict() for name, spec in self._custom.items()}
            storage = list(self._storage)
            place_id = self._place
            notes = (
                [
                    {"sender": sender, "target": target, "text": text}
                    for sender, target, text, created in self._notes
                    if (now - created) < 20.0
                ]
                if self._show_notes
                else []
            )
        return {
            "heads": heads,
            "now": time.time(),
            "listening": listening,
            "huddling": huddling,
            "notes": notes,
            "user_text": user_text,
            "you": {"name": "You", "props": you_props, "sockets": sockets},
            "camera": camera,
            "prop_catalog": {"hats": list(HAT_NAMES), "eyewear": list(EYEWEAR_NAMES)},
            "prop_models": prop_model_urls(),
            "motions": motion_catalog(),
            "custom_props": custom_props,
            "storage": storage,
            "place": place_snapshot(place_id),
            "places": place_catalog(),
        }

    def set_listening(self, active: bool, *, user_text: str | None = None) -> None:
        """Update microphone listening indicator and optional latest user transcript."""
        with self._lock:
            self._listening = active
            if active:
                self._huddling = False
            if user_text is not None:
                self._user_text = user_text

    def set_huddling(self, active: bool) -> None:
        """Indicate that singers are silently coordinating backstage via ``[note]``."""
        with self._lock:
            self._huddling = bool(active)

    def add_note(self, sender: str, target: str, text: str) -> None:
        """Record a backstage ``[note]`` for optional stage display."""
        cleaned = " ".join(text.split())
        if not cleaned:
            return
        with self._lock:
            self._notes.append((sender, target, cleaned, time.monotonic()))

    def reset_head(self, name: str) -> None:
        """Cancel pending mouth cues on ``name`` alone and return that head to rest."""
        with self._lock:
            head = self._head(name)
            if head is None:
                return
            head.generation += 1
            head.viseme = "rest"
            head.pitch = None
            head.singing = False
            head.timeline = []

    def reset_heads(self) -> None:
        """Cancel pending mouth cues and immediately return all heads to rest."""
        with self._lock:
            timers = self._timers
            self._timers = []
            for head in self._heads:
                head.generation += 1
                head.viseme = "rest"
                head.pitch = None
                head.singing = False
                head.timeline = []
        for timer in timers:
            timer.cancel()

    def handle(self, path: str) -> tuple[int, str, bytes]:
        """Serve the page, JSON state, or VRM avatar binary without binding a port."""
        clean = urlsplit(path).path
        if clean in ("/", "/index.html"):
            return 200, "text/html; charset=utf-8", _page_bytes()
        if clean == "/state":
            body = json.dumps(self.snapshot()).encode()
            return 200, "application/json", body
        match = _MODEL_ROUTE_RE.match(clean)
        if match is not None:
            index = int(match.group(1))
            if 0 <= index < len(self._heads):
                try:
                    data = load_vrm_bytes(
                        self._heads[index].model,
                        root=self._root,
                        cache_dir=self._vrm_dir,
                    )
                except FileNotFoundError:
                    return 404, "text/plain; charset=utf-8", b"model not found"
                return 200, "model/gltf-binary", data
        prop_match = _PROP_MODEL_ROUTE_RE.match(clean)
        if prop_match is not None:
            try:
                data = load_prop_bytes(prop_match.group(1), cache_dir=self._prop_dir)
            except FileNotFoundError:
                return 404, "text/plain; charset=utf-8", b"prop model not found"
            return 200, "model/gltf-binary", data
        motion_match = _MOTION_ROUTE_RE.match(clean)
        if motion_match is not None:
            try:
                data = load_motion_bytes(f"{motion_match.group(1)}.vrma")
            except FileNotFoundError:
                return 404, "text/plain; charset=utf-8", b"motion not found"
            return 200, "model/gltf-binary", data
        place_match = _PLACE_ROUTE_RE.match(clean)
        if place_match is not None:
            filename = place_match.group(1)
            try:
                data = load_place_bytes(filename)
            except FileNotFoundError:
                return 404, "text/plain; charset=utf-8", b"place not found"
            kind = _PLACE_TYPES.get(Path(filename).suffix.lower(), "application/octet-stream")
            return 200, kind, data
        return 404, "text/plain; charset=utf-8", b"not found"

    def handle_post(self, path: str, body: bytes) -> tuple[int, str, bytes]:
        """Change wardrobe props, or accept one confirmed hand gesture."""
        clean = urlsplit(path).path
        if clean == "/gesture":
            return self._handle_gesture(body)
        if clean == "/place":
            return self._handle_place(body)
        if clean != "/props":
            return 404, "text/plain; charset=utf-8", b"not found"
        try:
            payload = json.loads(body.decode() or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 400, "application/json", json.dumps({"error": "invalid JSON"}).encode()
        if not isinstance(payload, dict):
            return 400, "application/json", json.dumps({"error": "props body must be an object"}).encode()
        target = payload.get("target")
        prop = payload.get("prop")
        action = payload.get("action", "toggle")
        if not isinstance(target, str):
            return 400, "application/json", json.dumps({"error": "target must be a string"}).encode()
        if prop is not None and not isinstance(prop, str):
            return 400, "application/json", json.dumps({"error": "prop must be a string"}).encode()
        if not isinstance(action, str):
            return 400, "application/json", json.dumps({"error": "action must be a string"}).encode()
        try:
            self.set_prop(target, prop, action=action)
        except ValueError as exc:
            return 400, "application/json", json.dumps({"error": str(exc)}).encode()
        return 200, "application/json", json.dumps(self.snapshot()).encode()

    def _handle_place(self, body: bytes) -> tuple[int, str, bytes]:
        """Switch the shared backdrop."""
        try:
            payload = json.loads(body.decode() or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 400, "application/json", json.dumps({"error": "invalid JSON"}).encode()
        if not isinstance(payload, dict):
            return 400, "application/json", json.dumps({"error": "place body must be an object"}).encode()
        place = payload.get("place")
        if not isinstance(place, str):
            return 400, "application/json", json.dumps({"error": "place must be a string"}).encode()
        try:
            self.apply_place(place)
        except ValueError as exc:
            return 400, "application/json", json.dumps({"error": str(exc)}).encode()
        return 200, "application/json", json.dumps(self.snapshot()).encode()

    def _handle_gesture(self, body: bytes) -> tuple[int, str, bytes]:
        """Validate one pose and hand its chat token to ``on_gesture``."""
        try:
            payload = json.loads(body.decode() or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 400, "application/json", json.dumps({"error": "invalid JSON"}).encode()
        if not isinstance(payload, dict):
            return 400, "application/json", json.dumps({"error": "gesture body must be an object"}).encode()
        name = payload.get("gesture")
        if not isinstance(name, str):
            return 400, "application/json", json.dumps({"error": "gesture must be a string"}).encode()
        try:
            token = gesture_utterance(name)
            gesture = canonical_gesture(name)
        except ValueError as exc:
            return 400, "application/json", json.dumps({"error": str(exc)}).encode()
        callback = self.on_gesture
        if callback is not None:
            callback(token)
        return 200, "application/json", json.dumps({"gesture": gesture, "text": token}).encode()

    def set_prop(
        self,
        target: str,
        prop: str | None = None,
        *,
        action: str = "toggle",
    ) -> dict[str, list[str]]:
        """Equip or remove one accessory on the user, a singer, or everyone.

        Returns the wardrobe after the change, keyed by ``You`` and each singer.
        """
        action_name = action.strip().lower()
        if action_name not in _PROP_ACTIONS:
            raise ValueError(f"unknown prop action {action!r}")
        if isinstance(prop, str):
            prop = prop.strip() or None
        if action_name != "clear" and prop is None:
            raise ValueError("prop is required")
        targets = self._resolve_targets(target)
        with self._lock:
            if self._closed:
                raise ValueError("stage is closed")
            if prop is not None and prop not in PROP_NAMES and prop not in self._custom:
                raise ValueError(f"unknown stage prop {prop!r}")
            if prop is not None and prop in self._custom and action_name != "clear":
                return self._relocate_custom_locked(targets, prop, action_name)
            for name in targets:
                if name == "You":
                    previous = list(self._user_props)
                    self._user_props = _apply_prop_action(previous, prop, action_name, self._custom)
                    self._park_custom_locked(previous, self._user_props)
                    continue
                head = self._head(name)
                if head is None:
                    raise ValueError(f"unknown stage target {target!r}")
                previous = list(head.props)
                head.props = _apply_prop_action(previous, prop, action_name, self._custom)
                self._park_custom_locked(previous, head.props)
            return self._wardrobe_locked()

    def prop_tool_definition(self) -> dict:
        """OpenAI tool schema for a later agent call into ``set_prop``."""
        targets = ["You", *[head.name for head in self._heads], "all"]
        return {
            "type": "function",
            "function": {
                "name": "set_stage_prop",
                "description": (
                    "Put a hat or eyewear on the user or a singer. "
                    "Hats replace other hats, and eyewear replaces other eyewear."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "enum": targets,
                            "description": "Who wears the prop: You, a singer name, or all.",
                        },
                        "prop": {
                            "type": "string",
                            "enum": sorted(PROP_NAMES),
                            "description": "Hat or eyewear to equip. Omit when clearing.",
                        },
                        "action": {
                            "type": "string",
                            "enum": ["toggle", "add", "remove", "clear"],
                            "description": (
                                "toggle equips or removes, add replaces the same category, "
                                "remove drops one prop, clear empties a category or the wardrobe."
                            ),
                        },
                    },
                    "required": ["target"],
                },
            },
        }

    def call_prop_tool(self, arguments: Mapping[str, object]) -> dict[str, list[str]]:
        """Run a ``set_stage_prop`` tool call."""
        target = arguments.get("target")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("target must be a string")
        prop = arguments.get("prop")
        if prop is not None and not isinstance(prop, str):
            raise ValueError("prop must be a string")
        action = arguments.get("action", "toggle")
        if not isinstance(action, str):
            raise ValueError("action must be a string")
        return self.set_prop(target, prop, action=action)

    def export_wardrobe(self) -> Wardrobe:
        """Copy the worn props, storage, and crafted recipes."""
        with self._lock:
            return self._export_locked()

    def apply_prop(self, move: PropMove) -> dict[str, list[str]]:
        """Move or craft a prop immediately."""
        with self._lock:
            if self._closed:
                raise ValueError("stage is closed")
            updated = apply_prop(self._export_locked(), move, [head.name for head in self._heads])
            self._install_locked(updated)
            return self._wardrobe_locked()

    def schedule_prop(self, move: PropMove, *, delay: float) -> None:
        """Apply ``move`` after ``delay`` seconds, in step with queued speech."""

        def fire() -> None:
            try:
                self.apply_prop(move)
            except ValueError:
                return

        self._arm(max(0.0, delay), fire)

    def current_place(self) -> str:
        """Backdrop id the stage is showing. ``studio`` means the plain room."""
        with self._lock:
            return self._place

    def apply_place(self, place: str) -> str:
        """Show ``place`` immediately. ``studio`` clears the photo."""
        canonical = canonical_place(place)
        with self._lock:
            if self._closed:
                raise ValueError("stage is closed")
            self._place = canonical
            return self._place

    def schedule_place(self, place: str, *, delay: float) -> None:
        """Show ``place`` after ``delay`` seconds, in step with queued speech."""

        def fire() -> None:
            try:
                self.apply_place(place)
            except ValueError:
                return

        self._arm(max(0.0, delay), fire)

    def schedule_motion(self, target: str, motion: str, *, delay: float, speed: float = 1.0) -> None:
        """Play ``motion`` on ``target`` after ``delay`` seconds, in step with speech.

        ``speed`` is the playback rate. Positive plays forward, negative plays backward.
        """

        def fire() -> None:
            try:
                self._apply_motion(target, motion, speed)
            except ValueError:
                return

        self._arm(max(0.0, delay), fire)

    def _apply_motion(self, target: str, motion: str, speed: float = 1.0) -> None:
        from voice_llm.motions import REST_MOTION, available_motion_ids, playback_speed

        cleaned = motion.strip().lower()
        if cleaned == REST_MOTION:
            canonical = REST_MOTION
            rate = 1.0
        else:
            canonical = next(
                (motion_id for motion_id in available_motion_ids() if motion_id.lower() == cleaned),
                None,
            )
            if canonical is None:
                raise ValueError(f"unknown stage motion {motion!r}")
            rate = playback_speed(speed)
        who = target.strip()
        with self._lock:
            if self._closed:
                raise ValueError("stage is closed")
            names = [head.name for head in self._heads]
            if who.casefold() == "all":
                chosen = set(names)
            else:
                match = next((name for name in names if name.casefold() == who.casefold()), None)
                if match is None:
                    raise ValueError(f"unknown motion target {target!r}")
                chosen = {match}
            self._motion_seq += 1
            token = self._motion_seq
            for head in self._heads:
                if head.name in chosen:
                    head.motion_id = canonical
                    head.motion_token = token
                    head.motion_speed = rate

    def prop_tool_definitions(self) -> list[dict]:
        """Tool schemas for props, body motions, and shared backdrops."""
        names = [head.name for head in self._heads]
        return [*build_prop_tools(names), *motion_tool_definitions(names), *place_tool_definitions()]

    def call_move_tool(self, arguments: Mapping[str, object]) -> dict[str, list[str]]:
        """Run a ``move_stage_prop`` tool call."""
        return self.apply_prop(move_from_arguments(arguments))

    def call_craft_tool(self, arguments: Mapping[str, object]) -> dict[str, list[str]]:
        """Run a ``craft_stage_prop`` tool call."""
        return self.apply_prop(craft_from_arguments(arguments))

    def show(self, name: str, cue: FaceCue, *, delay: float, duration: float) -> None:
        """Show ``cue`` on ``name`` after ``delay`` seconds, then return to rest."""

        def apply() -> None:
            generation = self._apply(name, cue)
            if generation is None:
                return
            self._arm(duration, lambda: self._clear(name, generation))

        self._arm(delay, apply)

    def schedule(
        self,
        name: str,
        events: Sequence[tuple[FaceCue, float, float] | tuple[FaceCue, float, float, float]],
    ) -> None:
        """Queue mouth events on a monotonic clock.

        Each event is ``(cue, delay, duration)`` or ``(cue, delay, duration, weight)``.
        ``delay`` is seconds from now.
        """
        now = time.monotonic()
        with self._lock:
            if self._closed:
                return
            head = self._head(name)
            if head is None:
                return
            timeline = [event for event in (head.timeline or []) if event.end > now]
            for item in events:
                cue, delay, duration = item[0], item[1], item[2]
                weight = float(item[3]) if len(item) > 3 else 1.0
                start = now + delay
                timeline.append(
                    _MouthEvent(
                        cue.viseme,
                        cue.emotion,
                        cue.pitch,
                        weight,
                        start,
                        start + max(0.0, duration),
                    )
                )
            timeline.sort(key=lambda event: event.start)
            head.timeline = timeline

    def start(self, *, open_browser: bool = True) -> str:
        """Listen on ``127.0.0.1`` and return the page URL."""
        if self._server is None:
            stage = self

            class Handler(BaseHTTPRequestHandler):
                def do_GET(self) -> None:
                    status, content_type, body = stage.handle(self.path)
                    cache = (
                        "public, max-age=3600"
                        if content_type == "model/gltf-binary" and status == 200
                        else "no-store"
                    )
                    try:
                        self.send_response(status)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Cache-Control", cache)
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        _write_http_body(self.wfile, body)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        return
                    except OSError as exc:
                        if exc.errno in (
                            getattr(errno, "EPIPE", None),
                            getattr(errno, "ECONNRESET", None),
                            getattr(errno, "ENOBUFS", None),
                        ):
                            return
                        raise

                def do_POST(self) -> None:
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    body = self.rfile.read(length) if length > 0 else b""
                    status, content_type, payload = stage.handle_post(self.path, body)
                    try:
                        self.send_response(status)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        _write_http_body(self.wfile, payload)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        return
                    except OSError as exc:
                        if exc.errno in (
                            getattr(errno, "EPIPE", None),
                            getattr(errno, "ECONNRESET", None),
                            getattr(errno, "ENOBUFS", None),
                        ):
                            return
                        raise

                def log_message(self, format: str, *args: object) -> None:
                    return

            class QuietHTTPServer(ThreadingHTTPServer):
                daemon_threads = True

                def handle_error(self, request: object, client_address: object) -> None:
                    exc = sys.exc_info()[1]
                    if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
                        return
                    super().handle_error(request, client_address)

            self._server = QuietHTTPServer(("127.0.0.1", 0), Handler)
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                name="face-stage",
                daemon=True,
            )
            self._thread.start()
        url = self.url
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        return url

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("stage server is not started")
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}/"

    def close(self) -> None:
        with self._lock:
            self._closed = True
            timers = self._timers
            self._timers = []
        for timer in timers:
            timer.cancel()
        server = self._server
        self._server = None
        if server is not None:
            server.shutdown()
            server.server_close()
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=2)

    def _head(self, name: str) -> _Head | None:
        for head in self._heads:
            if head.name == name:
                return head
        return None

    def _resolve_targets(self, target: str) -> list[str]:
        key = target.strip()
        if not key:
            raise ValueError("target must be a string")
        folded = key.casefold()
        if folded in _ALL_TARGETS:
            return ["You", *[head.name for head in self._heads]]
        if folded in _USER_PROP_KEYS:
            return ["You"]
        for head in self._heads:
            if head.name.casefold() == folded:
                return [head.name]
        raise ValueError(f"unknown stage target {target!r}")

    def _wardrobe_locked(self) -> dict[str, list[str]]:
        wardrobe = {"You": list(self._user_props)}
        for head in self._heads:
            wardrobe[head.name] = list(head.props)
        return wardrobe

    def _export_locked(self) -> Wardrobe:
        worn = {"You": list(self._user_props)}
        for head in self._heads:
            worn[head.name] = list(head.props)
        return Wardrobe(worn, list(self._storage), dict(self._custom))

    def _install_locked(self, wardrobe: Wardrobe) -> None:
        self._user_props = list(wardrobe.worn.get("You", []))
        for head in self._heads:
            head.props = list(wardrobe.worn.get(head.name, []))
        self._storage = list(wardrobe.storage)
        self._custom = dict(wardrobe.custom)

    def _holder_locked(self, prop: str) -> str | None:
        if prop in self._user_props:
            return "You"
        for head in self._heads:
            if prop in head.props:
                return head.name
        return None

    def _park_custom_locked(self, previous: Sequence[str], current: Sequence[str]) -> None:
        """Return unique crafted props to storage when a slot change takes them off."""
        for item in previous:
            if item in current or item not in self._custom:
                continue
            if item in self._storage or self._holder_locked(item) is not None:
                continue
            self._storage.append(item)

    def _relocate_custom_locked(
        self,
        targets: Sequence[str],
        prop: str,
        action: str,
    ) -> dict[str, list[str]]:
        if len(targets) != 1:
            raise ValueError("custom props can only move to one person")
        dest = targets[0]
        holder = self._holder_locked(prop)
        names = [head.name for head in self._heads]
        if action == "remove" or (action == "toggle" and holder == dest):
            if holder is None:
                return self._wardrobe_locked()
            updated = apply_prop(
                self._export_locked(),
                PropMove("move", prop, holder, STORAGE_NAME),
                names,
            )
        else:
            if holder is None and prop not in self._storage:
                self._storage.append(prop)
            source = holder or STORAGE_NAME
            if source == dest:
                return self._wardrobe_locked()
            updated = apply_prop(
                self._export_locked(),
                PropMove("move", prop, source, dest),
                names,
            )
        self._install_locked(updated)
        return self._wardrobe_locked()

    def _apply(self, name: str, cue: FaceCue) -> int | None:
        with self._lock:
            if self._closed:
                return None
            head = self._head(name)
            if head is None:
                return None
            head.generation += 1
            head.viseme = cue.viseme
            head.emotion = cue.emotion
            head.pitch = cue.pitch
            head.singing = True
            return head.generation

    def _clear(self, name: str, generation: int) -> None:
        with self._lock:
            if self._closed:
                return
            head = self._head(name)
            if head is None or head.generation != generation:
                return
            head.viseme = "rest"
            head.pitch = None
            head.singing = False

    def _arm(self, delay: float, fn) -> None:
        if delay <= 0:
            fn()
            return
        holder: list[Timer] = []

        def fire() -> None:
            try:
                with self._lock:
                    if self._closed:
                        return
                fn()
            finally:
                with self._lock:
                    self._timers = [item for item in self._timers if item is not holder[0]]

        timer = Timer(delay, fire)
        timer.daemon = True
        holder.append(timer)
        with self._lock:
            if self._closed:
                return
            self._timers.append(timer)
        timer.start()
