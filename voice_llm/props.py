"""Wardrobe moves, backstage storage, and crafted prop recipes.

Storage is a fictional prop box. Catalog hats and glasses can always be pulled
from it. Crafted props are unique: they live on one person or back in storage.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

HAT_NAMES = ("hat", "top_hat", "beanie", "wizard_hat", "beret")
EYEWEAR_NAMES = ("glasses", "sunglasses")
PROP_NAMES = frozenset((*HAT_NAMES, *EYEWEAR_NAMES))
PROP_CATEGORIES = ("hat", "eyewear", "face")
PROP_SHAPES = ("sphere", "cylinder", "cone", "box", "torus")
STORAGE_NAME = "storage"

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
_MOVE_RE = re.compile(r"\[move(?:\s+([^\]]*))?\]", re.IGNORECASE)
_CRAFT_RE = re.compile(r"\[craft(?:\s+([^\]]*))?\]", re.IGNORECASE)
_ATTR_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\]]+))")

PROP_PROMPT = (
    "You can pass hats and glasses with a silent tag in your spoken line. "
    "Storage is the backstage box: it always has hat, top_hat, beanie, wizard_hat, beret, glasses, and sunglasses. "
    "[move prop=NAME from=WHO to=WHO] where WHO is storage, You, or a singer. "
    "prop=hat or prop=glasses takes whatever hat or eyewear they are wearing. "
    "Examples: [move prop=beret from=storage to=You] [move prop=hat from=You to=Ada] "
    "[move prop=glasses from=Bea to=storage]. "
    "Craft a new prop only when the user explicitly asks for one. Never invent one on your own. "
    "[craft name=gold_crown category=hat to=You] with category hat, eyewear, or face. "
    "Optional parts=shape:#hex:x,y,z:sx,sy,sz joined by | using sphere, cylinder, cone, box, or torus "
    "(face width about 1, +y up, +z forward). "
    "Example, only after the user asks: [craft name=gold_crown category=hat to=Ada parts=cylinder:#e2c56a:0,0.02,0:0.84,0.05,0.84|cone:#e2c56a:0,0.3,0:0.44,0.5,0.44]. "
    "Say a short line when you do it."
)


@dataclass(frozen=True)
class PropPart:
    shape: str
    color: str
    pos: tuple[float, float, float]
    scale: tuple[float, float, float]
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def as_dict(self) -> dict[str, object]:
        return {
            "shape": self.shape,
            "color": self.color,
            "pos": list(self.pos),
            "scale": list(self.scale),
            "rot": list(self.rot),
        }


@dataclass(frozen=True)
class PropSpec:
    name: str
    category: str
    parts: tuple[PropPart, ...]
    label: str

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "category": self.category,
            "label": self.label,
            "parts": [part.as_dict() for part in self.parts],
        }


@dataclass(frozen=True)
class PropMove:
    """One wardrobe change. ``summary`` is the silent stage direction."""

    kind: Literal["move", "craft"]
    prop: str
    from_target: str = STORAGE_NAME
    to_target: str = STORAGE_NAME
    category: str | None = None
    parts: tuple[PropPart, ...] = ()
    summary: str = ""


@dataclass
class Wardrobe:
    worn: dict[str, list[str]]
    storage: list[str]
    custom: dict[str, PropSpec]

    def copy(self) -> Wardrobe:
        return Wardrobe(
            {key: list(value) for key, value in self.worn.items()},
            list(self.storage),
            dict(self.custom),
        )


def empty_wardrobe(names: Sequence[str]) -> Wardrobe:
    worn = {"You": []}
    for name in names:
        worn.setdefault(name, [])
    return Wardrobe(worn, [], {})


def label_for(name: str) -> str:
    return " ".join(part.capitalize() for part in name.split("_") if part)


def category_of(prop: str, custom: Mapping[str, PropSpec] | None = None) -> str:
    if prop in HAT_NAMES:
        return "hat"
    if prop in EYEWEAR_NAMES:
        return "eyewear"
    spec = (custom or {}).get(prop)
    if spec is None:
        raise ValueError(f"unknown stage prop {prop!r}")
    return spec.category


def _generic_category(prop: str) -> str | None:
    if prop in {"hat", "hats"}:
        return "hat"
    if prop in {"glasses", "eyewear"}:
        return "eyewear"
    if prop == "face":
        return "face"
    return None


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


def _vec(raw: str, *, lo: float, hi: float) -> tuple[float, float, float]:
    parts = [item.strip() for item in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"expected x,y,z in {raw!r}")
    values = tuple(float(item) for item in parts)
    return tuple(max(lo, min(hi, value)) for value in values)  # type: ignore[return-value]


def normalize_part(
    shape: str,
    color: str,
    pos: Sequence[float],
    scale: Sequence[float],
    rot: Sequence[float] | None = None,
) -> PropPart:
    kind = shape.strip().lower()
    if kind not in PROP_SHAPES:
        raise ValueError(f"unknown prop shape {shape!r}")
    paint = color.strip()
    if not _COLOR_RE.match(paint):
        raise ValueError(f"prop color {color!r} must be #rgb or #rrggbb")
    if len(pos) != 3 or len(scale) != 3:
        raise ValueError("prop part pos and scale need 3 numbers")
    spin = tuple(rot or (0.0, 0.0, 0.0))
    if len(spin) != 3:
        raise ValueError("prop part rot needs 3 numbers")
    return PropPart(
        kind,
        paint.lower(),
        _vec(",".join(str(value) for value in pos), lo=-1.2, hi=1.2),
        _vec(",".join(str(value) for value in scale), lo=0.02, hi=1.2),
        _vec(",".join(str(value) for value in spin), lo=-3.2, hi=3.2),
    )


def parse_parts(raw: str) -> tuple[PropPart, ...]:
    """Parse ``cone:#e2c56a:0,0.34,0:0.24,0.42,0.24`` pieces joined by ``|``."""
    text = raw.strip()
    if not text:
        return ()
    parts: list[PropPart] = []
    for piece in text.split("|"):
        piece = piece.strip()
        if not piece:
            continue
        fields = piece.split(":")
        if len(fields) not in (4, 5):
            raise ValueError(f"bad prop part {piece!r}")
        rot = fields[4] if len(fields) == 5 else "0,0,0"
        parts.append(
            normalize_part(
                fields[0],
                fields[1],
                _vec(fields[2], lo=-1.2, hi=1.2),
                _vec(fields[3], lo=0.02, hi=1.2),
                _vec(rot, lo=-3.2, hi=3.2),
            )
        )
        if len(parts) > 8:
            raise ValueError("a prop can have at most 8 parts")
    return tuple(parts)


def parts_from_value(raw: object) -> tuple[PropPart, ...]:
    if raw is None or raw == "":
        return ()
    if isinstance(raw, str):
        return parse_parts(raw)
    if not isinstance(raw, Sequence):
        raise ValueError("parts must be a string or a list")
    parts: list[PropPart] = []
    for item in raw:
        if not isinstance(item, Mapping):
            raise ValueError("each prop part must be an object")
        shape = item.get("shape")
        color = item.get("color")
        pos = item.get("pos")
        scale = item.get("scale")
        rot = item.get("rot")
        if not isinstance(shape, str) or not isinstance(color, str):
            raise ValueError("prop part needs a shape and color")
        if not isinstance(pos, Sequence) or not isinstance(scale, Sequence):
            raise ValueError("prop part needs pos and scale")
        spin = rot if isinstance(rot, Sequence) else (0.0, 0.0, 0.0)
        parts.append(normalize_part(shape, color, pos, scale, spin))
        if len(parts) > 8:
            raise ValueError("a prop can have at most 8 parts")
    return tuple(parts)


def default_parts(category: str) -> tuple[PropPart, ...]:
    if category == "eyewear":
        return (
            PropPart("torus", "#e7eef8", (-0.2, 0.0, 0.06), (0.16, 0.16, 0.04)),
            PropPart("torus", "#e7eef8", (0.2, 0.0, 0.06), (0.16, 0.16, 0.04)),
            PropPart("box", "#e7eef8", (0.0, 0.0, 0.06), (0.1, 0.02, 0.02)),
        )
    if category == "face":
        return (PropPart("sphere", "#d8453a", (0.0, -0.12, 0.16), (0.1, 0.08, 0.08)),)
    # Brim and crown sit on the crown socket the same way the catalog fedora does.
    return (
        PropPart("cylinder", "#e2c56a", (0.0, 0.02, 0.0), (0.84, 0.05, 0.84)),
        PropPart("cone", "#e2c56a", (0.0, 0.30, 0.0), (0.44, 0.50, 0.44)),
    )


def _validate_name(name: str) -> str:
    cleaned = name.strip().lower()
    if not _NAME_RE.match(cleaned):
        raise ValueError(f"prop name {name!r} must be snake_case")
    if cleaned in PROP_NAMES or cleaned in {"storage", "you", "me", "hat", "glasses", "eyewear", "face"}:
        if cleaned in PROP_NAMES:
            raise ValueError(f"{cleaned} is already a catalog prop")
        raise ValueError(f"prop name {name!r} is reserved")
    return cleaned


def _validate_category(category: str) -> str:
    cleaned = category.strip().lower()
    if cleaned not in PROP_CATEGORIES:
        raise ValueError(f"unknown prop category {category!r}")
    return cleaned


def _tag_gate(buf: str, name: str) -> Literal["no", "wait", "open"]:
    """Tell a ``[move]`` / ``[craft]`` tag apart from other bracket words."""
    marker = "[" + name
    low = buf.lower()
    if low.startswith(marker):
        if len(low) == len(marker):
            return "wait"
        if low[len(marker)] not in " \t]":
            return "no"
        return "open"
    if len(low) > 1 and low.startswith("[") and marker.startswith(low):
        return "wait"
    return "no"


def prop_tag_at(buf: str) -> tuple[str, int, PropMove | None] | None:
    """Inspect a prop tag at the start of ``buf``.

    Returns ``None`` when ``buf`` is not a move or craft tag.
    ``("wait", 0, None)`` means the tag is still incomplete.
    ``("ready", end, move)`` is a closed tag. ``move`` is ``None`` when the
    attributes are not usable.
    """
    if not buf.startswith("["):
        return None
    kind: Literal["move", "craft"] | None = None
    pattern = None
    for candidate, compiled in (("move", _MOVE_RE), ("craft", _CRAFT_RE)):
        gate = _tag_gate(buf, candidate)
        if gate == "no":
            continue
        if gate == "wait":
            return ("wait", 0, None)
        kind = candidate  # type: ignore[assignment]
        pattern = compiled
        break
    if kind is None or pattern is None:
        return None
    match = pattern.match(buf)
    if match is None:
        return ("wait", 0, None)
    attrs = _parse_attrs(match.group(1))
    try:
        move = _move_from_attrs(kind, attrs)
    except ValueError:
        return ("ready", match.end(), None)
    return ("ready", match.end(), move)


def _move_from_attrs(kind: Literal["move", "craft"], attrs: Mapping[str, str]) -> PropMove:
    if kind == "move":
        prop = (attrs.get("prop") or attrs.get("item") or "").strip()
        source = (attrs.get("from") or attrs.get("from_target") or "").strip()
        dest = (attrs.get("to") or attrs.get("to_target") or "").strip()
        if not prop or not source or not dest:
            raise ValueError("move needs prop, from, and to")
        return PropMove(
            "move",
            prop,
            source,
            dest,
            summary=f"move {prop} from {source} to {dest}",
        )
    name = (attrs.get("name") or attrs.get("prop") or "").strip()
    category = (attrs.get("category") or "hat").strip()
    dest = (attrs.get("to") or attrs.get("to_target") or STORAGE_NAME).strip()
    if not name:
        raise ValueError("craft needs a name")
    parts = parse_parts(attrs.get("parts") or "")
    cleaned = _validate_name(name)
    slot = _validate_category(category)
    return PropMove(
        "craft",
        cleaned,
        STORAGE_NAME,
        dest or STORAGE_NAME,
        slot,
        parts,
        summary=f"craft {cleaned} onto {dest or STORAGE_NAME}",
    )


def move_from_arguments(arguments: Mapping[str, object]) -> PropMove:
    prop = arguments.get("prop")
    source = arguments.get("from_target")
    dest = arguments.get("to_target")
    if not isinstance(prop, str) or not isinstance(source, str) or not isinstance(dest, str):
        raise ValueError("move_stage_prop needs prop, from_target, and to_target strings")
    return _move_from_attrs(
        "move",
        {"prop": prop, "from": source, "to": dest},
    )


def craft_from_arguments(arguments: Mapping[str, object]) -> PropMove:
    name = arguments.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("craft_stage_prop needs a name")
    category = arguments.get("category", "hat")
    dest = arguments.get("to_target", STORAGE_NAME)
    if not isinstance(category, str) or not isinstance(dest, str):
        raise ValueError("craft category and to_target must be strings")
    parts = parts_from_value(arguments.get("parts"))
    cleaned = _validate_name(name)
    slot = _validate_category(category)
    return PropMove(
        "craft",
        cleaned,
        STORAGE_NAME,
        dest or STORAGE_NAME,
        slot,
        parts,
        summary=f"craft {cleaned} onto {dest or STORAGE_NAME}",
    )


def tool_call_to_tag(name: str, arguments: Mapping[str, object]) -> str:
    """Turn one tool call into the same silent tag the speech parser understands."""
    if name == "move_stage_prop":
        move = move_from_arguments(arguments)
        return f"[move prop={move.prop} from={move.from_target} to={move.to_target}]"
    if name == "craft_stage_prop":
        move = craft_from_arguments(arguments)
        tag = f"[craft name={move.prop} category={move.category} to={move.to_target}"
        if move.parts:
            rendered = "|".join(
                f"{part.shape}:{part.color}:{_fmt_vec(part.pos)}:{_fmt_vec(part.scale)}:{_fmt_vec(part.rot)}"
                for part in move.parts
            )
            tag += f" parts={rendered}"
        return tag + "]"
    raise ValueError(f"unknown prop tool {name!r}")


def tags_from_tool_calls(calls: Sequence[Mapping[str, str]]) -> str:
    tags: list[str] = []
    for call in calls:
        raw = call.get("arguments") or "{}"
        try:
            arguments = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(arguments, dict):
            continue
        try:
            tags.append(tool_call_to_tag(call.get("name") or "", arguments))
        except (ValueError, TypeError):
            continue
    return " ".join(tags)


def _fmt_vec(values: Sequence[float]) -> str:
    return ",".join(f"{value:g}" for value in values)


def prop_tool_definitions(names: Sequence[str]) -> list[dict]:
    """OpenAI tool schemas for ``move_stage_prop`` and ``craft_stage_prop``."""
    targets = [STORAGE_NAME, "You", *list(names)]
    return [
        {
            "type": "function",
            "function": {
                "name": "move_stage_prop",
                "description": (
                    "Move a hat, eyewear, or crafted prop. "
                    "from_target=storage pulls a catalog prop or a stored custom prop. "
                    "to_target=storage puts it back. prop=hat or prop=glasses takes whatever "
                    "hat or eyewear the person is wearing."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "prop": {"type": "string"},
                        "from_target": {"type": "string", "enum": targets},
                        "to_target": {"type": "string", "enum": targets},
                    },
                    "required": ["prop", "from_target", "to_target"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "craft_stage_prop",
                "description": (
                    "Create a new wearable prop and put it on to_target or into storage. "
                    "Call this only when the user explicitly asked for a new prop. "
                    "parts are optional primitives in face space (+y up, +z forward, width about 1)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "category": {"type": "string", "enum": list(PROP_CATEGORIES)},
                        "to_target": {"type": "string", "enum": targets},
                        "parts": {
                            "type": "array",
                            "maxItems": 8,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "shape": {"type": "string", "enum": list(PROP_SHAPES)},
                                    "color": {"type": "string"},
                                    "pos": {
                                        "type": "array",
                                        "items": {"type": "number"},
                                        "minItems": 3,
                                        "maxItems": 3,
                                    },
                                    "scale": {
                                        "type": "array",
                                        "items": {"type": "number"},
                                        "minItems": 3,
                                        "maxItems": 3,
                                    },
                                    "rot": {
                                        "type": "array",
                                        "items": {"type": "number"},
                                        "minItems": 3,
                                        "maxItems": 3,
                                    },
                                },
                                "required": ["shape", "color", "pos", "scale"],
                            },
                        },
                    },
                    "required": ["name", "category", "to_target"],
                },
            },
        },
    ]


def resolve_target(token: str, names: Sequence[str]) -> str:
    key = token.strip()
    if not key:
        raise ValueError("target must be a string")
    folded = key.casefold()
    if folded == STORAGE_NAME:
        return STORAGE_NAME
    if folded in {"you", "me"}:
        return "You"
    for name in names:
        if name.casefold() == folded:
            return name
    raise ValueError(f"unknown stage target {token!r}")


def format_wardrobe(wardrobe: Wardrobe, names: Sequence[str]) -> str:
    bits: list[str] = []
    for name in ("You", *names):
        worn = wardrobe.worn.get(name) or []
        bits.append(f"{name}: {', '.join(worn) if worn else '(nothing)'}")
    stored = ", ".join(wardrobe.storage) if wardrobe.storage else "(catalog only)"
    bits.append(f"storage: {stored}")
    return " | ".join(bits)


def _same(left: str, right: str) -> bool:
    return left.casefold() == right.casefold()


def _find_named(prop: str, names: Sequence[str]) -> str | None:
    for name in names:
        if _same(name, prop):
            return name
    return None


def _who_wears(wardrobe: Wardrobe, prop: str) -> str | None:
    for name, worn in wardrobe.worn.items():
        if _find_named(prop, worn) is not None:
            return name
    return None


def _strip(wardrobe: Wardrobe, person: str, prop: str) -> None:
    wardrobe.worn[person] = [item for item in wardrobe.worn.get(person, []) if item != prop]


def _take_from_person(prop: str, worn: Sequence[str], custom: Mapping[str, PropSpec]) -> str:
    exact = _find_named(prop, worn)
    if exact is not None:
        return exact
    category = _generic_category(prop.strip().lower())
    if category is None:
        raise ValueError(f"not wearing {prop}")
    for item in worn:
        if category_of(item, custom) == category:
            return item
    raise ValueError(f"not wearing a {category}")


def _equip(wardrobe: Wardrobe, person: str, prop: str) -> None:
    category = category_of(prop, wardrobe.custom)
    current = list(wardrobe.worn.get(person, []))
    for item in current:
        if item == prop:
            continue
        if category_of(item, wardrobe.custom) != category:
            continue
        if item in wardrobe.custom and item not in wardrobe.storage:
            wardrobe.storage.append(item)
    kept = [
        item
        for item in current
        if item != prop and category_of(item, wardrobe.custom) != category
    ]
    kept.append(prop)
    wardrobe.worn[person] = kept
    wardrobe.storage = [item for item in wardrobe.storage if item != prop]


def apply_prop(wardrobe: Wardrobe, move: PropMove, names: Sequence[str]) -> Wardrobe:
    """Return a new wardrobe with ``move`` applied. Raises ``ValueError`` when it cannot."""
    updated = wardrobe.copy()
    roster = list(names)
    if move.kind == "craft":
        _apply_craft(updated, move, roster)
        return updated
    if move.kind != "move":
        raise ValueError(f"unknown prop action {move.kind!r}")
    source = resolve_target(move.from_target, roster)
    dest = resolve_target(move.to_target, roster)
    if source == dest:
        raise ValueError("prop is already there")
    if source == STORAGE_NAME:
        concrete = _take_from_storage(updated, move.prop)
        updated.storage = [item for item in updated.storage if item != concrete]
    else:
        concrete = _take_from_person(move.prop, updated.worn.get(source, []), updated.custom)
        _strip(updated, source, concrete)
    if dest == STORAGE_NAME:
        if concrete in updated.custom and concrete not in updated.storage:
            updated.storage.append(concrete)
        return updated
    _equip(updated, dest, concrete)
    return updated


def _take_from_storage(wardrobe: Wardrobe, prop: str) -> str:
    catalog = _find_named(prop, (*HAT_NAMES, *EYEWEAR_NAMES))
    if catalog is not None:
        return catalog
    custom = _find_named(prop, tuple(wardrobe.custom))
    if custom is not None:
        stored = _find_named(custom, wardrobe.storage)
        if stored is not None:
            return custom
        wearer = _who_wears(wardrobe, custom)
        if wearer is not None:
            raise ValueError(f"{wearer} is wearing {custom}")
        raise ValueError(f"{custom} is not in storage")
    raise ValueError(f"unknown stage prop {prop!r}")


def _apply_craft(wardrobe: Wardrobe, move: PropMove, names: Sequence[str]) -> None:
    name = _validate_name(move.prop)
    category = _validate_category(move.category or "hat")
    dest = resolve_target(move.to_target, names)
    parts = move.parts or default_parts(category)
    wardrobe.custom[name] = PropSpec(name, category, parts, label_for(name))
    wearer = _who_wears(wardrobe, name)
    if wearer is not None:
        _strip(wardrobe, wearer, name)
    wardrobe.storage = [item for item in wardrobe.storage if item != name]
    if dest == STORAGE_NAME:
        wardrobe.storage.append(name)
        return
    _equip(wardrobe, dest, name)


def schedule_stage_prop(stage: object, mixer: object, speaker: str, move: PropMove | None, *, start_sample: int | None = None) -> None:
    """Apply ``move`` when ``speaker`` reaches the audio already queued."""
    if stage is None or move is None:
        return
    delay = 0.0
    if mixer is not None:
        queued = getattr(mixer, "enqueue_delay_seconds", None)
        latency = getattr(mixer, "output_latency", None)
        if callable(queued):
            delay = float(queued(speaker, start_sample=start_sample))
        if callable(latency):
            delay += float(latency())
    schedule = getattr(stage, "schedule_prop", None)
    if callable(schedule):
        schedule(move, delay=delay)
