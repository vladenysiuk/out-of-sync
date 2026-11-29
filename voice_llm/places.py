"""Stage backdrops. A travel tag swaps the shared photo behind the singers.

Only pictures that exist under ``voice_llm/places`` are offered. ``studio``
clears the photo and returns to the plain stage.

To add a place, drop a wide photo in ``voice_llm/places`` and append one
``(id, label, filename)`` row to ``PLACE_CATALOG`` in ``voice_llm/faces.py``.
The id is lowercase letters, digits, and underscores. The tool and the
``[travel]`` tag list only ids whose file is on disk.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

STUDIO_PLACE = "studio"
_TRAVEL_RE = re.compile(r"\[travel(?:\s+([^\]]*))?\]", re.IGNORECASE)
_ATTR_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\]]+))")


@dataclass(frozen=True)
class PlaceCue:
    """One backdrop. ``studio`` clears the photo."""

    place: str
    summary: str = ""


def available_place_ids() -> tuple[str, ...]:
    """Catalog ids whose image file is on disk, in catalog order."""
    from voice_llm.faces import place_catalog

    return tuple(str(item["id"]) for item in place_catalog() if item.get("url"))


def place_prompt() -> str:
    """Silent-tag instructions listing only backdrops the stage can show."""
    names = available_place_ids()
    listed = ", ".join(names) if names else "none"
    return (
        "You can take the group somewhere by changing the shared stage background. "
        f"Places you can travel to: {listed}. studio clears the photo and returns to the plain stage. "
        "[travel place=NAME] changes the backdrop for everyone. "
        "Examples: [travel place=tokyo] [travel place=studio]. "
        "Say a short line when you do it."
    )


def _tag_gate(buf: str, name: str) -> Literal["no", "wait", "open"]:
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


def _parse_attrs(body: str | None) -> dict[str, str]:
    attrs: dict[str, str] = {}
    if not body:
        return attrs
    for match in _ATTR_RE.finditer(body):
        attrs[match.group(1).lower()] = match.group(2) or match.group(3) or match.group(4) or ""
    return attrs


def canonical_place(name: str) -> str:
    cleaned = name.strip().lower().replace("-", "_").replace(" ", "_")
    if cleaned == STUDIO_PLACE:
        return STUDIO_PLACE
    for place_id in available_place_ids():
        if place_id.lower() == cleaned:
            return place_id
    raise ValueError(f"unknown stage place {name!r}")


def place_label(place_id: str) -> str:
    if place_id == STUDIO_PLACE:
        return "Studio"
    from voice_llm.faces import place_catalog

    for item in place_catalog():
        if item["id"] == place_id:
            return str(item["label"])
    return place_id


def place_snapshot(place_id: str) -> dict[str, str | None]:
    """JSON fields for the backdrop the stage is showing."""
    if place_id == STUDIO_PLACE:
        return {"id": STUDIO_PLACE, "label": "Studio", "url": None}
    from voice_llm.faces import place_catalog

    for item in place_catalog():
        if item["id"] == place_id and item.get("url"):
            return {"id": str(item["id"]), "label": str(item["label"]), "url": item["url"]}
    return {"id": STUDIO_PLACE, "label": "Studio", "url": None}


def travel_tag_at(buf: str) -> tuple[str, int, PlaceCue | None] | None:
    """Inspect a ``[travel]`` tag at the start of ``buf``.

    Returns ``None`` when ``buf`` is not a travel tag.
    ``("wait", 0, None)`` means the tag is still incomplete.
    ``("ready", end, cue)`` is a closed tag. ``cue`` is ``None`` when the
    place is not usable.
    """
    if not buf.startswith("["):
        return None
    gate = _tag_gate(buf, "travel")
    if gate == "no":
        return None
    if gate == "wait":
        return ("wait", 0, None)
    match = _TRAVEL_RE.match(buf)
    if match is None:
        return ("wait", 0, None)
    try:
        cue = _cue_from_attrs(_parse_attrs(match.group(1)))
    except ValueError:
        return ("ready", match.end(), None)
    return ("ready", match.end(), cue)


def _cue_from_attrs(attrs: Mapping[str, str]) -> PlaceCue:
    name = (attrs.get("place") or attrs.get("name") or "").strip()
    if not name:
        raise ValueError("travel needs a place")
    place = canonical_place(name)
    if place == STUDIO_PLACE:
        summary = "back to the studio"
    else:
        summary = f"travel to {place_label(place)}"
    return PlaceCue(place, summary)


def place_from_arguments(arguments: Mapping[str, object]) -> PlaceCue:
    name = arguments.get("place")
    if not isinstance(name, str):
        raise ValueError("travel_stage needs a place string")
    return _cue_from_attrs({"place": name})


def place_tool_call_to_tag(name: str, arguments: Mapping[str, object]) -> str:
    if name != "travel_stage":
        raise ValueError(f"unknown place tool {name!r}")
    cue = place_from_arguments(arguments)
    return f"[travel place={cue.place}]"


def place_tags_from_tool_calls(calls: Sequence[Mapping[str, str]]) -> str:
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
            tags.append(place_tool_call_to_tag(call.get("name") or "", arguments))
        except (ValueError, TypeError):
            continue
    return " ".join(tags)


def place_tool_definitions() -> list[dict]:
    """OpenAI tool schema for ``travel_stage``."""
    places = [*available_place_ids(), STUDIO_PLACE]
    return [
        {
            "type": "function",
            "function": {
                "name": "travel_stage",
                "description": (
                    "Change the shared stage background to a city, in step with your line. "
                    "Everyone is in the new place. studio clears the photo. "
                    "Only use a place the stage can show."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "place": {"type": "string", "enum": places},
                    },
                    "required": ["place"],
                },
            },
        }
    ]


def schedule_stage_place(
    stage: object,
    mixer: object,
    speaker: str,
    cue: PlaceCue | None,
    *,
    start_sample: int | None = None,
) -> None:
    """Show ``cue`` when ``speaker`` reaches the audio already queued."""
    if stage is None or cue is None:
        return
    delay = 0.0
    if mixer is not None:
        queued = getattr(mixer, "enqueue_delay_seconds", None)
        latency = getattr(mixer, "output_latency", None)
        if callable(queued):
            delay = float(queued(speaker, start_sample=start_sample))
        if callable(latency):
            delay += float(latency())
    schedule = getattr(stage, "schedule_place", None)
    if callable(schedule):
        schedule(cue.place, delay=delay)
