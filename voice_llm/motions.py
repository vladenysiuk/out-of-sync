"""Body-motion tags and tools, played in step with the spoken line.

Only clips that exist under ``voice_llm/motions`` are offered. ``rest`` stops
the current clip and returns the singer to the standing pose.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

REST_MOTION = "rest"
_MOTION_RE = re.compile(r"\[motion(?:\s+([^\]]*))?\]", re.IGNORECASE)
_ATTR_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\]]+))")


@dataclass(frozen=True)
class MotionCue:
    """One body clip. An empty ``target`` means the singer who is speaking."""

    motion: str
    target: str = ""
    summary: str = ""


def available_motion_ids() -> tuple[str, ...]:
    """Catalog ids whose ``.vrma`` file is on disk, in catalog order."""
    from voice_llm.faces import motion_catalog

    return tuple(str(item["id"]) for item in motion_catalog() if item.get("url"))


def motion_prompt() -> str:
    """Silent-tag instructions listing only motions the stage can play."""
    names = available_motion_ids()
    listed = ", ".join(names) if names else "none"
    return (
        "You can play a body motion with a silent tag in your spoken line. "
        f"Motions you can play: {listed}. rest stops the motion and stands still. "
        "[motion name=NAME] plays it on yourself. "
        "[motion name=NAME to=WHO] plays it on a singer or all. "
        "Examples: [motion name=dance] [motion name=walk to=Bea] [motion name=rest]. "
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


def _canonical_motion(name: str) -> str:
    cleaned = name.strip().lower()
    if cleaned == REST_MOTION:
        return REST_MOTION
    for motion_id in available_motion_ids():
        if motion_id.lower() == cleaned:
            return motion_id
    raise ValueError(f"unknown stage motion {name!r}")


def motion_tag_at(buf: str) -> tuple[str, int, MotionCue | None] | None:
    """Inspect a ``[motion]`` tag at the start of ``buf``.

    Returns ``None`` when ``buf`` is not a motion tag.
    ``("wait", 0, None)`` means the tag is still incomplete.
    ``("ready", end, cue)`` is a closed tag. ``cue`` is ``None`` when the
    attributes are not usable.
    """
    if not buf.startswith("["):
        return None
    gate = _tag_gate(buf, "motion")
    if gate == "no":
        return None
    if gate == "wait":
        return ("wait", 0, None)
    match = _MOTION_RE.match(buf)
    if match is None:
        return ("wait", 0, None)
    try:
        cue = _cue_from_attrs(_parse_attrs(match.group(1)))
    except ValueError:
        return ("ready", match.end(), None)
    return ("ready", match.end(), cue)


def _cue_from_attrs(attrs: Mapping[str, str]) -> MotionCue:
    name = (attrs.get("name") or attrs.get("motion") or "").strip()
    if not name:
        raise ValueError("motion needs a name")
    motion = _canonical_motion(name)
    target = (attrs.get("to") or attrs.get("to_target") or "").strip()
    if target.lower() == "all":
        target = "all"
    summary = "rest" if motion == REST_MOTION else motion
    if target:
        summary = f"{summary} on {target}"
    return MotionCue(motion, target, summary)


def motion_from_arguments(arguments: Mapping[str, object]) -> MotionCue:
    name = arguments.get("motion")
    target = arguments.get("to_target")
    if not isinstance(name, str) or not isinstance(target, str):
        raise ValueError("play_stage_motion needs motion and to_target strings")
    return _cue_from_attrs({"name": name, "to": target})


def motion_tool_call_to_tag(name: str, arguments: Mapping[str, object]) -> str:
    if name != "play_stage_motion":
        raise ValueError(f"unknown motion tool {name!r}")
    cue = motion_from_arguments(arguments)
    if cue.target:
        return f"[motion name={cue.motion} to={cue.target}]"
    return f"[motion name={cue.motion}]"


def motion_tags_from_tool_calls(calls: Sequence[Mapping[str, str]]) -> str:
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
            tags.append(motion_tool_call_to_tag(call.get("name") or "", arguments))
        except (ValueError, TypeError):
            continue
    return " ".join(tags)


def motion_tool_definitions(names: Sequence[str]) -> list[dict]:
    """OpenAI tool schema for ``play_stage_motion``."""
    motions = [*available_motion_ids(), REST_MOTION]
    targets = [*list(names), "all"]
    return [
        {
            "type": "function",
            "function": {
                "name": "play_stage_motion",
                "description": (
                    "Play a body motion on a singer, in step with your line. "
                    "rest stops the motion and stands still. "
                    "Only use a motion the stage can play."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "motion": {"type": "string", "enum": motions},
                        "to_target": {"type": "string", "enum": targets},
                    },
                    "required": ["motion", "to_target"],
                },
            },
        }
    ]


def schedule_stage_motion(
    stage: object,
    mixer: object,
    speaker: str,
    cue: MotionCue | None,
    *,
    start_sample: int | None = None,
) -> None:
    """Play ``cue`` when ``speaker`` reaches the audio already queued."""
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
    schedule = getattr(stage, "schedule_motion", None)
    if callable(schedule):
        schedule((cue.target or speaker).strip(), cue.motion, delay=delay)
