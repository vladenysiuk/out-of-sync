"""Body-motion tags and tools, played in step with the spoken line.

Only clips that exist under ``voice_llm/motions`` are offered, plus screen
effects such as a cat flying across the stage. ``rest`` stops the current
clip and returns the singer to the standing pose.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

REST_MOTION = "rest"
MAX_MOTION_SPEED = 4.0
_BACKWARD = frozenset({"back", "backward", "backwards", "reverse", "rev"})
_FORWARD = frozenset({"forward", "forwards", "fwd"})
_MOTION_RE = re.compile(r"\[motion(?:\s+([^\]]*))?\]", re.IGNORECASE)
_ATTR_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|([^\s\]]+))")


@dataclass(frozen=True)
class MotionCue:
    """One body clip. An empty ``target`` means the singer who is speaking.

    ``speed`` is the playback rate. Positive plays forward, negative plays
    backward. ``1`` is the clip's authored speed.
    """

    motion: str
    target: str = ""
    summary: str = ""
    speed: float = 1.0


def available_motion_ids() -> tuple[str, ...]:
    """Clip ids whose ``.vrma`` file is on disk, then screen effects, in catalog order."""
    from voice_llm.faces import motion_catalog

    return tuple(
        str(item["id"])
        for item in motion_catalog()
        if item.get("url") or item.get("kind") == "effect"
    )


def motion_prompt() -> str:
    """Silent-tag instructions listing only motions the stage can play."""
    names = available_motion_ids()
    listed = ", ".join(names) if names else "none"
    return (
        "You can play a body motion with a silent tag in your spoken line. "
        f"Motions you can play: {listed}. rest stops the motion and stands still. "
        "nyancat sends a cat flying across the screen and leaves the body pose alone. "
        "Use a motion often whenever the moment fits: wave or peace for a greeting, "
        "shoot for a joke or a point, spin or pose for a flourish, squat for effort or exercise, "
        "dance while a song or a celebration is going, walk when someone arrives or leaves, "
        "idle while you are listening or waiting, and rest when the bit is over. "
        "Put the tag in the same line as the words it belongs to. "
        "Skip a motion on a neutral line that does not call for one. "
        "[motion name=NAME] plays it forward on yourself at normal speed. "
        "[motion name=NAME to=WHO] plays it on a singer or all. "
        "speed=NUMBER sets the rate: positive plays forward, negative plays backward. "
        "1 is normal, 2 is twice as fast, -1 is normal speed in reverse. "
        "dir=back or dir=forward sets the direction and speed stays a positive rate. "
        "Examples: [motion name=dance] [motion name=walk to=Bea speed=2] "
        "[motion name=dance speed=-1] [motion name=walk dir=back] [motion name=rest]. "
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


def playback_speed(value: object = None, direction: str = "") -> float:
    """Signed playback rate. Positive is forward, negative is backward."""
    if value is None or value == "":
        speed = 1.0
    elif isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError("motion speed must be a number")
    else:
        try:
            speed = float(value)
        except ValueError:
            raise ValueError(f"motion speed must be a number, got {value!r}") from None
    way = direction.strip().lower()
    if way in _BACKWARD:
        speed = -abs(speed)
    elif way in _FORWARD:
        speed = abs(speed)
    elif way:
        raise ValueError(f"unknown motion direction {direction!r}")
    if not math.isfinite(speed) or speed == 0.0 or abs(speed) > MAX_MOTION_SPEED:
        raise ValueError(f"motion speed must be a non-zero number from -{MAX_MOTION_SPEED:g} to {MAX_MOTION_SPEED:g}")
    return speed


def _speed_phrase(speed: float) -> str:
    if speed == 1.0:
        return ""
    rate = f"{abs(speed):g}"
    if speed < 0:
        return " backward" if abs(speed) == 1.0 else f" backward x{rate}"
    return f" x{rate}"


def _cue_from_attrs(attrs: Mapping[str, str]) -> MotionCue:
    name = (attrs.get("name") or attrs.get("motion") or "").strip()
    if not name:
        raise ValueError("motion needs a name")
    motion = _canonical_motion(name)
    target = (attrs.get("to") or attrs.get("to_target") or "").strip()
    if target.lower() == "all":
        target = "all"
    speed = 1.0
    summary = "rest" if motion == REST_MOTION else motion
    if motion != REST_MOTION:
        speed = playback_speed(
            attrs.get("speed") or attrs.get("rate") or None,
            attrs.get("dir") or attrs.get("direction") or "",
        )
        summary = f"{summary}{_speed_phrase(speed)}"
    if target:
        summary = f"{summary} on {target}"
    return MotionCue(motion, target, summary, speed)


def motion_from_arguments(arguments: Mapping[str, object]) -> MotionCue:
    name = arguments.get("motion")
    target = arguments.get("to_target")
    if not isinstance(name, str) or not isinstance(target, str):
        raise ValueError("play_stage_motion needs motion and to_target strings")
    attrs: dict[str, str] = {"name": name, "to": target}
    speed = arguments.get("speed")
    if speed is not None and speed != "":
        if isinstance(speed, bool) or not isinstance(speed, (int, float, str)):
            raise ValueError("play_stage_motion speed must be a number")
        attrs["speed"] = str(speed)
    direction = arguments.get("direction")
    if direction is not None and direction != "":
        if not isinstance(direction, str):
            raise ValueError("play_stage_motion direction must be a string")
        attrs["dir"] = direction
    return _cue_from_attrs(attrs)


def motion_tag(cue: MotionCue) -> str:
    """The silent tag that plays ``cue``."""
    parts = [f"name={cue.motion}"]
    if cue.target:
        parts.append(f"to={cue.target}")
    if cue.motion != REST_MOTION and cue.speed != 1.0:
        parts.append(f"speed={cue.speed:g}")
    return "[motion " + " ".join(parts) + "]"


def motion_tool_call_to_tag(name: str, arguments: Mapping[str, object]) -> str:
    if name != "play_stage_motion":
        raise ValueError(f"unknown motion tool {name!r}")
    return motion_tag(motion_from_arguments(arguments))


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
                    "speed is the playback rate: positive plays forward, negative plays backward. "
                    "1 is normal speed, 2 is twice as fast, -1 is normal speed in reverse. "
                    "direction sets the way it plays; when you set it, speed is a positive rate. "
                    "Only use a motion the stage can play."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "motion": {"type": "string", "enum": motions},
                        "to_target": {"type": "string", "enum": targets},
                        "speed": {
                            "type": "number",
                            "minimum": -MAX_MOTION_SPEED,
                            "maximum": MAX_MOTION_SPEED,
                            "description": (
                                "Playback rate. Positive plays forward, negative plays backward. "
                                "Omit for normal forward speed."
                            ),
                        },
                        "direction": {
                            "type": "string",
                            "enum": ["forward", "backward"],
                            "description": "Play the clip forward or backward. Omit for forward.",
                        },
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
        schedule((cue.target or speaker).strip(), cue.motion, delay=delay, speed=cue.speed)
