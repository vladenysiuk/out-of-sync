"""Chat settings: model and system prompts."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from voice_llm.provider import DEFAULT_BASE_URL, DEFAULT_MODEL

DEFAULT_PROMPTS = {
    "chat": "prompts/chat.txt",
    "voice": "prompts/system.txt",
}

DEFAULT_CHORUS_NAMES = ["Ada", "Bea", "Cal"]
DEFAULT_CHORUS_VOICES = ["Samantha", "Cori", "Moira"]
DEFAULT_DIRECTOR_MODEL = DEFAULT_MODEL
DEFAULT_STAGE_PROPS = [("Ada", "hat"), ("Bea", "glasses")]
_FALLBACK_PROP_NAMES = frozenset(
    {"hat", "top_hat", "beanie", "wizard_hat", "beret", "glasses", "sunglasses"}
)
DEFAULT_STT_MODEL = "nemo-parakeet-tdt-0.6b-v2"
DEFAULT_STT_QUANTIZATION = "int8"
DEFAULT_VAD_THRESHOLD = 0.55
DEFAULT_SILENCE_MS = 550


@dataclass
class ChatConfig:
    model: str = DEFAULT_MODEL
    system_prompt: str = "chat"
    system_prompts: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PROMPTS))
    max_tokens: int = 2048
    max_turns: int = 10
    recycle: bool = False
    base_url: str = DEFAULT_BASE_URL
    config_path: Path | None = None
    chorus_names: list[str] = field(default_factory=lambda: list(DEFAULT_CHORUS_NAMES))
    chorus_voices: list[str] = field(default_factory=lambda: list(DEFAULT_CHORUS_VOICES))
    chorus_simultaneous: bool = True
    chorus_mode: Literal["channels", "turns"] = "channels"
    director_enabled: bool = True
    director_model: str = DEFAULT_DIRECTOR_MODEL
    show_notes: bool = True
    stage_enabled: bool = True
    stage_props: list[tuple[str, str]] = field(default_factory=lambda: list(DEFAULT_STAGE_PROPS))
    stage_models: list[str] | None = None
    stage_camera: bool = False
    listen_enabled: bool = False
    stt_model: str = DEFAULT_STT_MODEL
    stt_quantization: str | None = DEFAULT_STT_QUANTIZATION
    vad_threshold: float = DEFAULT_VAD_THRESHOLD
    silence_ms: int = DEFAULT_SILENCE_MS
    listen_device: str | int | None = None
    voice_processing: bool = True

    def resolve_system_prompt(self, root: Path) -> tuple[Path, str]:
        """Return the prompt file and its text.

        ``system_prompt`` is a name from ``system_prompts`` or a path to a file.
        """
        target = self.system_prompt
        if target in self.system_prompts:
            path = Path(self.system_prompts[target])
        else:
            path = Path(target)
        if not path.is_absolute():
            path = root / path
        if not path.is_file():
            known = ", ".join(sorted(self.system_prompts)) or "(none)"
            raise FileNotFoundError(
                f"System prompt {target!r} was not found at {path}. Known names: {known}."
            )
        return path, path.read_text()


def load_config(path: Path | None, root: Path) -> ChatConfig:
    """Load ``config.toml``. A missing file keeps the built-in defaults."""
    config_path = path if path is not None else root / "config.toml"
    if not config_path.is_file():
        if path is not None:
            raise FileNotFoundError(f"Config file not found: {config_path}")
        return ChatConfig()
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    prompts = raw.get("system_prompts", DEFAULT_PROMPTS)
    if not isinstance(prompts, dict) or not all(isinstance(v, str) for v in prompts.values()):
        raise ValueError("system_prompts must be a table of name = \"path\"")
    (
        names,
        voices,
        simultaneous,
        chorus_mode,
        director_enabled,
        director_model,
        show_notes,
    ) = _chorus_roster(raw.get("chorus"))
    stage_enabled, stage_props, stage_models, stage_camera = _stage_settings(raw.get("stage"))
    (
        listen_enabled,
        stt_model,
        stt_quantization,
        vad_threshold,
        silence_ms,
        listen_device,
        voice_processing,
    ) = _listen_settings(raw.get("listen"))
    return ChatConfig(
        model=str(raw.get("model", DEFAULT_MODEL)),
        system_prompt=str(raw.get("system_prompt", "chat")),
        system_prompts=dict(prompts),
        max_tokens=int(raw.get("max_tokens", 2048)),
        max_turns=int(raw.get("max_turns", 10)),
        recycle=bool(raw.get("recycle", False)),
        base_url=str(raw.get("base_url", DEFAULT_BASE_URL)),
        config_path=config_path,
        chorus_names=names,
        chorus_voices=voices,
        chorus_simultaneous=simultaneous,
        chorus_mode=chorus_mode,
        director_enabled=director_enabled,
        director_model=director_model,
        show_notes=show_notes,
        stage_enabled=stage_enabled,
        stage_props=stage_props,
        stage_models=stage_models,
        stage_camera=stage_camera,
        listen_enabled=listen_enabled,
        stt_model=stt_model,
        stt_quantization=stt_quantization,
        vad_threshold=vad_threshold,
        silence_ms=silence_ms,
        listen_device=listen_device,
        voice_processing=voice_processing,
    )


def _chorus_roster(
    section: object,
) -> tuple[list[str], list[str], bool, Literal["channels", "turns"], bool, str, bool]:
    """Names, voices, mode, director settings, and backstage visibility for the chorus."""
    if section is None:
        return (
            list(DEFAULT_CHORUS_NAMES),
            list(DEFAULT_CHORUS_VOICES),
            True,
            "channels",
            True,
            DEFAULT_DIRECTOR_MODEL,
            True,
        )
    if not isinstance(section, dict):
        raise ValueError("chorus must be a table")
    names = section.get("names", DEFAULT_CHORUS_NAMES)
    voices = section.get("voices", DEFAULT_CHORUS_VOICES)
    raw_mode = section.get("mode")
    if raw_mode is not None:
        if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in {"channels", "turns"}:
            raise ValueError('chorus.mode must be "channels" or "turns"')
        mode: Literal["channels", "turns"] = (
            "channels" if raw_mode.strip().lower() == "channels" else "turns"
        )
        simultaneous = mode == "channels"
    elif "simultaneous" in section:
        simultaneous = bool(section.get("simultaneous", False))
        mode = "channels" if simultaneous else "turns"
    else:
        simultaneous = True
        mode = "channels"
    director_enabled = bool(section.get("director", True))
    raw_director_model = section.get("director_model", DEFAULT_DIRECTOR_MODEL)
    if not isinstance(raw_director_model, str) or not raw_director_model.strip():
        raise ValueError("chorus.director_model must be a non-empty string")
    director_model = raw_director_model.strip()
    show_notes = bool(section.get("show_notes", True))
    if not isinstance(names, list) or not all(isinstance(item, str) and item.strip() for item in names):
        raise ValueError("chorus.names must be a list of strings")
    if not isinstance(voices, list) or not all(isinstance(item, str) and item.strip() for item in voices):
        raise ValueError("chorus.voices must be a list of strings")
    if len(names) != len(voices):
        raise ValueError("chorus.names and chorus.voices must be the same length")
    if not names:
        raise ValueError("chorus needs at least one agent")
    return list(names), list(voices), simultaneous, mode, director_enabled, director_model, show_notes


def _stage_settings(section: object) -> tuple[bool, list[tuple[str, str]], list[str] | None, bool]:
    """Whether the browser stage opens, the accessories each singer wears, optional VRM models, and the webcam mirror."""
    if section is None:
        return True, list(DEFAULT_STAGE_PROPS), None, False
    if not isinstance(section, dict):
        raise ValueError("stage must be a table")
    enabled = bool(section.get("enabled", True))
    props = (
        list(DEFAULT_STAGE_PROPS)
        if "props" not in section
        else _stage_props(section.get("props"))
    )
    models = _stage_models(section.get("models")) if "models" in section else None
    return enabled, props, models, bool(section.get("camera", False))


def _stage_models(raw: object) -> list[str]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("stage.models must be a non-empty list of strings")
    models: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("stage.models entries must be non-empty strings")
        models.append(item.strip())
    return models


def _is_valid_stage_prop(prop: object) -> bool:
    if not isinstance(prop, str):
        return False
    if prop in _FALLBACK_PROP_NAMES:
        return True
    try:
        from voice_llm.faces import PROP_NAMES

        return prop in PROP_NAMES
    except Exception:
        return False


def _stage_props(raw: object) -> list[tuple[str, str]]:
    if not isinstance(raw, list):
        raise ValueError("stage.props must be a list of tables")
    entries: list[tuple[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("stage.props entries must be tables")
        name = item.get("name")
        prop = item.get("prop")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("stage.props name must be a string")
        if not _is_valid_stage_prop(prop):
            raise ValueError(f"unknown stage prop {prop!r}")
        entries.append((name, prop))
    return entries


def _listen_settings(
    section: object,
) -> tuple[bool, str, str | None, float, int, str | int | None, bool]:
    """Microphone VAD and ONNX STT settings for Chorus."""
    if section is None:
        return (
            False,
            DEFAULT_STT_MODEL,
            DEFAULT_STT_QUANTIZATION,
            DEFAULT_VAD_THRESHOLD,
            DEFAULT_SILENCE_MS,
            None,
            True,
        )
    if not isinstance(section, dict):
        raise ValueError("listen must be a table")
    enabled = bool(section.get("enabled", False))
    model = str(section.get("model", DEFAULT_STT_MODEL)).strip()
    if not model:
        raise ValueError("listen.model must be a non-empty string")
    raw_quant = section.get("quantization", DEFAULT_STT_QUANTIZATION)
    if raw_quant is None:
        quantization = None
    else:
        quant_str = str(raw_quant).strip()
        quantization = None if quant_str.lower() in {"", "none"} else quant_str
    vad_threshold = float(section.get("vad_threshold", DEFAULT_VAD_THRESHOLD))
    if not (0.0 < vad_threshold < 1.0):
        raise ValueError("listen.vad_threshold must be between 0 and 1")
    silence_ms = int(section.get("silence_ms", DEFAULT_SILENCE_MS))
    if silence_ms <= 0:
        raise ValueError("listen.silence_ms must be positive")
    device = section.get("device")
    if device is not None and not isinstance(device, (str, int)):
        raise ValueError("listen.device must be a device name or integer index")
    if isinstance(device, str) and not device.strip():
        device = None
    voice_processing = bool(section.get("voice_processing", True))
    return enabled, model, quantization, vad_threshold, silence_ms, device, voice_processing


def apply_overrides(
    config: ChatConfig,
    *,
    model: str | None = None,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
) -> ChatConfig:
    if model is not None:
        config.model = model
    if system_prompt is not None:
        config.system_prompt = system_prompt
    if max_tokens is not None:
        config.max_tokens = max_tokens
    return config
