"""Chat settings: model and system prompts."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from voice_llm.provider import SPECS, Provider, director_reasoning_effort, load_api_key, make_provider

DEFAULT_PROMPTS = {
    "chat": "prompts/chat.txt",
    "voice": "prompts/system.txt",
}

DEFAULT_CHORUS_NAMES = ["Ada", "Bea", "Cal"]
DEFAULT_CHORUS_VOICES = ["Samantha", "Cori", "Moira"]
DEFAULT_PROVIDER = "cheaper"
DEFAULT_STAGE_PORT = 7860
DEFAULT_STAGE_PROPS = [("Ada", "hat"), ("Bea", "glasses")]
_FALLBACK_PROP_NAMES = frozenset(
    {"hat", "top_hat", "beanie", "wizard_hat", "beret", "glasses", "sunglasses"}
)
DEFAULT_STT_MODEL = "nemo-parakeet-tdt-0.6b-v2"
DEFAULT_STT_QUANTIZATION = "int8"
DEFAULT_VAD_THRESHOLD = 0.55
DEFAULT_SILENCE_MS = 550


@dataclass
class EndpointConfig:
    """Model ids and base URL for one provider profile."""

    model: str
    director_model: str
    base_url: str


def default_endpoints() -> dict[str, EndpointConfig]:
    return {
        name: EndpointConfig(
            model=spec.default_model,
            director_model=spec.default_director_model,
            base_url=spec.base_url,
        )
        for name, spec in SPECS.items()
    }


@dataclass
class ChatConfig:
    provider: str = DEFAULT_PROVIDER
    endpoints: dict[str, EndpointConfig] = field(default_factory=default_endpoints)
    system_prompt: str = "chat"
    system_prompts: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PROMPTS))
    max_tokens: int = 2048
    max_turns: int = 10
    recycle: bool = False
    config_path: Path | None = None
    chorus_names: list[str] = field(default_factory=lambda: list(DEFAULT_CHORUS_NAMES))
    chorus_voices: list[str] = field(default_factory=lambda: list(DEFAULT_CHORUS_VOICES))
    chorus_simultaneous: bool = True
    chorus_mode: Literal["channels", "turns"] = "channels"
    director_enabled: bool = True
    show_notes: bool = True
    debug: bool = False
    stage_enabled: bool = True
    stage_port: int = DEFAULT_STAGE_PORT
    stage_props: list[tuple[str, str]] = field(default_factory=lambda: list(DEFAULT_STAGE_PROPS))
    stage_models: list[str] | None = None
    stage_camera: bool = False
    stage_gestures: bool = False
    stage_place: str = "studio"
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

    @property
    def model(self) -> str:
        return self.endpoints[self.provider].model

    @model.setter
    def model(self, value: str) -> None:
        self.endpoints[self.provider].model = value

    @property
    def director_model(self) -> str:
        return self.endpoints[self.provider].director_model

    @director_model.setter
    def director_model(self, value: str) -> None:
        self.endpoints[self.provider].director_model = value

    @property
    def base_url(self) -> str:
        return self.endpoints[self.provider].base_url

    @base_url.setter
    def base_url(self, value: str) -> None:
        self.endpoints[self.provider].base_url = value

    def open_provider(self, env_path: Path, *, director: bool = False) -> Provider:
        """Build the active profile. The other profile is the one-shot first-token fallback.

        A missing key for the fallback leaves ``fallback`` empty. A missing key
        for the active profile still raises.
        """
        primary = self._provider(self.provider, env_path, director=director)
        for name in self.endpoints:
            if name == self.provider:
                continue
            try:
                primary.fallback = self._provider(name, env_path, director=director)
            except RuntimeError:
                primary.fallback = None
            break
        return primary

    def _provider(self, name: str, env_path: Path, *, director: bool) -> Provider:
        endpoint = self.endpoints[name]
        model = endpoint.director_model if director else endpoint.model
        return make_provider(
            name,
            load_api_key(env_path, SPECS[name].key_env),
            model=model,
            base_url=endpoint.base_url,
            reasoning_effort=director_reasoning_effort(name, model) if director else None,
        )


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
    provider, endpoints = _provider_settings(raw, director_model)
    (
        stage_enabled,
        stage_port,
        stage_props,
        stage_models,
        stage_camera,
        stage_gestures,
        stage_place,
    ) = _stage_settings(raw.get("stage"))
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
        provider=provider,
        endpoints=endpoints,
        system_prompt=str(raw.get("system_prompt", "chat")),
        system_prompts=dict(prompts),
        max_tokens=int(raw.get("max_tokens", 2048)),
        max_turns=int(raw.get("max_turns", 10)),
        recycle=bool(raw.get("recycle", False)),
        config_path=config_path,
        chorus_names=names,
        chorus_voices=voices,
        chorus_simultaneous=simultaneous,
        chorus_mode=chorus_mode,
        director_enabled=director_enabled,
        show_notes=show_notes,
        debug=bool(raw.get("debug", False)),
        stage_enabled=stage_enabled,
        stage_port=stage_port,
        stage_props=stage_props,
        stage_models=stage_models,
        stage_camera=stage_camera,
        stage_gestures=stage_gestures,
        stage_place=stage_place,
        listen_enabled=listen_enabled,
        stt_model=stt_model,
        stt_quantization=stt_quantization,
        vad_threshold=vad_threshold,
        silence_ms=silence_ms,
        listen_device=listen_device,
        voice_processing=voice_processing,
    )


def _provider_settings(
    raw: dict,
    director_model: str | None,
) -> tuple[str, dict[str, EndpointConfig]]:
    """Active provider plus each profile's models.

    A top-level ``model`` or ``base_url``, and ``chorus.director_model``, override
    the active profile only. Other profiles keep the ids they will use as fallback.
    """
    endpoints = default_endpoints()
    table = raw.get("providers", {})
    if table is None:
        table = {}
    if not isinstance(table, dict):
        raise ValueError("providers must be a table")
    for name, section in table.items():
        if name not in endpoints:
            known = ", ".join(sorted(endpoints))
            raise ValueError(f"unknown provider {name!r}. Known providers: {known}.")
        if not isinstance(section, dict):
            raise ValueError(f"providers.{name} must be a table")
        endpoint = endpoints[name]
        if "model" in section:
            endpoint.model = _required_text(section["model"], f"providers.{name}.model")
        if "director_model" in section:
            endpoint.director_model = _required_text(
                section["director_model"], f"providers.{name}.director_model"
            )
        if "base_url" in section:
            endpoint.base_url = _required_text(section["base_url"], f"providers.{name}.base_url")
    provider = str(raw.get("provider", DEFAULT_PROVIDER)).strip().lower()
    if provider not in endpoints:
        known = ", ".join(sorted(endpoints))
        raise ValueError(f"unknown provider {provider!r}. Known providers: {known}.")
    active = endpoints[provider]
    if "model" in raw:
        active.model = _required_text(raw["model"], "model")
    if "base_url" in raw:
        active.base_url = _required_text(raw["base_url"], "base_url")
    if director_model is not None:
        active.director_model = director_model
    return provider, endpoints


def _required_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _chorus_roster(
    section: object,
) -> tuple[list[str], list[str], bool, Literal["channels", "turns"], bool, str | None, bool]:
    """Names, voices, mode, director settings, and backstage visibility for the chorus.

    The director-model entry is ``None`` unless ``chorus.director_model`` is set.
    That key overrides the active provider only.
    """
    if section is None:
        return (
            list(DEFAULT_CHORUS_NAMES),
            list(DEFAULT_CHORUS_VOICES),
            True,
            "channels",
            True,
            None,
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
    director_model: str | None = None
    if "director_model" in section:
        director_model = _required_text(section["director_model"], "chorus.director_model")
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


def _stage_settings(
    section: object,
) -> tuple[bool, int, list[tuple[str, str]], list[str] | None, bool, bool, str]:
    """Stage page, port, props, models, webcam, hand gestures, and opening backdrop."""
    if section is None:
        return True, DEFAULT_STAGE_PORT, list(DEFAULT_STAGE_PROPS), None, False, False, "studio"
    if not isinstance(section, dict):
        raise ValueError("stage must be a table")
    enabled = bool(section.get("enabled", True))
    raw_port = section.get("port", DEFAULT_STAGE_PORT)
    if isinstance(raw_port, bool) or not isinstance(raw_port, int) or not (0 <= raw_port <= 65535):
        raise ValueError("stage.port must be an integer between 0 and 65535")
    props = (
        list(DEFAULT_STAGE_PROPS)
        if "props" not in section
        else _stage_props(section.get("props"))
    )
    models = _stage_models(section.get("models")) if "models" in section else None
    gestures = bool(section.get("gestures", False))
    place = _stage_place(section.get("place", "studio"))
    return enabled, int(raw_port), props, models, bool(section.get("camera", False)), gestures, place


def _stage_place(raw: object) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("stage.place must be a non-empty string")
    from voice_llm.places import canonical_place

    try:
        return canonical_place(raw)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc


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
    provider: str | None = None,
    model: str | None = None,
    director_model: str | None = None,
    system_prompt: str | None = None,
    max_tokens: int | None = None,
) -> ChatConfig:
    if provider is not None:
        name = provider.strip().lower()
        if name not in config.endpoints:
            known = ", ".join(sorted(config.endpoints))
            raise ValueError(f"unknown provider {name!r}. Known providers: {known}.")
        config.provider = name
    if model is not None:
        config.model = model
    if director_model is not None:
        config.director_model = director_model
    if system_prompt is not None:
        config.system_prompt = system_prompt
    if max_tokens is not None:
        config.max_tokens = max_tokens
    return config
