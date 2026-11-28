"""Chat settings: model and system prompts."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from voice_llm.provider import DEFAULT_BASE_URL, DEFAULT_MODEL

DEFAULT_PROMPTS = {
    "chat": "prompts/chat.txt",
    "voice": "prompts/system.txt",
}

DEFAULT_CHORUS_NAMES = ["Ada", "Bea", "Cal"]
DEFAULT_CHORUS_VOICES = ["Samantha", "Daniel", "Moira"]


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
    chorus_simultaneous: bool = False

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
    names, voices, simultaneous = _chorus_roster(raw.get("chorus"))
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
    )


def _chorus_roster(section: object) -> tuple[list[str], list[str], bool]:
    """Names, voices, and mode for the chorus. Lengths must match."""
    if section is None:
        return list(DEFAULT_CHORUS_NAMES), list(DEFAULT_CHORUS_VOICES), False
    if not isinstance(section, dict):
        raise ValueError("chorus must be a table")
    names = section.get("names", DEFAULT_CHORUS_NAMES)
    voices = section.get("voices", DEFAULT_CHORUS_VOICES)
    simultaneous = bool(section.get("simultaneous", False))
    if not isinstance(names, list) or not all(isinstance(item, str) and item.strip() for item in names):
        raise ValueError("chorus.names must be a list of strings")
    if not isinstance(voices, list) or not all(isinstance(item, str) and item.strip() for item in voices):
        raise ValueError("chorus.voices must be a list of strings")
    if len(names) != len(voices):
        raise ValueError("chorus.names and chorus.voices must be the same length")
    if not names:
        raise ValueError("chorus needs at least one agent")
    return list(names), list(voices), simultaneous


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
