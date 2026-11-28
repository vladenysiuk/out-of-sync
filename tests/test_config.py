import tomllib
from pathlib import Path

import pytest

from voice_llm.config import apply_overrides, load_config
from voice_llm.chat import parse_args


def test_load_repo_config_selects_named_prompt():
    root = Path(__file__).resolve().parents[1]
    config_path = root / "config.toml"
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)
    config = load_config(config_path, root)
    path, text = config.resolve_system_prompt(root)
    assert config.model == raw["model"]
    assert config.max_tokens == raw["max_tokens"]
    assert config.max_turns == raw["max_turns"]
    prompt_name = raw["system_prompt"]
    assert path == root / raw["system_prompts"][prompt_name]
    assert text == path.read_text()


def test_system_prompt_can_be_a_path(tmp_path: Path):
    prompt = tmp_path / "custom.txt"
    prompt.write_text("Be brief.")
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        f'model = "other-model"\nsystem_prompt = "{prompt}"\n'
    )
    config = load_config(config_file, tmp_path)
    path, text = config.resolve_system_prompt(tmp_path)
    assert config.model == "other-model"
    assert path == prompt
    assert text == "Be brief."


def test_chorus_roster_defaults_and_rejects_a_mismatch(tmp_path: Path):
    missing = tmp_path / "plain.toml"
    missing.write_text('model = "m"\n')
    config = load_config(missing, tmp_path)
    assert config.chorus_names == ["Ada", "Bea", "Cal"]
    assert config.chorus_voices == ["Samantha", "Daniel", "Moira"]

    roster = tmp_path / "roster.toml"
    roster.write_text(
        '[chorus]\nnames = ["Ann", "Bo"]\nvoices = ["Samantha", "Daniel"]\n'
    )
    loaded = load_config(roster, tmp_path)
    assert loaded.chorus_names == ["Ann", "Bo"]
    assert loaded.chorus_voices == ["Samantha", "Daniel"]

    mismatch = tmp_path / "mismatch.toml"
    mismatch.write_text('[chorus]\nnames = ["Ann"]\nvoices = ["Samantha", "Daniel"]\n')
    with pytest.raises(ValueError, match="same length"):
        load_config(mismatch, tmp_path)


def test_cli_overrides_model_and_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    prompt = tmp_path / "alt.txt"
    prompt.write_text("Sing more.")
    monkeypatch.chdir(tmp_path)
    config = parse_args(["--model", "llama-3.1-8b", "--system", str(prompt), "--max-tokens", "128"])
    path, text = config.resolve_system_prompt(tmp_path)
    assert config.model == "llama-3.1-8b"
    assert config.max_tokens == 128
    assert path == prompt
    assert text == "Sing more."
    overridden = apply_overrides(config, system_prompt="chat")
    assert overridden.system_prompt == "chat"
