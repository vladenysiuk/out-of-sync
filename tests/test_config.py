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
    assert config.provider == raw["provider"]
    assert config.model == raw["providers"][config.provider]["model"]
    assert config.director_model == raw["providers"][config.provider]["director_model"]
    assert config.max_tokens == raw["max_tokens"]
    assert config.debug is False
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
    assert config.chorus_voices == ["Samantha", "Cori", "Moira"]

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


def test_provider_profiles_keep_their_own_models(tmp_path: Path):
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        "\n".join(
            [
                'provider = "openai"',
                "",
                "[providers.cheaper]",
                'model = "gpt-6.2-sol"',
                'director_model = "gpt-6.2-sol"',
                "",
                "[providers.openai]",
                'model = "gpt-4.1-mini"',
                'director_model = "gpt-4.1"',
                "",
            ]
        )
    )
    config = load_config(config_file, tmp_path)
    assert config.provider == "openai"
    assert config.model == "gpt-4.1-mini"
    assert config.director_model == "gpt-4.1"
    assert config.base_url == "https://api.openai.com/v1"
    assert config.endpoints["cheaper"].model == "gpt-6.2-sol"
    assert config.endpoints["cheaper"].base_url == "https://api.cheaperinference.com/v1"


def test_legacy_model_overrides_only_the_active_provider(tmp_path: Path):
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        "\n".join(
            [
                'provider = "openai"',
                'model = "legacy-id"',
                'base_url = "https://example.test/v1"',
                "",
                "[chorus]",
                'director_model = "legacy-director"',
                "",
                "[providers.cheaper]",
                'model = "stay-cheaper"',
                'director_model = "stay-director"',
            ]
        )
    )
    config = load_config(config_file, tmp_path)
    assert config.model == "legacy-id"
    assert config.director_model == "legacy-director"
    assert config.base_url == "https://example.test/v1"
    assert config.endpoints["cheaper"].model == "stay-cheaper"
    assert config.endpoints["cheaper"].director_model == "stay-director"


def test_cli_switches_provider_then_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    baseline = parse_args([])
    switched = parse_args(["--provider", "openai"])
    assert switched.provider == "openai"
    assert switched.model == baseline.endpoints["openai"].model
    assert switched.endpoints["cheaper"].model == baseline.endpoints["cheaper"].model

    pinned = parse_args(["--provider", "openai", "--model", "gpt-4.1"])
    assert pinned.provider == "openai"
    assert pinned.model == "gpt-4.1"
    assert pinned.endpoints["cheaper"].model == baseline.endpoints["cheaper"].model


def test_open_provider_falls_back_with_the_other_profiles_model(tmp_path: Path):
    env = tmp_path / "hosts.env"
    env.write_text("API_CHEAPER_INFERENCE=cheap\nAPI_OPENAI=oai\n")
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        "\n".join(
            [
                'provider = "cheaper"',
                "[providers.cheaper]",
                'model = "sol"',
                'director_model = "sol-director"',
                "[providers.openai]",
                'model = "gpt-4.1-mini"',
                'director_model = "gpt-4.1"',
            ]
        )
    )
    config = load_config(config_file, tmp_path)
    provider = config.open_provider(env, director=True)
    assert provider.name == "cheaper-inference"
    assert provider.model == "sol-director"
    assert provider.token_param == "max_tokens"
    assert provider.thinking_extra_body is None
    assert provider.fallback is not None
    assert provider.fallback.name == "openai"
    assert provider.fallback.model == "gpt-4.1"
    assert provider.fallback.token_param == "max_tokens"
    assert provider.fallback.thinking_extra_body is None
    assert provider.fallback.request_kwargs() == {"stream_options": {"include_usage": True}}
    assert provider.completion_kwargs(8)["reasoning_effort"] == "none"
    assert provider.fallback.completion_kwargs(8)["reasoning_effort"] == "none"

    openai_only = tmp_path / "openai.env"
    openai_only.write_text("API_OPENAI=oai\n")
    config.provider = "openai"
    alone = config.open_provider(openai_only)
    assert alone.name == "openai"
    assert alone.model == "gpt-4.1-mini"
    assert alone.fallback is None
    assert "reasoning_effort" not in alone.completion_kwargs(8)

    with pytest.raises(RuntimeError, match="API_CHEAPER_INFERENCE"):
        config.provider = "cheaper"
        config.open_provider(openai_only)


def test_openai_gpt6_director_sends_low_reasoning_effort(tmp_path: Path):
    env = tmp_path / "hosts.env"
    env.write_text("API_OPENAI=oai\n")
    config_file = tmp_path / "config.toml"
    config_file.write_text(
        "\n".join(
            [
                'provider = "openai"',
                "[providers.openai]",
                'model = "gpt-6.2-sol"',
                'director_model = "gpt-6.2-sol"',
            ]
        )
    )
    director = load_config(config_file, tmp_path).open_provider(env, director=True)
    assert director.completion_kwargs(8)["reasoning_effort"] == "low"
    singer = load_config(config_file, tmp_path).open_provider(env, director=False)
    assert "reasoning_effort" not in singer.completion_kwargs(8)
