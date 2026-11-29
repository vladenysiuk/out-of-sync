"""Provider flags and the shared AsyncOpenAI client."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import httpx2
from openai import AsyncOpenAI

DEFAULT_BASE_URL = "https://api.cheaperinference.com/v1"
DEFAULT_MODEL = "qwen-3-14b"
OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_MODEL = "gpt-4.1-mini"


@dataclass
class Provider:
    """One OpenAI-compatible endpoint.

    ``include_stream_usage`` gates ``stream_options.include_usage``.
    ``disable_thinking`` sends ``thinking_extra_body`` so reasoning models
    do not spend the first tokens on hidden thinking.
    """

    name: str
    base_url: str
    api_key: str
    model: str
    include_stream_usage: bool = True
    disable_thinking: bool = True
    thinking_extra_body: dict | None = None
    # gpt-4.1 and the Cheaper Inference gateway take max_tokens.
    # OpenAI gpt-5, gpt-6, and o-series reject it.
    token_param: str = "max_tokens"
    # Director calls set this so a reasoning model answers with JSON immediately.
    # Singers leave it unset. OpenAI gpt-5, gpt-6, and o-series reject "none";
    # those directors use "low". A gateway that rejects the field is retried without it.
    reasoning_effort: str | None = None
    fallback: Provider | None = field(default=None, repr=False)

    def request_kwargs(self) -> dict:
        kwargs: dict = {}
        if self.include_stream_usage:
            kwargs["stream_options"] = {"include_usage": True}
        if self.disable_thinking and self.thinking_extra_body:
            kwargs["extra_body"] = dict(self.thinking_extra_body)
        return kwargs

    def completion_kwargs(self, max_tokens: int | None) -> dict:
        """Stream options, thinking flags, and this provider's token-limit field."""
        kwargs = self.request_kwargs()
        if max_tokens is not None:
            kwargs[self.token_param] = max_tokens
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        return kwargs


# Qwen ignores enable_thinking unless the chat template is told as well.
# Other Cheaper Inference models reject enable_thinking as an unknown parameter.
_QWEN_THINKING_OFF = {
    "enable_thinking": False,
    "chat_template_kwargs": {"enable_thinking": False},
    "reasoning_effort": "none",
    "ranking": "speed",
}


def cheaper_inference(
    api_key: str,
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
) -> Provider:
    thinking = _QWEN_THINKING_OFF if "qwen" in model.lower() else None
    return Provider(
        name="cheaper-inference",
        base_url=base_url,
        api_key=api_key,
        model=model,
        include_stream_usage=True,
        disable_thinking=thinking is not None,
        thinking_extra_body=thinking,
        token_param="max_tokens",
    )


def openai_api(
    api_key: str,
    *,
    model: str = OPENAI_MODEL,
    base_url: str = OPENAI_BASE_URL,
) -> Provider:
    """Direct OpenAI. No Qwen thinking flags; those are rejected by this API."""
    return Provider(
        name="openai",
        base_url=base_url,
        api_key=api_key,
        model=model,
        include_stream_usage=True,
        disable_thinking=False,
        token_param=_openai_token_param(model),
    )


def _openai_token_param(model: str) -> str:
    """Pick the token-limit field this OpenAI model accepts."""
    name = model.lower()
    if name.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
        return "max_completion_tokens"
    return "max_tokens"


def director_reasoning_effort(profile: str, model: str) -> str:
    """Lowest reasoning setting a director call can send to this model.

    ``none`` asks a gateway to answer immediately. OpenAI gpt-5, gpt-6, and
    o-series reject that value; ``low`` is the floor they accept.
    """
    if profile == "openai" and _openai_token_param(model) == "max_completion_tokens":
        return "low"
    return "none"


@dataclass(frozen=True)
class ProviderSpec:
    """Built-in endpoint: env var for the key, default URL, and default models."""

    key_env: str
    base_url: str
    default_model: str
    default_director_model: str
    kind: str


SPECS: dict[str, ProviderSpec] = {
    "cheaper": ProviderSpec(
        key_env="API_CHEAPER_INFERENCE",
        base_url=DEFAULT_BASE_URL,
        default_model=DEFAULT_MODEL,
        default_director_model=DEFAULT_MODEL,
        kind="cheaper",
    ),
    "openai": ProviderSpec(
        key_env="API_OPENAI",
        base_url=OPENAI_BASE_URL,
        default_model=OPENAI_MODEL,
        default_director_model=OPENAI_MODEL,
        kind="openai",
    ),
}


def profile_of(provider: Provider) -> str:
    """Config profile name for a built provider: ``cheaper`` or ``openai``."""
    if provider.name == "cheaper-inference":
        return "cheaper"
    return provider.name


def make_provider(
    name: str,
    api_key: str,
    *,
    model: str,
    base_url: str,
    reasoning_effort: str | None = None,
) -> Provider:
    """Build the named profile. ``name`` is ``cheaper`` or ``openai``."""
    spec = SPECS.get(name)
    if spec is None:
        known = ", ".join(sorted(SPECS))
        raise ValueError(f"unknown provider {name!r}. Known providers: {known}.")
    if spec.kind == "cheaper":
        provider = cheaper_inference(api_key, model=model, base_url=base_url)
    else:
        provider = openai_api(api_key, model=model, base_url=base_url)
    provider.reasoning_effort = reasoning_effort
    return provider


def load_api_key(path: str | Path = "hosts.env", name: str = "API_CHEAPER_INFERENCE") -> str:
    text = Path(path).read_text()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if key.strip() == name:
            return value.strip().strip('"').strip("'")
    raise RuntimeError(f"{name} is missing from {path}")


def build_client(provider: Provider) -> AsyncOpenAI:
    """One client per provider. Callers reuse it for every turn."""
    timeout = httpx2.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0)
    return AsyncOpenAI(
        api_key=provider.api_key,
        base_url=provider.base_url,
        timeout=timeout,
        max_retries=0,
    )
