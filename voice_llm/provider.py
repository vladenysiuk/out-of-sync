"""Provider flags and the shared AsyncOpenAI client."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import httpx2
from openai import AsyncOpenAI

DEFAULT_BASE_URL = "https://api.cheaperinference.com/v1"
DEFAULT_MODEL = "qwen-3-14b"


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
    fallback: Provider | None = field(default=None, repr=False)

    def request_kwargs(self) -> dict:
        kwargs: dict = {}
        if self.include_stream_usage:
            kwargs["stream_options"] = {"include_usage": True}
        if self.disable_thinking and self.thinking_extra_body:
            kwargs["extra_body"] = dict(self.thinking_extra_body)
        return kwargs


def cheaper_inference(
    api_key: str,
    *,
    model: str = DEFAULT_MODEL,
    base_url: str = DEFAULT_BASE_URL,
) -> Provider:
    return Provider(
        name="cheaper-inference",
        base_url=base_url,
        api_key=api_key,
        model=model,
        include_stream_usage=True,
        disable_thinking=True,
        # enable_thinking alone is ignored for this model. Qwen only skips
        # the hidden think block when the chat template is told so.
        thinking_extra_body={
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "none",
            "ranking": "speed",
        },
    )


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
