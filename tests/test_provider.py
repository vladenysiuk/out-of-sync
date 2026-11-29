from voice_llm.provider import cheaper_inference, openai_api


def test_qwen_on_cheaper_turns_thinking_off_and_uses_max_tokens():
    provider = cheaper_inference("key", model="qwen-3-14b")
    assert provider.token_param == "max_tokens"
    assert provider.completion_kwargs(32) == {
        "stream_options": {"include_usage": True},
        "extra_body": {
            "enable_thinking": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "reasoning_effort": "none",
            "ranking": "speed",
        },
        "max_tokens": 32,
    }


def test_gpt_on_cheaper_omits_thinking_flags():
    provider = cheaper_inference("key", model="gpt-6.2-sol")
    kwargs = provider.completion_kwargs(16)
    assert kwargs == {
        "stream_options": {"include_usage": True},
        "max_tokens": 16,
    }
    assert "extra_body" not in kwargs


def test_openai_gpt6_uses_max_completion_tokens():
    provider = openai_api("key", model="gpt-6.2-sol")
    assert provider.completion_kwargs(16) == {
        "stream_options": {"include_usage": True},
        "max_completion_tokens": 16,
    }


def test_openai_gpt4_keeps_max_tokens():
    provider = openai_api("key", model="gpt-4.1-mini")
    assert provider.token_param == "max_tokens"
    assert provider.completion_kwargs(8)["max_tokens"] == 8
    assert "extra_body" not in provider.completion_kwargs(8)


def test_openai_reasoning_series_uses_max_completion_tokens():
    for model in ("o1", "o3-mini", "o4-mini", "gpt-5"):
        assert openai_api("key", model=model).token_param == "max_completion_tokens"
