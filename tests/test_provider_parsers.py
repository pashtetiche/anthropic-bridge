from collections.abc import AsyncIterator
from typing import Any

import pytest

from anthropic_bridge.providers.copilot.client import CopilotProvider
from anthropic_bridge.providers.openai.client import OpenAIProvider
from anthropic_bridge.providers.openrouter.client import OpenRouterProvider
from anthropic_bridge.providers.responses_api import stream_responses_api
from anthropic_bridge.providers.utils import classify_upstream_error, is_transient_error

from .conftest import collect_events, fake_client_factory


@pytest.mark.asyncio
async def test_openrouter_parser_skips_empty_choices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        ": OPENROUTER PROCESSING\n\n",
        'data: {"choices":[]}\n\n',
        'data: {"usage":{"prompt_tokens":3}}\n\n',
        (
            'data: {"choices":[{"index":0,"delta":{"content":"Hi","role":"assistant"},'
            '"finish_reason":null}]}\n\n'
        ),
        (
            'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":3,"completion_tokens":1}}\n\n'
        ),
        "data: [DONE]\n\n",
    ]
    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.httpx.AsyncClient",
        fake_client_factory(chunks),
    )

    provider = OpenRouterProvider("openrouter/google/gemini-3-pro-preview", "token")
    events = await collect_events(
        provider._stream_openrouter(
            {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 10},
        )
    )

    assert ("message_stop", {"type": "message_stop"}) in events
    assert not any(event == "error" for event, _ in events)
    assert any(
        event == "content_block_delta"
        and data["delta"].get("type") == "text_delta"
        and data["delta"].get("text") == "Hi"
        for event, data in events
    )


@pytest.mark.asyncio
async def test_copilot_parser_skips_empty_choices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        "event: message\n",
        'data: {"choices":[]}\n',
        'data: {"usage":{"prompt_tokens":2}}\n',
        (
            'data: {"choices":[{"index":0,"delta":{"content":"Hi","role":"assistant"},'
            '"finish_reason":null}]}\n'
        ),
        (
            'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":2,"completion_tokens":1}}\n'
        ),
        "data: [DONE]\n",
    ]
    monkeypatch.setattr(
        "anthropic_bridge.providers.copilot.client.httpx.AsyncClient",
        fake_client_factory(chunks),
    )

    provider = CopilotProvider("copilot/claude-opus-4.6", token="token")
    events = await collect_events(
        provider._stream_chat(
            {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 10},
            "token",
        )
    )

    assert ("message_stop", {"type": "message_stop"}) in events
    assert not any(event == "error" for event, _ in events)
    assert any(
        event == "content_block_delta"
        and data["delta"].get("type") == "text_delta"
        and data["delta"].get("text") == "Hi"
        for event, data in events
    )


@pytest.mark.asyncio
async def test_openai_provider_omits_instructions_without_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    async def fake_get_auth(*args: Any) -> tuple[str, None, float]:
        return "token", None, 0

    async def fake_stream(
        endpoint: str,
        headers: dict[str, str],
        request_body: dict[str, Any],
        target_model: str,
    ) -> AsyncIterator[str]:
        captured["endpoint"] = endpoint
        captured["headers"] = headers
        captured["body"] = request_body
        captured["target_model"] = target_model
        yield 'event: message_stop\ndata: {"type":"message_stop"}\n\n'

    monkeypatch.setattr(
        "anthropic_bridge.providers.openai.client.get_auth",
        fake_get_auth,
    )
    monkeypatch.setattr(
        "anthropic_bridge.providers.openai.client.stream_responses_api",
        fake_stream,
    )

    provider = OpenAIProvider("openai/gpt-5.2")
    events = await collect_events(
        provider.handle({"messages": [{"role": "user", "content": "Hi"}]})
    )

    assert events == [("message_stop", {"type": "message_stop"})]
    assert "instructions" not in captured["body"]
    assert captured["body"]["input"] == [{"role": "user", "content": "Hi"}]


@pytest.mark.asyncio
async def test_openrouter_empty_stream_yields_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.httpx.AsyncClient",
        fake_client_factory([": OPENROUTER PROCESSING\n\n", "data: [DONE]\n\n"]),
    )

    provider = OpenRouterProvider("openrouter/google/gemini-3-pro-preview", "token")
    events = await collect_events(
        provider._stream_openrouter(
            {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 10},
        )
    )

    assert any(event == "error" for event, _ in events)


@pytest.mark.asyncio
async def test_responses_api_ignores_duplicate_reasoning_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        "event: response.reasoning_summary_text.delta",
        'data: {"delta":"Plan"}',
        "event: response.reasoning.delta",
        'data: {"delta":"Plan"}',
        "event: response.output_text.delta",
        'data: {"delta":"Answer"}',
        "event: response.completed",
        'data: {"response":{"usage":{"input_tokens":1,"output_tokens":1}}}',
    ]
    monkeypatch.setattr(
        "anthropic_bridge.providers.responses_api.httpx.AsyncClient",
        fake_client_factory(chunks),
    )

    events = await collect_events(
        stream_responses_api(
            "https://example.test/responses",
            {},
            {
                "input": [{"role": "user", "content": "Hi"}],
                "reasoning": {"effort": "low", "summary": "auto"},
            },
            "gpt-5.2",
        )
    )

    thinking_deltas = [
        data["delta"]["thinking"]
        for event, data in events
        if event == "content_block_delta"
        and data["delta"].get("type") == "thinking_delta"
    ]

    assert thinking_deltas == ["Plan"]


@pytest.mark.asyncio
async def test_responses_api_does_not_repeat_tool_args_on_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        "event: response.output_item.added",
        'data: {"item":{"type":"function_call","call_id":"call_1","name":"calc"}}',
        "event: response.function_call_arguments.delta",
        'data: {"call_id":"call_1","delta":"{\\"x\\":1}"}',
        "event: response.output_item.done",
        'data: {"item":{"type":"function_call","call_id":"call_1","arguments":"{\\"x\\":1}"}}',
        "event: response.completed",
        'data: {"response":{"usage":{"input_tokens":1,"output_tokens":1}}}',
    ]
    monkeypatch.setattr(
        "anthropic_bridge.providers.responses_api.httpx.AsyncClient",
        fake_client_factory(chunks),
    )

    events = await collect_events(
        stream_responses_api(
            "https://example.test/responses",
            {},
            {"input": [{"role": "user", "content": "Hi"}]},
            "gpt-5.2",
        )
    )

    arg_deltas = [
        data["delta"]["partial_json"]
        for event, data in events
        if event == "content_block_delta"
        and data["delta"].get("type") == "input_json_delta"
    ]

    assert arg_deltas == ['{"x":1}']


def test_openrouter_inject_gemini_reasoning_deduplicates_cached_entries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeCache:
        def get(self, tool_call_id: str) -> list[dict[str, Any]] | None:
            mapping = {
                "tool_a": [{"id": "r1", "type": "reasoning"}],
                "tool_b": [{"id": "r1", "type": "reasoning"}],
            }
            return mapping.get(tool_call_id)

    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.get_reasoning_cache",
        lambda: FakeCache(),
    )

    provider = OpenRouterProvider("openrouter/google/gemini-3-pro-preview", "token")
    messages = [
        {
            "role": "assistant",
            "tool_calls": [
                {"id": "tool_a", "function": {"name": "a", "arguments": "{}"}},
                {"id": "tool_b", "function": {"name": "b", "arguments": "{}"}},
            ],
        }
    ]

    provider._inject_gemini_reasoning(messages)

    assert messages[0]["reasoning_details"] == [{"id": "r1", "type": "reasoning"}]


def test_openrouter_inject_cached_reasoning_normalizes_chunked_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeCache:
        def get(self, tool_call_id: str) -> list[dict[str, Any]] | None:
            if tool_call_id == "tool_1":
                return [
                    {"type": "reasoning.text", "text": "Part 1 "},
                    {"type": "reasoning.text", "text": "Part 2"},
                ]
            return None

    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.get_reasoning_cache",
        lambda: FakeCache(),
    )

    provider = OpenRouterProvider("openrouter/deepseek/deepseek-v4", "token")
    messages = [
        {
            "role": "assistant",
            "reasoning": "Part 1 Part 2",
            "reasoning_details": [{"type": "reasoning.text", "text": "Part 1 Part 2"}],
            "tool_calls": [{"id": "tool_1", "function": {"name": "a", "arguments": "{}"}}],
        }
    ]

    provider._inject_cached_reasoning(messages)

    assert messages[0]["reasoning_details"] == [
        {"type": "reasoning.text", "text": "Part 1 Part 2"}
    ]


@pytest.mark.asyncio
async def test_openrouter_emits_redacted_thinking_for_trailing_encrypted_reasoning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        'data: {"model":"google/gemini-4","choices":[{"delta":{"content":"Done"}}]}\n',
        'data: {"model":"google/gemini-4","choices":[{"delta":{"reasoning_details":[{"type":"reasoning.encrypted","data":"ENC_END","format":"google-gemini-v1","index":0}]},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5}}\n',
        "data: [DONE]\n",
    ]
    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.httpx.AsyncClient",
        fake_client_factory(chunks),
    )

    provider = OpenRouterProvider("openrouter/google/gemini-4", "token")
    events = await collect_events(
        provider.handle(
            {
                "model": "openrouter/google/gemini-4",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )

    thinking_blocks = [
        data["content_block"]
        for event, data in events
        if event == "content_block_start"
        and data["content_block"].get("type") == "thinking"
    ]
    sig_deltas = [
        data["delta"]["signature"]
        for event, data in events
        if event == "content_block_delta"
        and data["delta"].get("type") == "signature_delta"
    ]
    assert len(thinking_blocks) == 1
    assert len(sig_deltas) == 1
    assert sig_deltas[0].startswith("or_rd:")

    # Ensure open text block is stopped before trailing thinking starts
    stop_indices = [
        (i, data["index"])
        for i, (event, data) in enumerate(events)
        if event == "content_block_stop"
    ]
    thinking_start_pos = next(
        i
        for i, (event, data) in enumerate(events)
        if event == "content_block_start"
        and data["content_block"].get("type") == "thinking"
    )
    assert any(pos < thinking_start_pos and idx == 0 for pos, idx in stop_indices)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("anthropic_payload", "expected_reasoning"),
    [
        (
            {"output_config": {"effort": "max"}},
            {"effort": "max"},
        ),
        (
            {"output_config": {"effort": "xhigh"}},
            {"effort": "xhigh"},
        ),
        (
            {"output_config": {"effort": "high"}},
            {"effort": "high"},
        ),
        (
            {"output_config": {"effort": "medium"}},
            {"effort": "medium"},
        ),
        (
            {"output_config": {"effort": "low"}},
            {"effort": "low"},
        ),
        (
            {"output_config": {"effort": "minimal"}},
            {"effort": "minimal"},
        ),
        (
            {"output_config": {"effort": "none"}},
            {"effort": "none"},
        ),
        (
            {"thinking": {"type": "enabled", "budget_tokens": 5000}},
            {"max_tokens": 5000},
        ),
        (
            {"thinking": {"type": "adaptive"}},
            {"enabled": True},
        ),
        (
            {},
            {"enabled": False},
        ),
    ],
)
async def test_openrouter_reasoning_mapping(
    monkeypatch: pytest.MonkeyPatch,
    anthropic_payload: dict[str, Any],
    expected_reasoning: dict[str, Any],
) -> None:
    captured_body: dict[str, Any] = {}

    async def fake_stream(body: dict[str, Any]) -> AsyncIterator[str]:
        nonlocal captured_body
        captured_body = body
        yield 'event: message_stop\ndata: {"type":"message_stop"}\n\n'

    provider = OpenRouterProvider("openrouter/openai/gpt-5.2", "token")
    monkeypatch.setattr(provider, "_stream_openrouter", fake_stream)

    payload = {
        "model": "openrouter/openai/gpt-5.2",
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 100,
        **anthropic_payload,
    }
    await collect_events(provider.handle(payload))

    assert captured_body.get("reasoning") == expected_reasoning


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "anthropic_payload", "expected_reasoning"),
    [
        (
            "openrouter/@preset/gemini-4-neon",
            {"thinking": {"type": "enabled", "budget_tokens": 24000}},
            {"effort": "high"},
        ),
        (
            "openrouter/@preset/gemini-4-neon",
            {"thinking": {"type": "enabled", "budget_tokens": 10000}},
            {"effort": "medium"},
        ),
        (
            "openrouter/@preset/gemini-4-hydrogen",
            {"thinking": {"type": "enabled", "budget_tokens": 4000}},
            {"effort": "low"},
        ),
        (
            "openrouter/@preset/gemini-4-neon",
            {"output_config": {"effort": "minimal"}},
            {"effort": "low"},
        ),
        (
            "openrouter/@preset/gemini-4-neon",
            {"output_config": {"effort": "xhigh"}},
            {"effort": "xhigh"},
        ),
        (
            "openrouter/@preset/gemini-4-argon",
            {"thinking": {"type": "enabled", "budget_tokens": 20000}},
            {"effort": "high"},
        ),
        (
            "openrouter/@preset/gemini-4-argon",
            {},
            {"effort": "low"},
        ),
        (
            "openrouter/google/gemini-3.8-flash",
            {"output_config": {"effort": "minimal"}},
            {"effort": "minimal"},
        ),
    ],
)
async def test_openrouter_gemini4_reasoning_mapping(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    anthropic_payload: dict[str, Any],
    expected_reasoning: dict[str, Any],
) -> None:
    captured_body: dict[str, Any] = {}

    async def fake_stream(body: dict[str, Any]) -> AsyncIterator[str]:
        nonlocal captured_body
        captured_body = body
        yield 'event: message_stop\ndata: {"type":"message_stop"}\n\n'

    provider = OpenRouterProvider(model, "token")
    monkeypatch.setattr(provider, "_stream_openrouter", fake_stream)

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "Hi"}],
        "max_tokens": 100,
        **anthropic_payload,
    }
    await collect_events(provider.handle(payload))

    assert captured_body.get("reasoning") == expected_reasoning
    assert "thinking_level" not in captured_body
    assert "thinking" not in captured_body


def test_classify_upstream_error_and_is_transient() -> None:
    assert is_transient_error(429, "Rate limit exceeded")
    assert is_transient_error(503, "Service unavailable")
    assert is_transient_error(200, "qwen/qwen3.8-flash is temporarily rate-limited upstream")
    assert not is_transient_error(400, "Bad Request")
    assert not is_transient_error(401, "Unauthorized")

    err_type, msg = classify_upstream_error(429, '{"error":{"message":"Rate limit","code":429}}')
    assert err_type == "rate_limit_error"
    assert msg == "Rate limit"

    err_type, msg = classify_upstream_error(
        429,
        '{"error":{"message":"Provider returned error","code":429,"metadata":{"raw":"temporarily rate-limited"}}}',
    )
    assert err_type == "rate_limit_error"
    assert msg == "temporarily rate-limited"

    err_type, msg = classify_upstream_error(401, '{"error":{"message":"Invalid token"}}')
    assert err_type == "authentication_error"


@pytest.mark.asyncio
async def test_openrouter_recovers_from_transient_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    class FakeResponse:
        def __init__(self, status_code: int, chunks: list[str], error_body: bytes = b""):
            self.status_code = status_code
            self._chunks = chunks
            self._error_body = error_body

        async def aread(self) -> bytes:
            return self._error_body

        async def aiter_text(self) -> AsyncIterator[str]:
            for chunk in self._chunks:
                yield chunk

        async def __aenter__(self) -> "FakeResponse":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any):
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        def stream(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return FakeResponse(
                    429,
                    [],
                    b'{"error":{"message":"Temporarily rate-limited upstream","code":429}}',
                )
            return FakeResponse(
                200,
                [
                    'data: {"choices":[{"index":0,"delta":{"content":"Success after retry","role":"assistant"},"finish_reason":"stop"}]}\n\n',
                    "data: [DONE]\n\n",
                ],
            )

    async def noop_sleep(_: float) -> None:
        pass

    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.httpx.AsyncClient",
        FakeClient,
    )
    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.asyncio.sleep",
        noop_sleep,
    )

    provider = OpenRouterProvider("openrouter/qwen/qwen3.8-flash", "token")
    events = await collect_events(
        provider.handle(
            {
                "model": "openrouter/qwen/qwen3.8-flash",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )

    assert attempts == 2
    assert ("message_stop", {"type": "message_stop"}) in events
    assert any(
        event == "content_block_delta"
        and data["delta"].get("text") == "Success after retry"
        for event, data in events
    )


@pytest.mark.asyncio
async def test_openrouter_exhausts_transient_429_returns_rate_limit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    class FakeResponse:
        def __init__(self, status_code: int, chunks: list[str], error_body: bytes = b""):
            self.status_code = status_code
            self._chunks = chunks
            self._error_body = error_body

        async def aread(self) -> bytes:
            return self._error_body

        async def aiter_text(self) -> AsyncIterator[str]:
            for chunk in self._chunks:
                yield chunk

        async def __aenter__(self) -> "FakeResponse":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any):
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        def stream(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
            nonlocal attempts
            attempts += 1
            return FakeResponse(
                429,
                [],
                b'{"error":{"message":"Rate limit exceeded","code":429}}',
            )

    async def noop_sleep(_: float) -> None:
        pass

    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.httpx.AsyncClient",
        FakeClient,
    )
    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.asyncio.sleep",
        noop_sleep,
    )

    provider = OpenRouterProvider("openrouter/qwen/qwen3.8-flash", "token")
    events = await collect_events(
        provider.handle(
            {
                "model": "openrouter/qwen/qwen3.8-flash",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )

    # 1 initial + 1 transient retry = 2 attempts total
    assert attempts == 2
    error_events = [data for event, data in events if event == "error"]
    assert len(error_events) == 1
    assert error_events[0]["error"]["type"] == "rate_limit_error"
    assert error_events[0]["error"]["message"] == "Rate limit exceeded"


@pytest.mark.asyncio
async def test_openrouter_recovers_from_empty_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    class FakeResponse:
        def __init__(self, status_code: int, chunks: list[str]):
            self.status_code = status_code
            self._chunks = chunks

        async def aread(self) -> bytes:
            return b""

        async def aiter_text(self) -> AsyncIterator[str]:
            for chunk in self._chunks:
                yield chunk

        async def __aenter__(self) -> "FakeResponse":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any):
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        def stream(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                # 1st attempt: 200 OK but 0 content tokens (empty stream)
                return FakeResponse(
                    200,
                    [
                        ": OPENROUTER PROCESSING\n\n",
                        'data: {"choices":[]}\n\n',
                        'data: {"usage":{"prompt_tokens":0,"completion_tokens":0}}\n\n',
                        "data: [DONE]\n\n",
                    ],
                )
            # 2nd attempt: successful content
            return FakeResponse(
                200,
                [
                    'data: {"choices":[{"index":0,"delta":{"content":"Recovered from empty stream","role":"assistant"},"finish_reason":"stop"}]}\n\n',
                    "data: [DONE]\n\n",
                ],
            )

    async def noop_sleep(_: float) -> None:
        pass

    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.httpx.AsyncClient",
        FakeClient,
    )
    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.asyncio.sleep",
        noop_sleep,
    )

    provider = OpenRouterProvider("openrouter/meta/muse-ember", "token")
    events = await collect_events(
        provider.handle(
            {
                "model": "openrouter/meta/muse-ember",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )

    assert attempts == 2
    assert not any(event == "error" for event, _ in events)
    text_deltas = [
        data["delta"]["text"]
        for event, data in events
        if event == "content_block_delta"
        and data["delta"].get("type") == "text_delta"
    ]
    assert "Recovered from empty stream" in "".join(text_deltas)


@pytest.mark.asyncio
async def test_openrouter_reasoning_only_stream_retries_and_errors_when_no_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    class FakeResponse:
        def __init__(self, status_code: int, chunks: list[str]):
            self.status_code = status_code
            self._chunks = chunks

        async def aread(self) -> bytes:
            return b""

        async def aiter_text(self) -> AsyncIterator[str]:
            for chunk in self._chunks:
                yield chunk

        async def __aenter__(self) -> "FakeResponse":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any):
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        def stream(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
            nonlocal attempts
            attempts += 1
            return FakeResponse(
                200,
                [
                    'data: {"choices":[{"index":0,"delta":{"reasoning":"Only thinking..."},"finish_reason":"length"}]}\n\n',
                    "data: [DONE]\n\n",
                ],
            )

    async def noop_sleep(_: float) -> None:
        pass

    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.httpx.AsyncClient",
        FakeClient,
    )
    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.asyncio.sleep",
        noop_sleep,
    )

    provider = OpenRouterProvider("openrouter/tencent/hy4-flash", "token")
    events = await collect_events(
        provider.handle(
            {
                "model": "openrouter/tencent/hy4-flash",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )

    assert attempts == 2
    error_events = [data for event, data in events if event == "error"]
    assert len(error_events) == 1
    assert "reasoning tokens only" in error_events[0]["error"]["message"]


@pytest.mark.asyncio
async def test_openrouter_preserves_repeated_reasoning_text_chunks_and_details_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    import json

    chunks = [
        'data: {"choices":[{"index":0,"delta":{"reasoning_details":[{"type":"reasoning.text","text":"step\\n","index":0}]}}]}\n\n',
        'data: {"choices":[{"index":0,"delta":{"reasoning_details":[{"type":"reasoning.text","text":"step\\n","index":0}]}}]}\n\n',
        'data: {"choices":[{"index":0,"delta":{"content":"Final answer"},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
    ]
    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.httpx.AsyncClient",
        fake_client_factory(chunks),
    )

    provider = OpenRouterProvider("openrouter/deepseek/deepseek-v4", "token")
    events = await collect_events(
        provider.handle(
            {
                "model": "openrouter/deepseek/deepseek-v4",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )

    thinking_deltas = [
        data["delta"]["thinking"]
        for event, data in events
        if event == "content_block_delta"
        and data["delta"].get("type") == "thinking_delta"
    ]
    assert "".join(thinking_deltas) == "step\nstep\n"

    sig_deltas = [
        data["delta"]["signature"]
        for event, data in events
        if event == "content_block_delta"
        and data["delta"].get("type") == "signature_delta"
    ]
    assert len(sig_deltas) == 1
    assert sig_deltas[0].startswith("or_rd:")
    decoded = json.loads(base64.b64decode(sig_deltas[0][6:]).decode("utf-8"))
    assert decoded == [{"type": "reasoning.text", "text": "step\nstep\n", "index": 0}]


@pytest.mark.asyncio
async def test_openrouter_merges_repeated_gemini_reasoning_summary_and_caches_text_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import base64
    import json

    stored: dict[str, list[dict[str, Any]]] = {}

    class FakeCache:
        def get(self, key: str) -> list[dict[str, Any]] | None:
            return stored.get(key)

        def set(self, key: str, value: list[dict[str, Any]]) -> None:
            stored[key] = value

    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.get_reasoning_cache",
        lambda: FakeCache(),
    )

    chunks = [
        'data: {"choices":[{"index":0,"delta":{"reasoning_details":[{"type":"reasoning.summary","summary":"check\\n","format":"google-gemini-v1","index":0}]}}]}\n\n',
        'data: {"choices":[{"index":0,"delta":{"reasoning_details":[{"type":"reasoning.summary","summary":"check\\n","format":"google-gemini-v1","index":0}]}}]}\n\n',
        'data: {"choices":[{"index":0,"delta":{"reasoning_details":[{"type":"reasoning.encrypted","data":"SIG_G4","format":"google-gemini-v1","index":0}]}}]}\n\n',
        'data: {"choices":[{"index":0,"delta":{"content":"Final Gemini answer"},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
    ]
    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.httpx.AsyncClient",
        fake_client_factory(chunks),
    )

    provider = OpenRouterProvider("openrouter/@preset/gemini-4-neon", "token")
    events = await collect_events(
        provider.handle(
            {
                "model": "openrouter/@preset/gemini-4-neon",
                "session_id": "sess-g4-1",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )

    sig_deltas = [
        data["delta"]["signature"]
        for event, data in events
        if event == "content_block_delta"
        and data["delta"].get("type") == "signature_delta"
    ]
    assert len(sig_deltas) == 1
    decoded = json.loads(base64.b64decode(sig_deltas[0][6:]).decode("utf-8"))
    assert decoded == [
        {
            "type": "reasoning.summary",
            "summary": "check\ncheck\n",
            "format": "google-gemini-v1",
            "index": 0,
        },
        {
            "type": "reasoning.encrypted",
            "data": "SIG_G4",
            "format": "google-gemini-v1",
            "index": 0,
        },
    ]

    # Simulate --resume where client strips thinking blocks from the prior text-only assistant turn
    followup_msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Final Gemini answer"},
        {"role": "user", "content": "Follow up"},
    ]
    provider._inject_cached_reasoning(followup_msgs, session_id="sess-g4-1")
    assert followup_msgs[1]["reasoning"] == "check\ncheck\n"
    assert followup_msgs[1]["reasoning_content"] == "check\ncheck\n"
    assert followup_msgs[1]["reasoning_details"] == decoded


@pytest.mark.asyncio
async def test_openrouter_choice_level_error_reports_upstream_error_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    class FakeResponse:
        def __init__(self, status_code: int, chunks: list[str]):
            self.status_code = status_code
            self._chunks = chunks

        async def aread(self) -> bytes:
            return b""

        async def aiter_text(self) -> AsyncIterator[str]:
            for chunk in self._chunks:
                yield chunk

        async def __aenter__(self) -> "FakeResponse":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any):
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        def stream(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
            nonlocal attempts
            attempts += 1
            return FakeResponse(
                200,
                [
                    'data: {"model":"google/gemini-4-hydrogen","choices":[{"index":0,"delta":{"reasoning":"Thinking..."}}]}\n\n',
                    'data: {"model":"google/gemini-4-hydrogen","choices":[{"index":0,"delta":{},"finish_reason":"error","native_finish_reason":"MALFORMED_FUNCTION_CALL","error":{"message":"Upstream malformed function call","code":502}}]}\n\n',
                    "data: [DONE]\n\n",
                ],
            )

    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.httpx.AsyncClient",
        FakeClient,
    )

    provider = OpenRouterProvider("openrouter/@preset/gemini-4-hydrogen", "token")
    events = await collect_events(
        provider.handle(
            {
                "model": "openrouter/@preset/gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )

    assert attempts == 1
    error_events = [data for event, data in events if event == "error"]
    assert len(error_events) == 1
    assert error_events[0]["error"]["message"] == "Upstream malformed function call"


@pytest.mark.asyncio
async def test_openrouter_truncated_reasoning_stream_includes_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    class FakeResponse:
        def __init__(self, status_code: int, chunks: list[str]):
            self.status_code = status_code
            self._chunks = chunks

        async def aread(self) -> bytes:
            return b""

        async def aiter_text(self) -> AsyncIterator[str]:
            for chunk in self._chunks:
                yield chunk

        async def __aenter__(self) -> "FakeResponse":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any):
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        def stream(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
            nonlocal attempts
            attempts += 1
            return FakeResponse(
                200,
                [
                    'data: {"model":"google/gemini-4-hydrogen","choices":[{"index":0,"delta":{"reasoning":"Still thinking..."}}]}\n\n',
                ],
            )

    async def noop_sleep(_: float) -> None:
        pass

    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.httpx.AsyncClient",
        FakeClient,
    )
    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.asyncio.sleep",
        noop_sleep,
    )

    provider = OpenRouterProvider("openrouter/@preset/gemini-4-hydrogen", "token")
    events = await collect_events(
        provider.handle(
            {
                "model": "openrouter/@preset/gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )

    assert attempts == 2
    error_events = [data for event, data in events if event == "error"]
    assert len(error_events) == 1
    msg = error_events[0]["error"]["message"]
    assert "reasoning tokens only" in msg
    assert "stream truncated before [DONE]" in msg


@pytest.mark.asyncio
async def test_openrouter_resets_had_content_between_empty_stream_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    class FakeResponse:
        def __init__(self, status_code: int, chunks: list[str]):
            self.status_code = status_code
            self._chunks = chunks

        async def aread(self) -> bytes:
            return b""

        async def aiter_text(self) -> AsyncIterator[str]:
            for chunk in self._chunks:
                yield chunk

        async def __aenter__(self) -> "FakeResponse":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

    class FakeClient:
        def __init__(self, *args: Any, **kwargs: Any):
            pass

        async def __aenter__(self) -> "FakeClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            pass

        def stream(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return FakeResponse(
                    200,
                    [
                        'data: {"choices":[{"index":0,"delta":{"reasoning":"First attempt only"},"finish_reason":"stop"}]}\n\n',
                        "data: [DONE]\n\n",
                    ],
                )
            return FakeResponse(200, ["data: [DONE]\n\n"])

    async def noop_sleep(_: float) -> None:
        pass

    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.httpx.AsyncClient",
        FakeClient,
    )
    monkeypatch.setattr(
        "anthropic_bridge.providers.openrouter.client.asyncio.sleep",
        noop_sleep,
    )

    provider = OpenRouterProvider("openrouter/@preset/gemini-4-hydrogen", "token")
    events = await collect_events(
        provider.handle(
            {
                "model": "openrouter/@preset/gemini-4-hydrogen",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )

    assert attempts == 2
    error_events = [data for event, data in events if event == "error"]
    assert len(error_events) == 1
    assert "No content received from OpenRouter API" in error_events[0]["error"]["message"]
