import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

import anthropic_bridge.server as server_module
from anthropic_bridge.protocol import estimate_anthropic_input_tokens, iter_sse_events
from anthropic_bridge.providers.responses_api import build_responses_input
from anthropic_bridge.server import AnthropicBridge, ProxyConfig

from .conftest import CALCULATOR_TOOL

FAKE_MODEL = "fake-model"
DEFAULT_USAGE = {
    "input_tokens": 0,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 0,
    "output_tokens": 0,
}


class FakeProvider:
    def __init__(self, events: list[tuple[str, dict[str, Any]]]):
        self.events = events

    async def handle(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        for event, data in self.events:
            yield f"event: {event}\ndata: {json.dumps(data)}\n\n"


def message_start_event(
    *, usage: dict[str, int] | None = None, model: str = FAKE_MODEL
) -> tuple[str, dict[str, Any]]:
    return (
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {**DEFAULT_USAGE, **(usage or {})},
            },
        },
    )


def bridge_with_events(
    monkeypatch: pytest.MonkeyPatch, *events: tuple[str, dict[str, Any]]
) -> AnthropicBridge:
    bridge = AnthropicBridge(ProxyConfig())
    monkeypatch.setattr(bridge, "_get_provider", lambda model: FakeProvider(list(events)))
    return bridge


async def post_message(app: Any, payload: dict[str, Any]):
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        return await client.post("/v1/messages", json=payload)


@pytest.mark.asyncio
async def test_non_stream_messages_return_json(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge = bridge_with_events(
        monkeypatch,
        message_start_event(usage={"input_tokens": 11}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "thinking",
                    "thinking": "",
                    "signature": "",
                },
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "Planning"},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {
                    "type": "tool_use",
                    "id": "tool_1",
                    "name": "calculate",
                    "input": {},
                },
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": '{"expression":"2+2"}',
                },
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "text_delta", "text": "Use the tool."},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 2}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                "usage": {**DEFAULT_USAGE, "input_tokens": 11, "output_tokens": 7},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )

    response = await post_message(
        bridge.app,
        {"model": FAKE_MODEL, "messages": [{"role": "user", "content": "Hi"}]},
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert body["id"] == "msg_test"
    assert body["stop_reason"] == "tool_use"
    assert body["usage"]["output_tokens"] == 7
    assert body["content"] == [
        {"type": "thinking", "thinking": "Planning"},
        {
            "type": "tool_use",
            "id": "tool_1",
            "name": "calculate",
            "input": {"expression": "2+2"},
        },
        {"type": "text", "text": "Use the tool."},
    ]


@pytest.mark.asyncio
async def test_non_stream_errors_return_json_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = bridge_with_events(
        monkeypatch,
        message_start_event(),
        (
            "error",
            {
                "type": "error",
                "error": {"type": "api_error", "message": "provider failed"},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )

    response = await post_message(
        bridge.app,
        {"model": FAKE_MODEL, "messages": [{"role": "user", "content": "Hi"}]},
    )

    assert response.status_code == 502
    assert response.json()["error"]["message"] == "provider failed"


@pytest.mark.asyncio
async def test_non_stream_rate_limit_error_returns_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bridge = bridge_with_events(
        monkeypatch,
        message_start_event(),
        (
            "error",
            {
                "type": "error",
                "error": {
                    "type": "rate_limit_error",
                    "message": "Rate limit exceeded",
                },
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )

    response = await post_message(
        bridge.app,
        {"model": FAKE_MODEL, "messages": [{"role": "user", "content": "Hi"}]},
    )

    assert response.status_code == 429
    assert response.json()["error"]["type"] == "rate_limit_error"
    assert response.json()["error"]["message"] == "Rate limit exceeded"


@pytest.mark.asyncio
async def test_stream_messages_keep_sse(monkeypatch: pytest.MonkeyPatch) -> None:
    bridge = bridge_with_events(
        monkeypatch,
        message_start_event(),
        ("message_stop", {"type": "message_stop"}),
    )

    response = await post_message(
        bridge.app,
        {
            "model": FAKE_MODEL,
            "stream": True,
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: message_start" in response.text


def test_explicit_prefixes_do_not_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "auth_file_exists", lambda: False)
    bridge = AnthropicBridge(ProxyConfig(openrouter_api_key="openrouter-key"))

    assert bridge._get_provider("openai/gpt-5.2") is None
    assert bridge._get_provider("copilot/gpt-5.3-codex") is None
    assert bridge._get_provider("gpt-5.2") is not None


@pytest.mark.asyncio
async def test_strict_prefix_error_message(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "auth_file_exists", lambda: False)
    bridge = AnthropicBridge(ProxyConfig(openrouter_api_key="openrouter-key"))

    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/messages",
            json={"model": "openai/gpt-5.2", "messages": [{"role": "user", "content": "Hi"}]},
        )

    assert response.status_code == 401
    assert "codex login" in response.json()["error"]["message"]


def test_count_tokens_skips_binary_payloads() -> None:
    small = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "abc",
                        },
                    }
                ],
            }
        ]
    }
    large = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": "a" * 10000,
                        },
                    }
                ],
            }
        ]
    }

    assert estimate_anthropic_input_tokens(small) == estimate_anthropic_input_tokens(
        large
    )


def test_count_tokens_include_tools_and_tool_history() -> None:
    plain = {"messages": [{"role": "user", "content": "Hello"}]}
    with_tools = {
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [CALCULATOR_TOOL],
    }
    with_history = {
        "messages": [
            {"role": "user", "content": "Use the calculator"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tool_1",
                        "name": "calculate",
                        "input": {"expression": "2+2"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "tool_1",
                        "content": "4",
                    }
                ],
            },
        ],
        "tools": [CALCULATOR_TOOL],
    }

    assert estimate_anthropic_input_tokens(with_tools) > estimate_anthropic_input_tokens(
        plain
    )
    assert estimate_anthropic_input_tokens(
        with_history
    ) > estimate_anthropic_input_tokens(with_tools)


def test_build_responses_input_preserves_text_and_image_blocks() -> None:
    _, input_messages = build_responses_input(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this image?"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "abc123",
                            },
                        },
                    ],
                }
            ]
        }
    )

    assert input_messages == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "What is in this image?"},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,abc123",
                },
            ],
        }
    ]


def test_build_responses_input_flushes_media_before_tool_result() -> None:
    _, input_messages = build_responses_input(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Inspect this."},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "abc123",
                            },
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "tool_1",
                            "content": "done",
                        },
                    ],
                }
            ]
        }
    )

    assert input_messages == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Inspect this."},
                {
                    "type": "input_image",
                    "image_url": "data:image/png;base64,abc123",
                },
            ],
        },
        {
            "type": "function_call_output",
            "call_id": "tool_1",
            "output": "done",
        },
    ]


def test_build_responses_input_rejects_malformed_image_blocks() -> None:
    with pytest.raises(ValueError, match="media_type"):
        build_responses_input(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "base64", "data": "abc123"},
                            }
                        ],
                    }
                ]
            }
        )


@pytest.mark.asyncio
async def test_count_tokens_endpoint_uses_structured_estimate() -> None:
    bridge = AnthropicBridge(ProxyConfig())
    payload = {
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [CALCULATOR_TOOL],
    }

    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        response = await client.post("/v1/messages/count_tokens", json=payload)

    assert response.status_code == 200
    assert response.json()["input_tokens"] == estimate_anthropic_input_tokens(payload)


@pytest.mark.asyncio
async def test_sse_parser_round_trips_events() -> None:
    async def chunks() -> AsyncIterator[str]:
        yield 'event: ping\ndata: {"type":"ping"}\n\n'
        yield 'event: message_stop\ndata: {"type":"message_stop"}\n\n'

    events = [event async for event in iter_sse_events(chunks())]
    assert events == [
        ("ping", {"type": "ping"}),
        ("message_stop", {"type": "message_stop"}),
    ]


@pytest.mark.asyncio
async def test_server_records_request_log_details(monkeypatch: pytest.MonkeyPatch) -> None:
    from anthropic_bridge.logging import clear_request_logs, pop_request_log

    clear_request_logs()

    class FakeProviderWithReasoning(FakeProvider):
        def get_reasoning_summary(self, payload: dict[str, Any]) -> str:
            return "effort=low (forced)"

    bridge = AnthropicBridge(ProxyConfig())
    monkeypatch.setattr(
        bridge,
        "_get_provider",
        lambda model: FakeProviderWithReasoning([message_start_event(), ("message_stop", {"type": "message_stop"})]),
    )

    response = await post_message(
        bridge.app,
        {
            "model": "@preset/glm-5-3-flash",
            "messages": [{"role": "user", "content": "Hi"}],
            "thinking": {"type": "disabled"},
        },
    )

    assert response.status_code == 200
    details = pop_request_log()
    assert "model: @preset/glm-5-3-flash" in details
    assert "client reasoning: disabled" in details
    assert "bridge reasoning: effort=low (forced)" in details


@pytest.mark.asyncio
async def test_server_extracts_claude_code_session_id_from_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payload: dict[str, Any] = {}

    class CapturingProvider(FakeProvider):
        async def handle(self, payload: dict[str, Any]) -> AsyncIterator[str]:
            captured_payload.update(payload)
            for event, data in self.events:
                yield f"event: {event}\ndata: {json.dumps(data)}\n\n"

    bridge = AnthropicBridge(ProxyConfig())
    monkeypatch.setattr(
        bridge,
        "_get_provider",
        lambda model: CapturingProvider([message_start_event(), ("message_stop", {"type": "message_stop"})]),
    )

    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/messages",
            headers={"x-claude-code-session-id": "test-session-uuid-1234"},
            json={"model": FAKE_MODEL, "messages": [{"role": "user", "content": "Hi"}]},
        )

    assert response.status_code == 200
    assert captured_payload.get("session_id") == "test-session-uuid-1234"


@pytest.mark.asyncio
async def test_server_extracts_session_id_from_metadata_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payload: dict[str, Any] = {}

    class CapturingProvider(FakeProvider):
        async def handle(self, payload: dict[str, Any]) -> AsyncIterator[str]:
            captured_payload.update(payload)
            for event, data in self.events:
                yield f"event: {event}\ndata: {json.dumps(data)}\n\n"

    bridge = AnthropicBridge(ProxyConfig())
    monkeypatch.setattr(
        bridge,
        "_get_provider",
        lambda model: CapturingProvider([message_start_event(), ("message_stop", {"type": "message_stop"})]),
    )

    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/messages",
            json={
                "model": FAKE_MODEL,
                "messages": [{"role": "user", "content": "Hi"}],
                "metadata": {
                    "user_id": json.dumps({
                        "device_id": "dev123",
                        "session_id": "session-from-metadata-5678",
                    })
                },
            },
        )

    assert response.status_code == 200
    assert captured_payload.get("session_id") == "session-from-metadata-5678"


@pytest.mark.asyncio
async def test_openrouter_provider_includes_session_id(monkeypatch: pytest.MonkeyPatch) -> None:
    from anthropic_bridge.providers import OpenRouterProvider

    provider = OpenRouterProvider("openrouter/deepseek/deepseek-chat", api_key="sk-test")
    stream_payloads: list[dict[str, Any]] = []

    async def fake_stream_openrouter(payload: dict[str, Any]) -> AsyncIterator[str]:
        stream_payloads.append(payload)
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(provider, "_stream_openrouter", fake_stream_openrouter)

    events = [
        e
        async for e in provider.handle(
            {
                "session_id": "agent-session-abc",
                "messages": [{"role": "user", "content": "Hello"}],
            }
        )
    ]
    assert len(events) == 1
    assert len(stream_payloads) == 1
    assert stream_payloads[0].get("session_id") == "agent-session-abc"
    # DeepSeek should not get auto cache_control
    assert "cache_control" not in stream_payloads[0]


@pytest.mark.asyncio
async def test_openrouter_provider_auto_adds_cache_control_for_claude(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anthropic_bridge.providers import OpenRouterProvider

    provider = OpenRouterProvider("openrouter/anthropic/claude-haiku-5.5", api_key="sk-test")
    stream_payloads: list[dict[str, Any]] = []

    async def fake_stream_openrouter(payload: dict[str, Any]) -> AsyncIterator[str]:
        stream_payloads.append(payload)
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(provider, "_stream_openrouter", fake_stream_openrouter)

    events = [
        e
        async for e in provider.handle(
            {"messages": [{"role": "user", "content": "Hello"}]}
        )
    ]
    assert len(events) == 1
    assert len(stream_payloads) == 1
    assert stream_payloads[0].get("cache_control") == {"type": "ephemeral"}


@pytest.mark.asyncio
async def test_openrouter_provider_honors_ttl_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anthropic_bridge.providers import OpenRouterProvider

    monkeypatch.setenv("ANTHROPIC_CACHE_TTL", "1h")
    provider = OpenRouterProvider("openrouter/anthropic/claude-sonnet-4.6", api_key="sk-test")
    stream_payloads: list[dict[str, Any]] = []

    async def fake_stream_openrouter(payload: dict[str, Any]) -> AsyncIterator[str]:
        stream_payloads.append(payload)
        yield "data: [DONE]\n\n"

    monkeypatch.setattr(provider, "_stream_openrouter", fake_stream_openrouter)

    events = [
        e
        async for e in provider.handle(
            {"messages": [{"role": "user", "content": "Hello"}]}
        )
    ]
    assert len(events) == 1
    assert stream_payloads[0].get("cache_control") == {"type": "ephemeral", "ttl": "1h"}


@pytest.mark.asyncio
async def test_api_hello_and_health_head_support() -> None:
    bridge = AnthropicBridge(ProxyConfig())

    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        # HEAD and GET on /api/hello
        head_hello = await client.head("/api/hello")
        assert head_hello.status_code == 200
        assert head_hello.headers.get("x-service") == "anthropic-bridge"

        get_hello = await client.get("/api/hello")
        assert get_hello.status_code == 200
        assert get_hello.headers.get("x-service") == "anthropic-bridge"
        data = get_hello.json()
        assert data["status"] == "ok"
        assert data["service"] == "anthropic-bridge"
        assert "/v1/messages" in data["endpoints"].values()

        # HEAD on / and /health
        assert (await client.head("/")).status_code == 200
        assert (await client.head("/health")).status_code == 200


@pytest.mark.asyncio
async def test_openrouter_inline_deferred_tools_policy_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anthropic_bridge.providers import OpenRouterProvider

    sample_payload: dict[str, Any] = {
        "system": "Static system",
        "tools": [
            {"name": "Bash", "description": "Run shell", "input_schema": {"type": "object", "properties": {}}},
            {
                "name": "DeferredToolPlaceholder",
                "description": "never call",
                "input_schema": {"type": "object", "properties": {}},
                "defer_loading": True,
            },
            {
                "name": "ExitPlanMode",
                "description": "Exit plan mode",
                "input_schema": {"type": "object", "properties": {}},
                "defer_loading": True,
            },
            {"name": "ToolSearch", "description": "Search tools", "input_schema": {"type": "object", "properties": {}}},
        ],
        "messages": [
            {"role": "user", "content": "Load ExitPlanMode"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "ts_1", "name": "ToolSearch", "input": {"query": "select:ExitPlanMode"}}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "ts_1",
                        "content": [{"type": "tool_reference", "tool_name": "ExitPlanMode"}],
                    }
                ],
            },
        ],
    }

    async def capture_for(model: str, payload: dict[str, Any]) -> dict[str, Any]:
        provider = OpenRouterProvider(model, api_key="sk-test")
        captured: list[dict[str, Any]] = []

        async def fake_stream(or_payload: dict[str, Any]) -> AsyncIterator[str]:
            captured.append(or_payload)
            yield "data: [DONE]\n\n"

        monkeypatch.setattr(provider, "_stream_openrouter", fake_stream)
        _ = [e async for e in provider.handle(payload)]
        assert len(captured) == 1
        return captured[0]

    # DeepSeek & Gemini 4+: exclude deferred tools from tools[] and expand tool_reference inline
    for model in ("openrouter/@preset/deepseek-v4-flash", "openrouter/google/gemini-4-neon"):
        out = await capture_for(model, sample_payload)
        assert [t["function"]["name"] for t in out["tools"]] == ["Bash", "ToolSearch"]
        assert "<functions>" in out["messages"][-1]["content"]
        assert '"name": "ExitPlanMode"' in out["messages"][-1]["content"]

    # OpenAI Chat Completions: keep deferred tools in tools[] (cannot call undeclared tools)
    out_openai = await capture_for("openrouter/openai/gpt-4.1-mini", sample_payload)
    assert [t["function"]["name"] for t in out_openai["tools"]] == [
        "Bash",
        "DeferredToolPlaceholder",
        "ExitPlanMode",
        "ToolSearch",
    ]
    assert "<functions>" not in out_openai["messages"][-1]["content"]

    # Forced tool_choice on a deferred tool keeps that tool in tools[]
    forced_payload = {
        **sample_payload,
        "tool_choice": {"type": "tool", "name": "ExitPlanMode"},
    }
    out_forced = await capture_for("openrouter/@preset/deepseek-v4-flash", forced_payload)
    assert [t["function"]["name"] for t in out_forced["tools"]] == [
        "Bash",
        "ExitPlanMode",
        "ToolSearch",
    ]

    # Env override = 0 disables inline mode on DeepSeek
    monkeypatch.setenv("ANTHROPIC_BRIDGE_INLINE_DEFERRED_TOOLS", "0")
    out_disabled = await capture_for("openrouter/@preset/deepseek-v4-flash", sample_payload)
    assert len(out_disabled["tools"]) == 4

    # Env override = 1 forces inline mode even on OpenAI
    monkeypatch.setenv("ANTHROPIC_BRIDGE_INLINE_DEFERRED_TOOLS", "1")
    out_enabled = await capture_for("openrouter/openai/gpt-4.1-mini", sample_payload)
    assert [t["function"]["name"] for t in out_enabled["tools"]] == ["Bash", "ToolSearch"]
    assert "<functions>" in out_enabled["messages"][-1]["content"]
