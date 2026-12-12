from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from anthropic_bridge import server as server_module
from anthropic_bridge.providers.subq import SubQProvider
from anthropic_bridge.server import AnthropicBridge, ProxyConfig

from .conftest import collect_events, fake_client_factory


def test_subq_routing_and_strict_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "auth_file_exists", lambda: False)

    bridge_no_subq = AnthropicBridge(ProxyConfig(openrouter_api_key="or-key"))
    assert bridge_no_subq._get_provider("subq/subq-savant-1.4") is None
    assert bridge_no_subq._get_provider("subq-savant-1.4") is None
    assert bridge_no_subq._get_provider("openrouter/subq-savant-1.4") is not None

    bridge_with_subq = AnthropicBridge(
        ProxyConfig(openrouter_api_key="or-key", subq_api_key="subq-key")
    )
    p1 = bridge_with_subq._get_provider("subq/subq-savant-1.4")
    p2 = bridge_with_subq._get_provider("subq-savant-latest")
    assert isinstance(p1, SubQProvider)
    assert p1.target_model == "subq-savant-1.4"
    assert isinstance(p2, SubQProvider)
    assert p2.target_model == "subq-savant-latest"


@pytest.mark.asyncio
async def test_subq_missing_key_returns_401(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "auth_file_exists", lambda: False)
    bridge = AnthropicBridge(ProxyConfig(openrouter_api_key="or-key"))

    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/messages",
            json={
                "model": "subq/subq-savant-1.4",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

    assert response.status_code == 401
    assert "SUBQ_API_KEY" in response.json()["error"]["message"]


def test_subq_payload_sanitization_and_constraints() -> None:
    provider = SubQProvider("subq/subq-savant-1.4", "subq-key")

    payload: dict[str, Any] = {
        "model": "subq/subq-savant-1.4",
        "temperature": 0.2,
        "max_tokens": 1024,
        "session_id": "sess-123",
        "thinking": {"type": "disabled"},
        "system": [
            {
                "type": "text",
                "text": "You are helpful.",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string", "format": "uri"}},
                    "required": ["path"],
                },
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Read foo.py",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "internal thoughts",
                        "signature": "or_rd:abc",
                    },
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "read_file",
                        "input": {"path": "foo.py"},
                        "cache_control": {"type": "ephemeral"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "content": "print(1)",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
        ],
    }

    req = provider._build_request_payload(payload)

    assert req["model"] == "subq-savant-1.4"
    assert req["temperature"] == 1
    assert req["reasoning_effort"] == "low"
    assert "max_tokens" not in req
    assert "max_completion_tokens" not in req
    assert "reasoning" not in req
    assert "stream_options" not in req
    assert "usage" not in req
    assert "cache_control" not in req
    assert req["metadata"] == {"session_id": "sess-123"}

    # System collapsed cleanly without cache_control
    assert req["messages"][0] == {"role": "system", "content": "You are helpful."}

    # User message content parts have no cache_control
    assert req["messages"][1]["content"] == [{"type": "text", "text": "Read foo.py"}]

    # Assistant message has no reasoning/reasoning_details/cache_control
    assistant_msg = req["messages"][2]
    assert assistant_msg["role"] == "assistant"
    assert "reasoning" not in assistant_msg
    assert "reasoning_content" not in assistant_msg
    assert "reasoning_details" not in assistant_msg
    assert "cache_control" not in assistant_msg["tool_calls"][0]

    # Tool result message has no cache_control
    tool_msg = req["messages"][3]
    assert tool_msg == {
        "role": "tool",
        "content": "print(1)",
        "tool_call_id": "call_1",
    }

    # Tools have no cache_control and URI format was sanitized
    assert "cache_control" not in req["tools"][0]
    assert "format" not in req["tools"][0]["function"]["parameters"]["properties"]["path"]


def test_subq_reasoning_effort_and_large_max_tokens() -> None:
    provider = SubQProvider("subq/subq-savant-1.4", "subq-key")

    req_high = provider._build_request_payload(
        {
            "max_tokens": 32000,
            "thinking": {"type": "enabled", "budget_tokens": 16000},
            "messages": [{"role": "user", "content": "Hi"}],
        }
    )
    assert req_high["reasoning_effort"] == "high"
    assert req_high["max_tokens"] == 32000

    req_max = provider._build_request_payload(
        {
            "output_config": {"effort": "xhigh"},
            "messages": [{"role": "user", "content": "Hi"}],
        }
    )
    assert req_max["reasoning_effort"] == "max"

    req_none_effort = provider._build_request_payload(
        {
            "output_config": {"effort": "none"},
            "messages": [{"role": "user", "content": "Hi"}],
        }
    )
    assert req_none_effort["reasoning_effort"] == "low"


@pytest.mark.asyncio
async def test_subq_streaming_encrypted_reasoning_suppressed_across_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        (
            'data: {"id":"c1","model":"subq-savant-1.4","choices":[{"index":0,'
            '"delta":{"role":"assistant","reasoning":"rt"},"finish_reason":null}]}\n\n'
        ),
        (
            'data: {"id":"c1","model":"subq-savant-1.4","choices":[{"index":0,'
            '"delta":{"reasoning":"1.0."},"finish_reason":null}]}\n\n'
        ),
        (
            'data: {"id":"c1","model":"subq-savant-1.4","choices":[{"index":0,'
            '"delta":{"reasoning":"11qbV9PCA2QylGXNNBso=="},"finish_reason":null}]}\n\n'
        ),
        (
            'data: {"id":"c1","model":"subq-savant-1.4","choices":[{"index":0,'
            '"delta":{"content":"Sure, checking now."},"finish_reason":null}]}\n\n'
        ),
        (
            'data: {"id":"c1","model":"subq-savant-1.4","choices":[{"index":0,'
            '"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function",'
            '"function":{"name":"read_file","arguments":"{\\"path\\":\\"a.py\\"}"}}]},'
            '"finish_reason":"tool_calls"}]}\n\n'
        ),
        (
            'data: {"id":"c1","model":"subq-savant-1.4","choices":[],"usage":{'
            '"prompt_tokens":100,"prompt_tokens_details":{"cached_tokens":60},'
            '"completion_tokens":25,"completion_tokens_details":{"reasoning_tokens":10}}}\n\n'
        ),
        "data: [DONE]\n\n",
    ]
    monkeypatch.setattr(
        "anthropic_bridge.providers.subq.client.httpx.AsyncClient",
        fake_client_factory(chunks),
    )

    provider = SubQProvider("subq/subq-savant-1.4", "subq-key")
    events = await collect_events(
        provider.handle({"messages": [{"role": "user", "content": "Check a.py"}]})
    )

    assert not any(ev == "error" for ev, _ in events)
    assert ("message_stop", {"type": "message_stop"}) in events
    assert not any(
        ev == "content_block_start"
        and data["content_block"].get("type") == "thinking"
        for ev, data in events
    )
    assert not any(
        ev == "content_block_delta"
        and data["delta"].get("type") == "thinking_delta"
        for ev, data in events
    )
    assert any(
        ev == "content_block_delta"
        and data["delta"].get("type") == "text_delta"
        and data["delta"].get("text") == "Sure, checking now."
        for ev, data in events
    )
    assert any(
        ev == "content_block_start"
        and data["content_block"].get("type") == "tool_use"
        and data["content_block"].get("name") == "read_file"
        for ev, data in events
    )

    msg_deltas = [data for ev, data in events if ev == "message_delta"]
    assert len(msg_deltas) == 1
    assert msg_deltas[0]["delta"]["stop_reason"] == "tool_use"
    assert msg_deltas[0]["usage"] == {
        "input_tokens": 40,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 60,
        "output_tokens": 25,
    }


@pytest.mark.asyncio
async def test_subq_streaming_plaintext_reasoning_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        (
            'data: {"id":"c1","model":"subq-savant-1.4","choices":[{"index":0,'
            '"delta":{"role":"assistant","reasoning":"Let me check."},"finish_reason":null}]}\n\n'
        ),
        (
            'data: {"id":"c1","model":"subq-savant-1.4","choices":[{"index":0,'
            '"delta":{"content":"Done."},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":20,"completion_tokens":5}}\n\n'
        ),
        "data: [DONE]\n\n",
    ]
    monkeypatch.setattr(
        "anthropic_bridge.providers.subq.client.httpx.AsyncClient",
        fake_client_factory(chunks),
    )

    provider = SubQProvider("subq/subq-savant-1.4", "subq-key")
    events = await collect_events(
        provider.handle({"messages": [{"role": "user", "content": "Hi"}]})
    )

    assert any(
        ev == "content_block_delta"
        and data["delta"].get("type") == "thinking_delta"
        and data["delta"].get("thinking") == "Let me check."
        for ev, data in events
    )
    assert any(
        ev == "content_block_delta"
        and data["delta"].get("type") == "text_delta"
        and data["delta"].get("text") == "Done."
        for ev, data in events
    )


@pytest.mark.asyncio
async def test_subq_stream_without_done_emits_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        (
            'data: {"id":"c1","model":"subq-savant-1.4","choices":[{"index":0,'
            '"delta":{"content":"Partial"},"finish_reason":null}]}\n\n'
        ),
    ]
    monkeypatch.setattr(
        "anthropic_bridge.providers.subq.client.httpx.AsyncClient",
        fake_client_factory(chunks),
    )

    provider = SubQProvider("subq/subq-savant-1.4", "subq-key")
    events = await collect_events(
        provider.handle({"messages": [{"role": "user", "content": "Hi"}]})
    )

    assert any(
        ev == "error" and "[DONE]" in data["error"]["message"]
        for ev, data in events
    )


@pytest.mark.asyncio
async def test_subq_non_stream_end_to_end_via_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [
        (
            'data: {"id":"c1","model":"subq-savant-1.4","choices":[{"index":0,'
            '"delta":{"reasoning":"Thinking..."},"finish_reason":null}]}\n\n'
        ),
        (
            'data: {"id":"c1","model":"subq-savant-1.4","choices":[{"index":0,'
            '"delta":{"content":"Hello from SubQ!"},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":10,"completion_tokens":5}}\n\n'
        ),
        "data: [DONE]\n\n",
    ]
    monkeypatch.setattr(
        "anthropic_bridge.providers.subq.client.httpx.AsyncClient",
        fake_client_factory(chunks),
    )

    bridge = AnthropicBridge(ProxyConfig(subq_api_key="subq-key"))
    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/messages",
            json={
                "model": "subq/subq-savant-1.4",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["role"] == "assistant"
    assert body["stop_reason"] == "end_turn"
    assert body["content"] == [
        {"type": "thinking", "thinking": "Thinking..."},
        {"type": "text", "text": "Hello from SubQ!"},
    ]


def test_subq_inline_deferred_tools_and_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = SubQProvider("subq/subq-savant-1.4", "subq-key")

    payload: dict[str, Any] = {
        "system": "Static system",
        "tools": [
            {
                "name": "Bash",
                "description": "Run shell",
                "input_schema": {"type": "object", "properties": {}},
            },
            {
                "name": "DeferredToolPlaceholder",
                "description": "never call",
                "input_schema": {"type": "object", "properties": {}},
                "defer_loading": True,
            },
            {
                "name": "CronList",
                "description": "List cron jobs",
                "input_schema": {"type": "object", "properties": {}},
                "defer_loading": True,
            },
            {
                "name": "ToolSearch",
                "description": "Search deferred tools",
                "input_schema": {"type": "object", "properties": {}},
            },
        ],
        "messages": [
            {"role": "user", "content": "Load CronList"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "ts_1",
                        "name": "ToolSearch",
                        "input": {"query": "select:CronList"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "ts_1",
                        "content": [
                            {"type": "tool_reference", "tool_name": "CronList"}
                        ],
                    }
                ],
            },
        ],
    }

    # Default on SubQ keeps deferred tools in top-level tools[] because
    # subq-savant-1.4 cannot reliably invoke undeclared inline tools
    legacy_req = provider._build_request_payload(payload)
    assert len(legacy_req["tools"]) == 4
    assert "<functions>" not in legacy_req["messages"][-1]["content"]

    # Env override = 1 opts into inline deferred tool resolution
    monkeypatch.setenv("ANTHROPIC_BRIDGE_INLINE_DEFERRED_TOOLS", "1")
    req = provider._build_request_payload(payload)
    assert [t["function"]["name"] for t in req["tools"]] == ["Bash", "ToolSearch"]
    assert "<functions>" in req["messages"][-1]["content"]
    assert '"name": "CronList"' in req["messages"][-1]["content"]

    # Forced tool_choice keeps the deferred tool in tools[] even when inline mode is on
    forced_req = provider._build_request_payload(
        {**payload, "tool_choice": {"type": "tool", "name": "CronList"}}
    )
    assert [t["function"]["name"] for t in forced_req["tools"]] == [
        "Bash",
        "CronList",
        "ToolSearch",
    ]
