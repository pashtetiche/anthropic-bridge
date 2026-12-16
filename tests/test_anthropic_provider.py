import json
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from anthropic_bridge import server as server_module
from anthropic_bridge.providers.anthropic import AnthropicProvider
from anthropic_bridge.providers.anthropic import client as anthropic_client_module
from anthropic_bridge.providers.openrouter import OpenRouterProvider
from anthropic_bridge.server import AnthropicBridge, ProxyConfig

from .conftest import FakeAsyncClient, collect_events


def test_anthropic_routing_strict_prefix_and_no_unprefixed_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server_module, "auth_file_exists", lambda: False)

    # Without anthropic_api_key: anthropic/* returns None, unprefixed goes to OpenRouter
    bridge_no_direct = AnthropicBridge(ProxyConfig(openrouter_api_key="or-key"))
    assert bridge_no_direct._get_provider("anthropic/claude-sonnet-4-6") is None
    assert isinstance(
        bridge_no_direct._get_provider("claude-sonnet-4-6"), OpenRouterProvider
    )

    # With anthropic_api_key ONLY: anthropic/* routes to AnthropicProvider,
    # unprefixed claude-* does NOT accidentally fall back to AnthropicProvider.
    bridge_direct_only = AnthropicBridge(ProxyConfig(anthropic_api_key="ant-key"))
    p_direct = bridge_direct_only._get_provider("anthropic/claude-sonnet-4-6")
    assert isinstance(p_direct, AnthropicProvider)
    assert p_direct.target_model == "claude-sonnet-4-6"
    assert bridge_direct_only._get_provider("claude-sonnet-4-6") is None

    # With both configured: unprefixed still prefers OpenRouter, explicit anthropic/* uses AnthropicProvider
    bridge_both = AnthropicBridge(
        ProxyConfig(openrouter_api_key="or-key", anthropic_api_key="ant-key")
    )
    assert isinstance(
        bridge_both._get_provider("claude-sonnet-4-6"), OpenRouterProvider
    )
    assert isinstance(
        bridge_both._get_provider("anthropic/claude-opus-4-6"), AnthropicProvider
    )


@pytest.mark.asyncio
async def test_anthropic_missing_key_returns_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server_module, "auth_file_exists", lambda: False)
    bridge = AnthropicBridge(ProxyConfig(openrouter_api_key="or-key"))

    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/messages",
            json={
                "model": "anthropic/claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )

    assert response.status_code == 401
    assert "ANTHROPIC_API_KEY_CUSTOM_30d" in response.json()["error"]["message"]


@pytest.mark.asyncio
async def test_anthropic_passthrough_headers_payload_and_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server_module, "auth_file_exists", lambda: False)

    captured: dict[str, Any] = {}
    sse_chunks = [
        (
            "event: message_start\n"
            + "data: "
            + json.dumps(
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_native_1",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-sonnet-4-6-20260219",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": 1200,
                            "cache_creation_input_tokens": 800,
                            "cache_read_input_tokens": 8000,
                            "output_tokens": 1,
                        },
                    },
                }
            )
            + "\n\n"
        ),
        (
            "event: content_block_start\n"
            + "data: "
            + json.dumps(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "thinking",
                        "thinking": "",
                        "signature": "",
                    },
                }
            )
            + "\n\n"
        ),
        (
            "event: content_block_delta\n"
            + "data: "
            + json.dumps(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "Step 1"},
                }
            )
            + "\n\n"
        ),
        (
            "event: content_block_delta\n"
            + "data: "
            + json.dumps(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "signature_delta", "signature": "sig_native_123"},
                }
            )
            + "\n\n"
        ),
        (
            "event: content_block_stop\n"
            + 'data: {"type": "content_block_stop", "index": 0}\n\n'
        ),
        (
            "event: content_block_start\n"
            + "data: "
            + json.dumps(
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_native_1",
                        "name": "Read",
                        "input": {},
                    },
                }
            )
            + "\n\n"
        ),
        (
            "event: content_block_delta\n"
            + "data: "
            + json.dumps(
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"file_path":"README.md"}',
                    },
                }
            )
            + "\n\n"
        ),
        (
            "event: content_block_stop\n"
            + 'data: {"type": "content_block_stop", "index": 1}\n\n'
        ),
        (
            "event: message_delta\n"
            + "data: "
            + json.dumps(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                    "usage": {"output_tokens": 42},
                }
            )
            + "\n\n"
        ),
        'event: message_stop\ndata: {"type": "message_stop"}\n\n',
    ]

    class CapturingClient(FakeAsyncClient):
        def stream(self, method: str, url: str, **kwargs: Any):
            captured["method"] = method
            captured["url"] = url
            captured["headers"] = kwargs.get("headers")
            captured["json"] = kwargs.get("json")
            return super().stream(method, url, **kwargs)

    monkeypatch.setattr(
        anthropic_client_module.httpx,
        "AsyncClient",
        lambda *args, **kwargs: CapturingClient(sse_chunks, **kwargs),
    )

    bridge = AnthropicBridge(ProxyConfig(anthropic_api_key="real-custom-key"))
    req_body = {
        "model": "anthropic/claude-sonnet-4-6",
        "max_tokens": 16000,
        "stream": True,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
        "system": [
            {
                "type": "text",
                "text": "System prompt",
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "tools": [
            {
                "name": "Read",
                "description": "Read file",
                "input_schema": {"type": "object", "properties": {}},
                "defer_loading": True,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Read README.md"}],
            }
        ],
    }

    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        resp = await client.post(
            "/v1/messages",
            headers={
                "x-api-key": "dummy-client-key",
                "x-claude-code-session-id": "sess-native-1",
                "anthropic-version": "2023-06-01",
                "anthropic-beta": "interleaved-thinking-2025-05-14,prompt-caching-scope-2026-01-05",
            },
            json=req_body,
        )
        assert resp.status_code == 200
        assert "toolu_native_1" in resp.text
        assert "sig_native_123" in resp.text

        # Telemetry should be recorded synchronously before message_stop
        hook_resp = await client.post(
            "/hooks/telemetry",
            json={
                "hook_event_name": "PostToolBatch",
                "session_id": "sess-native-1",
                "tool_calls": [{"tool_use_id": "toolu_native_1"}],
            },
        )
        assert hook_resp.status_code == 200
        hook_text = hook_resp.json()["hookSpecificOutput"]["additionalContext"]
        assert "ctx 10.0k" in hook_text
        assert "cache 80%" in hook_text
        assert "write 800" in hook_text
        assert "claude-sonnet-4-6-20260219 @ Anthropic" in hook_text

    assert captured["method"] == "POST"
    assert captured["url"] == anthropic_client_module.ANTHROPIC_API_URL
    assert captured["headers"]["x-api-key"] == "real-custom-key"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert (
        captured["headers"]["anthropic-beta"]
        == "interleaved-thinking-2025-05-14,prompt-caching-scope-2026-01-05"
    )
    assert captured["json"]["model"] == "claude-sonnet-4-6"
    assert "session_id" not in captured["json"]
    assert captured["json"]["tools"][0]["defer_loading"] is True
    assert captured["json"]["system"][0]["cache_control"] == {"type": "ephemeral"}


@pytest.mark.asyncio
async def test_anthropic_non_stream_and_error_passthrough(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(server_module, "auth_file_exists", lambda: False)

    sse_chunks = [
        (
            "event: message_start\n"
            + 'data: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","model":"claude-sonnet-4-6","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":1}}}\n\n'
        ),
        (
            "event: content_block_start\n"
            + 'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
        ),
        (
            "event: content_block_delta\n"
            + 'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello native!"}}\n\n'
        ),
        'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
        (
            "event: message_delta\n"
            + 'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":5}}\n\n'
        ),
        'event: message_stop\ndata: {"type":"message_stop"}\n\n',
    ]

    monkeypatch.setattr(
        anthropic_client_module.httpx,
        "AsyncClient",
        lambda *args, **kwargs: FakeAsyncClient(sse_chunks, **kwargs),
    )

    bridge = AnthropicBridge(ProxyConfig(anthropic_api_key="real-custom-key"))
    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        resp = await client.post(
            "/v1/messages",
            json={
                "model": "anthropic/claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "Hi"}],
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"] == "claude-sonnet-4-6"
    assert body["content"] == [{"type": "text", "text": "Hello native!"}]
    assert body["usage"]["output_tokens"] == 5


@pytest.mark.asyncio
async def test_anthropic_transient_429_retries_once_and_non_retryable_400_returns_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fast_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(anthropic_client_module.asyncio, "sleep", fast_sleep)

    attempts = 0

    class RetryResponse:
        def __init__(self, status_code: int, body: bytes = b"", chunks: list[str] | None = None):
            self.status_code = status_code
            self._body = body
            self._chunks = chunks or []

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        async def aread(self) -> bytes:
            return self._body

        async def aiter_text(self):
            for chunk in self._chunks:
                yield chunk

    class RetryClient:
        def __init__(self, **_: Any):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        def stream(self, *args: Any, **kwargs: Any):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return RetryResponse(
                    429,
                    body=json.dumps(
                        {
                            "type": "error",
                            "error": {
                                "type": "rate_limit_error",
                                "message": "Rate limited",
                            },
                        }
                    ).encode(),
                )
            return RetryResponse(
                200,
                chunks=[
                    'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_ok","type":"message","role":"assistant","model":"claude-sonnet-4-6","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":5,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":1}}}\n\n',
                    'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n',
                    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Recovered"}}\n\n',
                    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
                    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}\n\n',
                    'event: message_stop\ndata: {"type":"message_stop"}\n\n',
                ],
            )

    monkeypatch.setattr(anthropic_client_module.httpx, "AsyncClient", RetryClient)

    provider = AnthropicProvider("anthropic/claude-sonnet-4-6", "ant-key")
    events = await collect_events(
        provider.handle(
            {
                "model": "anthropic/claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )
    assert attempts == 2
    assert any(
        ev == "content_block_delta" and data.get("delta", {}).get("text") == "Recovered"
        for ev, data in events
    )

    # Non-retryable 400 passes through native error type & message without retry
    attempts_400 = 0

    class Error400Client:
        def __init__(self, **_: Any):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        def stream(self, *args: Any, **kwargs: Any):
            nonlocal attempts_400
            attempts_400 += 1
            return RetryResponse(
                400,
                body=json.dumps(
                    {
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": "bad beta header",
                        },
                    }
                ).encode(),
            )

    monkeypatch.setattr(anthropic_client_module.httpx, "AsyncClient", Error400Client)
    err_events = await collect_events(
        provider.handle(
            {
                "model": "anthropic/claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
    )
    assert attempts_400 == 1
    assert any(
        ev == "error"
        and data.get("error", {}).get("type") == "invalid_request_error"
        and data.get("error", {}).get("message") == "bad beta header"
        for ev, data in err_events
    )


def test_main_reads_custom_30d_and_ignores_client_anthropic_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import anthropic_bridge.__main__ as main_mod

    captured_kwargs: dict[str, Any] = {}

    def fake_create_app(**kwargs: Any):
        captured_kwargs.update(kwargs)
        return object()

    monkeypatch.setattr(main_mod, "create_app", fake_create_app)
    monkeypatch.setattr(main_mod.uvicorn, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(main_mod, "setup_debug_log_file", lambda: None)
    monkeypatch.setattr(main_mod, "setup_access_logging", lambda: {})
    monkeypatch.setattr("sys.argv", ["anthropic-bridge", "--no-cache-miss-debug"])

    # Even if ANTHROPIC_API_KEY is set/empty for client use, bridge does NOT use it
    monkeypatch.setenv("ANTHROPIC_API_KEY", "should-be-ignored-for-server")
    monkeypatch.delenv("ANTHROPIC_API_KEY_CUSTOM_30d", raising=False)
    monkeypatch.delenv("ANTHROPIC_DIRECT_API_KEY", raising=False)
    main_mod.main()
    assert captured_kwargs["anthropic_api_key"] is None

    # Setting ANTHROPIC_API_KEY_CUSTOM_30d enables Anthropic Direct provider
    captured_kwargs.clear()
    monkeypatch.setenv("ANTHROPIC_API_KEY_CUSTOM_30d", "custom-30d-token")
    main_mod.main()
    assert captured_kwargs["anthropic_api_key"] == "custom-30d-token"
