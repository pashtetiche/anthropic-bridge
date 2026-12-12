import json
from typing import Any

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from anthropic_bridge.server import AnthropicBridge, ProxyConfig
from anthropic_bridge.telemetry import (
    SessionTelemetryTracker,
    format_duration,
    format_tokens_compact,
    format_usd,
)

from .conftest import CALCULATOR_TOOL, FakeStreamResponse


def _conv_payload(
    *,
    first_user: str = "Fix the login bug",
    model: str = "google/gemini-4-neon",
    session_id: str = "sess-1",
    has_tools: bool = True,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "session_id": session_id,
        "messages": [
            {"role": "system", "content": "Static system prompt."},
            {"role": "user", "content": first_user},
        ],
    }
    if has_tools:
        payload["tools"] = [{"type": "function", "function": {"name": "Read", "parameters": {}}}]
    return payload


def _singleturn_verifier_payload(session_id: str = "sess-1") -> dict[str, Any]:
    return {
        "model": "tencent/hy4-flash",
        "session_id": session_id,
        "messages": [
            {"role": "system", "content": "Classify whether this bash command is safe."},
            {"role": "user", "content": "rm -rf /tmp/foo"},
        ],
    }


def test_formatting_helpers() -> None:
    assert format_tokens_compact(850) == "850"
    assert format_tokens_compact(41_200) == "41.2k"
    assert format_tokens_compact(1_250_000) == "1.25M"

    assert format_usd(0.0) == "$0"
    assert format_usd(0.0025) == "$0.0025"
    assert format_usd(0.008) == "$0.008"
    assert format_usd(0.18) == "$0.18"
    assert format_usd(2.4) == "$2.40"

    assert format_duration(42) == "42s"
    assert format_duration(190) == "3m10s"
    assert format_duration(3725) == "1h02m"


def test_tracker_cache_miss_and_provider_switch() -> None:
    tracker = SessionTelemetryTracker(cache_miss_threshold=0.20)
    payload = _conv_payload()

    r1 = tracker.record_turn(
        session_id="sess-1",
        target_model="google/gemini-4-neon",
        payload=payload,
        actual_model="google/gemini-4-neon",
        actual_provider="Google",
        prompt_tokens=20_000,
        cached_tokens=18_800,
        completion_tokens=150,
        cost=0.015,
        elapsed_s=2.0,
        tool_use_ids=("toolu_1",),
        now_wall=1_700_000_000.0,
        now_mono=100.0,
    )
    assert r1 is not None

    resp1 = tracker.build_hook_response(
        {
            "hook_event_name": "PostToolBatch",
            "session_id": "sess-1",
            "tool_calls": [{"tool_use_id": "toolu_1", "tool_name": "Read"}],
        },
        now_wall=1_700_000_001.0,
        now_mono=101.0,
    )
    ctx1 = resp1["hookSpecificOutput"]["additionalContext"]
    assert resp1["hookSpecificOutput"]["hookEventName"] == "PostToolBatch"
    assert "turn 1" in ctx1
    assert "ctx 20.0k" in ctx1
    assert "cache 94%" in ctx1
    assert "cost +$0.01 / $0.01" in ctx1 or "cost +$0.02 / $0.02" in ctx1
    assert "google/gemini-4-neon @ Google" in ctx1

    # Turn 2: sudden cache miss + upstream provider switch
    r2 = tracker.record_turn(
        session_id="sess-1",
        target_model="google/gemini-4-neon",
        payload=payload,
        actual_model="google/gemini-4-neon",
        actual_provider="Google AI Studio",
        prompt_tokens=148_200,
        cached_tokens=0,
        completion_tokens=200,
        cost=2.40,
        elapsed_s=4.5,
        tool_use_ids=("toolu_2",),
        now_wall=1_700_000_120.0,
        now_mono=220.0,
    )
    assert r2 is not None

    resp2 = tracker.build_hook_response(
        {
            "hook_event_name": "PostToolBatch",
            "session_id": "sess-1",
            "tool_calls": [{"tool_use_id": "toolu_2", "tool_name": "Bash"}],
        },
        now_wall=1_700_000_121.0,
        now_mono=221.0,
    )
    ctx2 = resp2["hookSpecificOutput"]["additionalContext"]
    assert "turn 2" in ctx2
    assert "ctx 148.2k" in ctx2
    assert "cache 0% (MISS, prev 94%, provider Google->Google AI Studio)" in ctx2
    assert "+$2.40" in ctx2


def test_tracker_isolates_subagents_and_singleturn_verifiers() -> None:
    tracker = SessionTelemetryTracker()
    main_payload = _conv_payload(first_user="Refactor auth module")
    subagent_payload = _conv_payload(
        first_user="Search for all callers of verify_token",
        model="google/gemini-4-carbon",
    )

    # Main agent turn 1
    tracker.record_turn(
        session_id="sess-shared",
        target_model="google/gemini-4-neon",
        payload=main_payload,
        actual_model="google/gemini-4-neon",
        actual_provider="Google",
        prompt_tokens=50_000,
        cached_tokens=45_000,
        cost=0.10,
        tool_use_ids=("toolu_main_1",),
        now_mono=100.0,
    )

    # Explore subagent turn 1 under the same session_id
    tracker.record_turn(
        session_id="sess-shared",
        target_model="google/gemini-4-carbon",
        payload=subagent_payload,
        actual_model="google/gemini-4-carbon",
        actual_provider="Google",
        prompt_tokens=12_000,
        cached_tokens=0,
        cost=0.02,
        tool_use_ids=("toolu_sub_1",),
        now_mono=105.0,
    )

    # Auto-mode singleturn bash verifier under the same session_id
    verifier_res = tracker.record_turn(
        session_id="sess-shared",
        target_model="tencent/hy4-flash",
        payload=_singleturn_verifier_payload(session_id="sess-shared"),
        actual_model="tencent/hy4-flash",
        actual_provider="Tencent",
        prompt_tokens=3_000,
        cached_tokens=0,
        cost=0.005,
        now_mono=106.0,
    )
    assert verifier_res is None

    # Hook for main agent's tool_use_id resolves to main agent's turn (50k, 90%)
    main_hook = tracker.build_hook_response(
        {
            "hook_event_name": "PostToolBatch",
            "session_id": "sess-shared",
            "tool_calls": [{"tool_use_id": "toolu_main_1"}],
        },
        now_mono=107.0,
    )
    main_ctx = main_hook["hookSpecificOutput"]["additionalContext"]
    assert "ctx 50.0k" in main_ctx
    assert "cache 90%" in main_ctx
    assert "google/gemini-4-neon @ Google" in main_ctx

    # Hook for subagent's tool_use_id resolves to subagent's turn (12k, 0%)
    # and reflects total session spend ($0.125 rounded -> $0.12)
    sub_hook = tracker.build_hook_response(
        {
            "hook_event_name": "PostToolBatch",
            "session_id": "sess-shared",
            "tool_calls": [{"tool_use_id": "toolu_sub_1"}],
        },
        now_mono=108.0,
    )
    sub_ctx = sub_hook["hookSpecificOutput"]["additionalContext"]
    assert "ctx 12.0k" in sub_ctx
    assert "google/gemini-4-carbon @ Google" in sub_ctx
    assert "(session $0.12)" in sub_ctx


def test_tracker_deduplication_and_user_prompt_idle() -> None:
    tracker = SessionTelemetryTracker()
    payload = _conv_payload()

    tracker.record_turn(
        session_id="sess-dedup",
        target_model="anthropic/claude-sonnet-4",
        payload=payload,
        actual_model="anthropic/claude-sonnet-4",
        actual_provider="Anthropic",
        prompt_tokens=30_000,
        cached_tokens=24_000,
        cache_write_tokens=3_000,
        cost=0.05,
        tool_use_ids=("toolu_a", "toolu_b"),
        now_mono=100.0,
    )

    # PostToolUse firing concurrently for 2 parallel tools from the same turn
    first = tracker.build_hook_response(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "sess-dedup",
            "tool_use_id": "toolu_a",
        },
        now_mono=101.0,
    )
    second = tracker.build_hook_response(
        {
            "hook_event_name": "PostToolUse",
            "session_id": "sess-dedup",
            "tool_use_id": "toolu_b",
        },
        now_mono=101.5,
    )
    assert "write 3.0k" in first["hookSpecificOutput"]["additionalContext"]
    assert second == {}

    # Immediate UserPromptSubmit for same already-served turn -> suppressed
    immediate_user = tracker.build_hook_response(
        {"hook_event_name": "UserPromptSubmit", "session_id": "sess-dedup"},
        now_mono=110.0,
    )
    assert immediate_user == {}

    # User returns 10 minutes later -> reported with idle duration
    delayed_user = tracker.build_hook_response(
        {"hook_event_name": "UserPromptSubmit", "session_id": "sess-dedup"},
        now_mono=700.0,
    )
    assert "idle 10m00s" in delayed_user["hookSpecificOutput"]["additionalContext"]

    # SessionStart only injects on resume, not fresh startup
    assert (
        tracker.build_hook_response(
            {
                "hook_event_name": "SessionStart",
                "session_id": "sess-dedup",
                "source": "startup",
            },
            now_mono=705.0,
        )
        == {}
    )
    resumed = tracker.build_hook_response(
        {
            "hook_event_name": "SessionStart",
            "session_id": "sess-dedup",
            "source": "resume",
        },
        now_mono=705.0,
    )
    assert "turn 1" in resumed["hookSpecificOutput"]["additionalContext"]


@pytest.mark.asyncio
async def test_e2e_openrouter_stream_to_telemetry_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sse_lines = [
        f"data: {json.dumps({'model': 'google/gemini-4-neon', 'provider': 'Google', 'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'call_calc_1', 'type': 'function', 'function': {'name': 'calculate', 'arguments': '{\"expression\":\"2+2\"}'}}]}}]})}\n\n",
        f"data: {json.dumps({'model': 'google/gemini-4-neon', 'provider': 'Google', 'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}], 'usage': {'prompt_tokens': 16000, 'completion_tokens': 45, 'cost': 0.012, 'prompt_tokens_details': {'cached_tokens': 14400, 'cache_write_tokens': 0}, 'completion_tokens_details': {'reasoning_tokens': 12}}})}\n\n",
        "data: [DONE]\n\n",
    ]

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        def stream(self, *args: Any, **kwargs: Any) -> FakeStreamResponse:
            return FakeStreamResponse(sse_lines)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    bridge = AnthropicBridge(
        ProxyConfig(openrouter_api_key="test-key", cache_miss_debug=False)
    )

    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        # Before any turn -> fail-open empty JSON
        empty_hook = await client.post(
            "/hooks/telemetry",
            json={
                "hook_event_name": "PostToolBatch",
                "session_id": "sess-e2e",
                "tool_calls": [],
            },
        )
        assert empty_hook.status_code == 200
        assert empty_hook.json() == {}

        # Invalid JSON -> fail-open empty JSON
        bad_hook = await client.post(
            "/hooks/telemetry",
            content=b"not-json",
            headers={"content-type": "application/json"},
        )
        assert bad_hook.status_code == 200
        assert bad_hook.json() == {}

        # Send Anthropic /v1/messages turn with a tool call
        msg_resp = await client.post(
            "/v1/messages",
            headers={"x-claude-code-session-id": "sess-e2e"},
            json={
                "model": "openrouter/google/gemini-4-neon",
                "max_tokens": 512,
                "stream": True,
                "system": "You are helpful.",
                "tools": [CALCULATOR_TOOL],
                "messages": [{"role": "user", "content": "Compute 2+2"}],
            },
        )
        assert msg_resp.status_code == 200
        assert "call_calc_1" in msg_resp.text

        # Now Claude Code fires PostToolBatch HTTP hook
        hook_resp = await client.post(
            "/hooks/telemetry",
            json={
                "hook_event_name": "PostToolBatch",
                "session_id": "sess-e2e",
                "tool_calls": [
                    {
                        "tool_name": "calculate",
                        "tool_use_id": "call_calc_1",
                        "tool_response": "4",
                    }
                ],
            },
        )
        assert hook_resp.status_code == 200
        body = hook_resp.json()
        assert body["hookSpecificOutput"]["hookEventName"] == "PostToolBatch"
        ctx = body["hookSpecificOutput"]["additionalContext"]
        assert "turn 1" in ctx
        assert "ctx 16.0k" in ctx
        assert "cache 90%" in ctx
        assert "cost +$0.01 / $0.01" in ctx
        assert "google/gemini-4-neon @ Google" in ctx

        # Snapshot endpoint returns full JSON telemetry
        snap = await client.get("/v1/telemetry/sess-e2e")
        assert snap.status_code == 200
        snap_body = snap.json()
        assert snap_body["latest_turn"]["prompt_tokens"] == 16000
        assert snap_body["latest_turn"]["cached_tokens"] == 14400
        assert snap_body["latest_turn"]["tool_use_ids"] == ["call_calc_1"]

        missing_snap = await client.get("/v1/telemetry/does-not-exist")
        assert missing_snap.status_code == 404


@pytest.mark.asyncio
async def test_e2e_subq_stream_to_telemetry_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sse_lines = [
        f"data: {json.dumps({'model': 'subq-savant-1.4', 'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'call_subq_1', 'type': 'function', 'function': {'name': 'calculate', 'arguments': '{\"expression\":\"3+3\"}'}}]}}]})}\n\n",
        f"data: {json.dumps({'model': 'subq-savant-1.4', 'choices': [{'delta': {}, 'finish_reason': 'tool_calls'}], 'usage': {'prompt_tokens': 12000, 'completion_tokens': 30, 'prompt_tokens_details': {'cached_tokens': 9600}, 'completion_tokens_details': {'reasoning_tokens': 10}}})}\n\n",
        "data: [DONE]\n\n",
    ]

    class FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> "FakeAsyncClient":
            return self

        async def __aexit__(self, *args: Any) -> None:
            return None

        def stream(self, *args: Any, **kwargs: Any) -> FakeStreamResponse:
            return FakeStreamResponse(sse_lines)

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    bridge = AnthropicBridge(
        ProxyConfig(subq_api_key="test-subq-key", cache_miss_debug=False)
    )

    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        msg_resp = await client.post(
            "/v1/messages",
            headers={"x-claude-code-session-id": "sess-subq-e2e"},
            json={
                "model": "subq/subq-savant-1.4",
                "max_tokens": 20000,
                "stream": True,
                "system": "You are helpful.",
                "tools": [CALCULATOR_TOOL],
                "messages": [{"role": "user", "content": "Compute 3+3"}],
            },
        )
        assert msg_resp.status_code == 200
        assert "call_subq_1" in msg_resp.text

        hook_resp = await client.post(
            "/hooks/telemetry",
            json={
                "hook_event_name": "PostToolBatch",
                "session_id": "sess-subq-e2e",
                "tool_calls": [
                    {
                        "tool_name": "calculate",
                        "tool_use_id": "call_subq_1",
                        "tool_response": "6",
                    }
                ],
            },
        )
        assert hook_resp.status_code == 200
        body = hook_resp.json()
        assert body["hookSpecificOutput"]["hookEventName"] == "PostToolBatch"
        ctx = body["hookSpecificOutput"]["additionalContext"]
        assert "turn 1" in ctx
        assert "ctx 12.0k" in ctx
        assert "cache 80%" in ctx
        assert "cost" not in ctx
        assert "subq-savant-1.4 @ SubQ" in ctx

        snap = await client.get("/v1/telemetry/sess-subq-e2e")
        assert snap.status_code == 200
        assert snap.json()["latest_turn"]["actual_provider"] == "SubQ"
