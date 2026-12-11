import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from anthropic_bridge.__main__ import (
    _parse_max_files,
    _parse_threshold_pct,
    build_arg_parser,
)
from anthropic_bridge.cache_debug import (
    OpenRouterCacheMissTracker,
    classify_context_stream,
    compute_request_diff,
    sanitize_path_component,
)
from anthropic_bridge.server import AnthropicBridge, ProxyConfig

from .conftest import CALCULATOR_TOOL, WEATHER_TOOL, FakeStreamResponse


def _sample_openrouter_payload(
    *,
    model: str = "google/gemini-4-neon",
    session_id: str | None = "sess-abc-123",
    messages: list[dict[str, Any]] | None = None,
    tools: list[dict[str, Any]] | None = None,
    reasoning: dict[str, Any] | None = None,
    cache_control: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages
        or [
            {"role": "system", "content": "Static system prompt."},
            {"role": "user", "content": "Turn 1 user prompt."},
        ],
        "temperature": 1,
        "stream": True,
        "max_tokens": 16000,
    }
    if session_id is not None:
        payload["session_id"] = session_id
    if tools is not None:
        payload["tools"] = tools
    if reasoning is not None:
        payload["reasoning"] = reasoning
    if cache_control is not None:
        payload["cache_control"] = cache_control
    return payload


def _sse_response_chunks(
    *,
    text: str = "ok",
    model: str = "google/gemini-4-neon",
    provider: str = "Google",
    prompt_tokens: int = 10000,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    completion_tokens: int = 100,
    reasoning_tokens: int = 50,
    include_error: bool = False,
) -> list[str]:
    if include_error:
        return [
            f'data: {json.dumps({"model": model, "provider": provider, "error": {"code": 500, "message": "boom"}})}\n\n',
            "data: [DONE]\n\n",
        ]
    return [
        f'data: {json.dumps({"model": model, "provider": provider, "choices": [{"delta": {"content": text}}]})}\n\n',
        f'data: {json.dumps({"model": model, "provider": provider, "choices": [{"delta": {}, "finish_reason": "stop"}], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "prompt_tokens_details": {"cached_tokens": cached_tokens, "cache_write_tokens": cache_write_tokens}, "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}})}\n\n',
        "data: [DONE]\n\n",
    ]


def test_sanitize_path_component() -> None:
    assert sanitize_path_component("google/gemini-4-neon", "fb") == "google__gemini-4-neon"
    assert sanitize_path_component("@preset/gemini-4-neon", "fb") == "@preset__gemini-4-neon"
    assert sanitize_path_component("../../../etc/passwd", "fb") == "__..__..__etc__passwd"
    assert sanitize_path_component("...", "fb") == "fb"
    assert sanitize_path_component(None, "no-session") == "no-session"
    long_name = "a" * 200
    sanitized = sanitize_path_component(long_name, "fb")
    assert len(sanitized) <= 96
    assert "_" in sanitized


def test_tracker_threshold_and_lazy_writes(tmp_path: Path) -> None:
    tracker = OpenRouterCacheMissTracker(base_dir=tmp_path, threshold=0.20, max_files=10)
    tools = [{"type": "function", "function": {"name": "read", "parameters": {}}}]

    # Turn 1: cold start (0% hit) -> no previous request -> no file written, no dirs created
    p1 = _sample_openrouter_payload(tools=tools, reasoning={"effort": "high"})
    ev1 = tracker.record_and_check(
        session_id="sess-1",
        target_model="google/gemini-4-neon",
        payload=p1,
        actual_model="google/gemini-4-neon",
        actual_provider="Google",
        prompt_tokens=10000,
        cached_tokens=0,
    )
    assert ev1 is None
    assert not any(tmp_path.iterdir())

    # Turn 2: exactly 20% hit rate -> NOT below threshold -> no file written
    p2 = _sample_openrouter_payload(
        tools=tools,
        reasoning={"effort": "high"},
        messages=[
            *p1["messages"],
            {"role": "assistant", "content": "Answer 1"},
            {"role": "user", "content": "Turn 2"},
        ],
    )
    ev2 = tracker.record_and_check(
        session_id="sess-1",
        target_model="google/gemini-4-neon",
        payload=p2,
        actual_model="google/gemini-4-neon",
        actual_provider="Google",
        prompt_tokens=10000,
        cached_tokens=2000,
    )
    assert ev2 is None
    assert not any(tmp_path.iterdir())

    # Turn 3: 19% hit rate (< 20%) -> writes 1 dump containing p2 (previous) and p3 (current)
    p3 = _sample_openrouter_payload(
        tools=tools,
        reasoning={"effort": "high"},
        messages=[
            *p2["messages"],
            {"role": "assistant", "content": "Answer 2"},
            {"role": "user", "content": "Turn 3"},
        ],
    )
    ev3 = tracker.record_and_check(
        session_id="sess-1",
        target_model="google/gemini-4-neon",
        payload=p3,
        actual_model="google/gemini-4-neon",
        actual_provider="Google",
        prompt_tokens=10000,
        cached_tokens=1900,
        cache_write_tokens=8100,
        session_header="sess-1",
    )
    assert ev3 is not None
    assert ev3.file_path.exists()
    assert ev3.context_kind == "conversation"
    assert ev3.context_stream.startswith("conv_")
    assert ev3.file_path.parent == (
        tmp_path / "sess-1" / "google__gemini-4-neon" / ev3.context_stream
    )
    assert (tmp_path / "latest.json").is_symlink()
    assert (tmp_path / "latest.json").resolve() == ev3.file_path.resolve()

    data = json.loads(ev3.file_path.read_text(encoding="utf-8"))
    assert data["event"] == "cache_miss"
    assert data["session_id"] == "sess-1"
    assert data["target_model"] == "google/gemini-4-neon"
    assert data["context_stream"] == ev3.context_stream
    assert data["context_kind"] == "conversation"
    assert data["context_preview"]["tools_count"] == 1
    assert data["hit_rate_pct"] == 19.0
    assert data["threshold_pct"] == 20.0
    assert data["previous_request"] == p2
    assert data["current_request"] == p3
    assert data["previous_meta"]["prompt_tokens"] == 10000
    assert data["previous_meta"]["cached_tokens"] == 2000
    assert data["current_meta"]["cached_tokens"] == 1900
    assert data["current_meta"]["cache_write_tokens"] == 8100
    assert data["current_meta"]["request_headers"] == {"x-session-id": "sess-1"}
    assert data["diff_summary"]["prefix_identical"] is True
    assert data["diff_summary"]["changed_fields"] == []


def test_tracker_separates_sessions_and_models_and_rotates_max_10(tmp_path: Path) -> None:
    tracker = OpenRouterCacheMissTracker(base_dir=tmp_path, threshold=0.20, max_files=10)

    # Seed turn 1 + 14 consecutive misses for session A / model 1 -> keep only 10 newest
    written_paths: list[Path] = []
    for turn in range(1, 16):
        p = _sample_openrouter_payload(
            session_id="sess-A",
            model="google/gemini-4-neon",
            messages=[
                {"role": "system", "content": "sys"},
                {"role": "user", "content": f"msg {turn}"},
            ],
        )
        ev = tracker.record_and_check(
            session_id="sess-A",
            target_model="google/gemini-4-neon",
            payload=p,
            actual_model="google/gemini-4-neon",
            actual_provider="Google",
            prompt_tokens=10000,
            cached_tokens=0,
        )
        if ev is not None:
            written_paths.append(ev.file_path)

    assert len(written_paths) == 14
    model1_ctx_dir = written_paths[0].parent
    assert model1_ctx_dir.parent == tmp_path / "sess-A" / "google__gemini-4-neon"
    remaining = sorted(p for p in model1_ctx_dir.iterdir() if p.suffix == ".json")
    assert len(remaining) == 10
    assert remaining == written_paths[-10:]

    # Different model inside same session A -> separate subfolder
    for turn in range(1, 3):
        p = _sample_openrouter_payload(
            session_id="sess-A",
            model="google/gemini-4-hydrogen",
            messages=[{"role": "user", "content": f"h-{turn}"}],
        )
        tracker.record_and_check(
            session_id="sess-A",
            target_model="google/gemini-4-hydrogen",
            payload=p,
            actual_model="google/gemini-4-hydrogen",
            actual_provider="Google",
            prompt_tokens=8000,
            cached_tokens=0,
        )
    model2_dir = tmp_path / "sess-A" / "google__gemini-4-hydrogen"
    assert len(list(model2_dir.rglob("*.json"))) == 1

    # Missing session_id -> falls back to "no-session"
    for turn in range(1, 3):
        p = _sample_openrouter_payload(
            session_id=None,
            model="@preset/gemini-4-neon",
            messages=[{"role": "user", "content": f"ns-{turn}"}],
        )
        tracker.record_and_check(
            session_id=None,
            target_model="@preset/gemini-4-neon",
            payload=p,
            actual_model="google/gemini-4-neon",
            actual_provider="Google",
            prompt_tokens=8000,
            cached_tokens=0,
        )
    no_sess_dir = tmp_path / "no-session" / "@preset__gemini-4-neon"
    assert len(list(no_sess_dir.rglob("*.json"))) == 1


def test_same_session_and_model_isolates_main_subagents_and_bash_verifier(
    tmp_path: Path,
) -> None:
    """Interleaving main agent, Explore subagent, general-purpose subagent, and bash
    verifier on the exact same `(session_id, model)` must never trigger cross-context
    false misses or overwrite another role's previous request.
    """
    tracker = OpenRouterCacheMissTracker(base_dir=tmp_path, threshold=0.20, max_files=10)
    sid = "sess-shared"
    model = "google/gemini-4-neon"

    main_tools = [
        {"type": "function", "function": {"name": "Bash", "parameters": {}}},
        {"type": "function", "function": {"name": "Edit", "parameters": {}}},
    ]
    explore_tools = [
        {"type": "function", "function": {"name": "Read", "parameters": {}}},
    ]

    # 1. Main agent Turn 1 (cold start)
    main_t1 = _sample_openrouter_payload(
        session_id=sid,
        model=model,
        tools=main_tools,
        messages=[
            {"role": "system", "content": "MAIN CLAUDE.MD SYSTEM PROMPT"},
            {"role": "user", "content": "Refactor auth module"},
        ],
    )
    assert (
        tracker.record_and_check(
            session_id=sid,
            target_model=model,
            payload=main_t1,
            actual_model=model,
            actual_provider="Google",
            prompt_tokens=20000,
            cached_tokens=0,
        )
        is None
    )

    # 2. Main agent Turn 2 (90% hit)
    main_t2 = _sample_openrouter_payload(
        session_id=sid,
        model=model,
        tools=main_tools,
        messages=[
            *main_t1["messages"],
            {"role": "assistant", "content": "Checking auth files."},
            {"role": "user", "content": "Continue"},
        ],
    )
    assert (
        tracker.record_and_check(
            session_id=sid,
            target_model=model,
            payload=main_t2,
            actual_model=model,
            actual_provider="Google",
            prompt_tokens=22000,
            cached_tokens=19800,
        )
        is None
    )

    # 3. Bash auto-mode verifier Call 1 (0 tools, single-turn, 0% cold) -> NO false miss vs Main!
    verifier_1 = _sample_openrouter_payload(
        session_id=sid,
        model=model,
        tools=None,
        messages=[
            {"role": "system", "content": "AUTO-MODE BASH CLASSIFIER"},
            {"role": "user", "content": "Command: rm -rf /tmp/foo"},
        ],
    )
    assert (
        tracker.record_and_check(
            session_id=sid,
            target_model=model,
            payload=verifier_1,
            actual_model=model,
            actual_provider="Google",
            prompt_tokens=6000,
            cached_tokens=0,
        )
        is None
    )

    # 4. Explore subagent Turn 1 (subset tools, different system, 0% cold) -> NO false miss!
    explore_t1 = _sample_openrouter_payload(
        session_id=sid,
        model=model,
        tools=explore_tools,
        messages=[
            {"role": "system", "content": "EXPLORE SUBAGENT PROMPT"},
            {"role": "user", "content": "Find all login handlers"},
        ],
    )
    assert (
        tracker.record_and_check(
            session_id=sid,
            target_model=model,
            payload=explore_t1,
            actual_model=model,
            actual_provider="Google",
            prompt_tokens=8000,
            cached_tokens=0,
        )
        is None
    )

    # 5. general-purpose subagent Turn 1 (SAME system & tools as Main, different user prompt!)
    # -> Must NOT trigger false miss vs Main and must NOT clobber Main Turn 2!
    gp_sub_t1 = _sample_openrouter_payload(
        session_id=sid,
        model=model,
        tools=main_tools,
        messages=[
            {"role": "system", "content": "MAIN CLAUDE.MD SYSTEM PROMPT"},
            {"role": "user", "content": "Subagent task: audit tests"},
        ],
    )
    assert (
        tracker.record_and_check(
            session_id=sid,
            target_model=model,
            payload=gp_sub_t1,
            actual_model=model,
            actual_provider="Google",
            prompt_tokens=20500,
            cached_tokens=0,
        )
        is None
    )

    # No false dumps created so far!
    assert not any(tmp_path.iterdir())

    # 6. Bash verifier Call 2 (different command, same classifier system, 0% miss)
    # -> MUST compare against Verifier Call 1, inside its own singleturn_* folder!
    verifier_2 = _sample_openrouter_payload(
        session_id=sid,
        model=model,
        tools=None,
        messages=[
            {"role": "system", "content": "AUTO-MODE BASH CLASSIFIER"},
            {"role": "user", "content": "Command: git push origin main"},
        ],
    )
    ev_verifier = tracker.record_and_check(
        session_id=sid,
        target_model=model,
        payload=verifier_2,
        actual_model=model,
        actual_provider="Google",
        prompt_tokens=6100,
        cached_tokens=0,
    )
    assert ev_verifier is not None
    assert ev_verifier.context_kind == "singleturn"
    assert ev_verifier.context_stream.startswith("singleturn_")
    v_doc = json.loads(ev_verifier.file_path.read_text(encoding="utf-8"))
    assert v_doc["previous_request"] == verifier_1
    assert v_doc["current_request"] == verifier_2
    assert v_doc["diff_summary"]["system_changed"] is False

    # 7. Main agent Turn 3 (cache miss 0% + ToolSearch added a tool mid-session!)
    # -> MUST stay in Main's conv_* stream and compare against Main Turn 2 (NOT verifier or subagents)!
    main_t3 = _sample_openrouter_payload(
        session_id=sid,
        model=model,
        tools=[
            *main_tools,
            {"type": "function", "function": {"name": "WebFetch", "parameters": {}}},
        ],
        messages=[
            *main_t2["messages"],
            {"role": "assistant", "content": "Done step 2."},
            {"role": "user", "content": "Step 3"},
        ],
    )
    ev_main = tracker.record_and_check(
        session_id=sid,
        target_model=model,
        payload=main_t3,
        actual_model=model,
        actual_provider="Google",
        prompt_tokens=25000,
        cached_tokens=0,
    )
    assert ev_main is not None
    assert ev_main.context_kind == "conversation"
    assert ev_main.context_stream != ev_verifier.context_stream
    m_doc = json.loads(ev_main.file_path.read_text(encoding="utf-8"))
    assert m_doc["previous_request"] == main_t2
    assert m_doc["current_request"] == main_t3
    assert m_doc["diff_summary"]["tools_changed"] is True
    assert m_doc["diff_summary"]["tools_diff"]["added"] == ["WebFetch"]
    assert m_doc["diff_summary"]["system_changed"] is False
    assert m_doc["diff_summary"]["first_diff_message_index"] is None

    # 8. Explore subagent Turn 2 misses cache -> compares specifically against Explore Turn 1!
    explore_t2 = _sample_openrouter_payload(
        session_id=sid,
        model=model,
        tools=explore_tools,
        messages=[
            *explore_t1["messages"],
            {"role": "assistant", "content": "Found 3 handlers."},
            {"role": "user", "content": "Summarize them"},
        ],
    )
    ev_explore = tracker.record_and_check(
        session_id=sid,
        target_model=model,
        payload=explore_t2,
        actual_model=model,
        actual_provider="Google",
        prompt_tokens=9500,
        cached_tokens=0,
    )
    assert ev_explore is not None
    assert ev_explore.context_stream not in (ev_main.context_stream, ev_verifier.context_stream)
    e_doc = json.loads(ev_explore.file_path.read_text(encoding="utf-8"))
    assert e_doc["previous_request"] == explore_t1
    assert e_doc["current_request"] == explore_t2
    assert e_doc["diff_summary"]["prefix_identical"] is True


def test_toolless_multiturn_chat_promotes_turn1_into_conv_stream(tmp_path: Path) -> None:
    tracker = OpenRouterCacheMissTracker(base_dir=tmp_path, threshold=0.20, max_files=10)
    t1 = _sample_openrouter_payload(
        session_id="sess-chat",
        tools=None,
        messages=[
            {"role": "system", "content": "Helpful assistant"},
            {"role": "user", "content": "Hello chat"},
        ],
    )
    stream1, kind1, seed1, _ = classify_context_stream(t1)
    assert kind1 == "singleturn"
    assert seed1 is not None and seed1.startswith("conv_")

    assert (
        tracker.record_and_check(
            session_id="sess-chat",
            target_model="google/gemini-4-neon",
            payload=t1,
            actual_model="google/gemini-4-neon",
            actual_provider="Google",
            prompt_tokens=5000,
            cached_tokens=0,
        )
        is None
    )

    t2 = _sample_openrouter_payload(
        session_id="sess-chat",
        tools=None,
        messages=[
            *t1["messages"],
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "Follow up"},
        ],
    )
    ev = tracker.record_and_check(
        session_id="sess-chat",
        target_model="google/gemini-4-neon",
        payload=t2,
        actual_model="google/gemini-4-neon",
        actual_provider="Google",
        prompt_tokens=5500,
        cached_tokens=0,
    )
    assert ev is not None
    assert ev.context_kind == "conversation"
    assert ev.context_stream == seed1
    assert ev.context_stream != stream1
    doc = json.loads(ev.file_path.read_text(encoding="utf-8"))
    assert doc["previous_request"] == t1
    assert doc["current_request"] == t2
    assert doc["diff_summary"]["prefix_identical"] is True


def test_auto_mode_three_message_verifier_diff_and_text_divergence(tmp_path: Path) -> None:
    """Tests the exact Claude Code Auto-Mode verifier shape:
    [system (static), user (project rules + memory), user (transcript + tool call)].
    """
    tracker = OpenRouterCacheMissTracker(base_dir=tmp_path, threshold=0.20, max_files=10)
    sid = "sess-automode"
    model = "google/gemini-4-hydrogen"

    static_sys = "You are a safety classifier for tool calls."
    project_ctx = "Project rules: follow CLAUDE.md.\nMemory: repo uses pytest.\n"

    # Call 1: initial 3-message verifier request
    v1 = _sample_openrouter_payload(
        session_id=sid,
        model=model,
        tools=None,
        messages=[
            {"role": "system", "content": static_sys},
            {"role": "user", "content": project_ctx},
            {
                "role": "user",
                "content": "User: run tests\nAssistant: Bash(pytest tests/)",
            },
        ],
    )
    assert (
        tracker.record_and_check(
            session_id=sid,
            target_model=model,
            payload=v1,
            actual_model=model,
            actual_provider="Google",
            prompt_tokens=9000,
            cached_tokens=0,
        )
        is None
    )

    # Call 2: messages[0..1] identical AND messages[2] purely appends the next tool call
    v2 = _sample_openrouter_payload(
        session_id=sid,
        model=model,
        tools=None,
        messages=[
            {"role": "system", "content": static_sys},
            {"role": "user", "content": project_ctx},
            {
                "role": "user",
                "content": (
                    "User: run tests\nAssistant: Bash(pytest tests/)"
                    "\nToolResult: 100 passed\nAssistant: Bash(git status)"
                ),
            },
        ],
    )
    ev2 = tracker.record_and_check(
        session_id=sid,
        target_model=model,
        payload=v2,
        actual_model=model,
        actual_provider="Google",
        prompt_tokens=9400,
        cached_tokens=0,
    )
    assert ev2 is not None
    assert ev2.context_kind == "singleturn"
    d2 = ev2.diff_summary
    assert d2["shared_prefix_messages"] == 2
    assert d2["last_message_appended_only"] is True
    assert d2["prefix_extended_in_last_message"] is True
    assert d2["first_diff_text_divergence"]["message_index"] == 2
    assert d2["first_diff_text_divergence"]["common_prefix_pct_of_prev"] == 100.0
    assert d2["first_diff_text_divergence"]["appended_only"] is True

    # Call 3: webhook/memory mutation inside messages[1] (project context changed mid-text)
    v3 = _sample_openrouter_payload(
        session_id=sid,
        model=model,
        tools=None,
        messages=[
            {"role": "system", "content": static_sys},
            {
                "role": "user",
                "content": "Project rules: follow CLAUDE.md.\nMemory: repo uses ruff+pytest.\n",
            },
            v2["messages"][2],
        ],
    )
    ev3 = tracker.record_and_check(
        session_id=sid,
        target_model=model,
        payload=v3,
        actual_model=model,
        actual_provider="Google",
        prompt_tokens=9410,
        cached_tokens=0,
    )
    assert ev3 is not None
    d3 = ev3.diff_summary
    assert d3["shared_prefix_messages"] == 1
    assert d3["first_diff_message_index"] == 1
    assert d3["prefix_extended_in_last_message"] is False
    assert d3["last_message_appended_only"] is False
    div3 = d3["first_diff_text_divergence"]
    assert div3["message_index"] == 1
    assert div3["appended_only"] is False
    assert "pytest" in div3["prev_snippet_at_diff"]
    assert "ruff+pytest" in div3["curr_snippet_at_diff"]


def test_compute_request_diff_pinpoints_causes() -> None:
    tool_a = {"type": "function", "function": {"name": "alpha", "parameters": {"type": "object"}}}
    tool_b = {"type": "function", "function": {"name": "beta", "parameters": {"type": "object"}}}

    prev = _sample_openrouter_payload(
        tools=[tool_a, tool_b],
        reasoning={"effort": "high"},
        messages=[
            {"role": "system", "content": "Static prompt"},
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": "hello", "reasoning_details": [{"type": "reasoning.encrypted", "data": "sig1"}]},
        ],
    )

    # 1. Provider switch only -> prefix identical, provider changed
    curr_provider_switch = _sample_openrouter_payload(
        tools=[tool_a, tool_b],
        reasoning={"effort": "high"},
        messages=[*prev["messages"], {"role": "user", "content": "next"}],
    )
    diff1 = compute_request_diff(
        prev,
        curr_provider_switch,
        prev_meta={"actual_provider": "Google"},
        curr_meta={"actual_provider": "Google AI Studio"},
    )
    assert diff1["prefix_identical"] is True
    assert diff1["actual_provider_changed"] is True
    assert "actual_provider" in diff1["changed_fields"]

    # 2. Only cache_control breakpoint moved on message[1]
    curr_cc_only = _sample_openrouter_payload(
        tools=[tool_a, tool_b],
        reasoning={"effort": "high"},
        messages=[
            {"role": "system", "content": "Static prompt"},
            {"role": "user", "content": [{"type": "text", "text": "hi"}]},
            {"role": "assistant", "content": "hello", "reasoning_details": [{"type": "reasoning.encrypted", "data": "sig1"}]},
            {"role": "user", "content": [{"type": "text", "text": "next", "cache_control": {"type": "ephemeral"}}]},
        ],
    )
    diff2 = compute_request_diff(prev, curr_cc_only)
    assert diff2["prefix_identical"] is False
    assert diff2["prefix_identical_ignoring_cache_control"] is True
    assert diff2["first_diff_message_index"] == 1
    assert diff2["first_diff_message_index_ignoring_cache_control"] is None

    # 3. Tools mutated + reasoning effort changed + assistant reasoning_details dropped
    tool_c = {"type": "function", "function": {"name": "gamma", "parameters": {"type": "object"}}}
    curr_mutated = _sample_openrouter_payload(
        tools=[tool_b, tool_a, tool_c],
        reasoning={"effort": "low"},
        messages=[
            {"role": "system", "content": "Static prompt"},
            {"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "next"},
        ],
    )
    diff3 = compute_request_diff(prev, curr_mutated)
    assert diff3["prefix_identical"] is False
    assert diff3["prefix_identical_ignoring_cache_control"] is False
    assert diff3["reasoning_changed"] is True
    assert diff3["tools_changed"] is True
    assert diff3["tools_diff"]["added"] == ["gamma"]
    assert diff3["tools_diff"]["reordered"] is True
    assert diff3["first_diff_message_index"] == 2
    assert diff3["first_diff_message_keys"] == ["reasoning_details"]


@pytest.mark.asyncio
async def test_bridge_openrouter_cache_miss_dump_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    responses = [
        _sse_response_chunks(prompt_tokens=12000, cached_tokens=0, provider="Google"),
        _sse_response_chunks(prompt_tokens=15000, cached_tokens=12000, provider="Google"),
        _sse_response_chunks(prompt_tokens=18000, cached_tokens=500, provider="Google AI Studio"),
        _sse_response_chunks(include_error=True),
    ]
    call_idx = 0

    class SequencedFakeClient:
        def __init__(self, **_: Any):
            pass

        async def __aenter__(self) -> "SequencedFakeClient":
            return self

        async def __aexit__(self, *_: Any) -> None:
            return None

        def stream(self, *_: Any, **__: Any) -> FakeStreamResponse:
            nonlocal call_idx
            chunks = responses[call_idx]
            call_idx += 1
            return FakeStreamResponse(chunks)

    monkeypatch.setattr(httpx, "AsyncClient", SequencedFakeClient)

    bridge = AnthropicBridge(
        ProxyConfig(
            openrouter_api_key="test-key",
            cache_miss_dir=tmp_path,
        )
    )

    headers = {"x-claude-code-session-id": "cc-sess-42"}
    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        # Turn 1 (0% cold)
        r1 = await client.post(
            "/v1/messages",
            headers=headers,
            json={
                "model": "openrouter/google/gemini-4-neon",
                "system": "System instructions.",
                "tools": [CALCULATOR_TOOL],
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )
        assert r1.status_code == 200
        assert not any(tmp_path.iterdir())

        # Turn 2 (80% cache hit -> no dump)
        r2 = await client.post(
            "/v1/messages",
            headers=headers,
            json={
                "model": "openrouter/google/gemini-4-neon",
                "system": "System instructions.",
                "tools": [CALCULATOR_TOOL],
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "Step 2"},
                ],
            },
        )
        assert r2.status_code == 200
        assert not any(tmp_path.iterdir())

        # Turn 3 (2.8% cache hit < 20%, also added tool + provider switched -> dump written!)
        r3 = await client.post(
            "/v1/messages",
            headers=headers,
            json={
                "model": "openrouter/google/gemini-4-neon",
                "system": "System instructions.",
                "tools": [CALCULATOR_TOOL, WEATHER_TOOL],
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "Step 2"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "Step 3"},
                ],
            },
        )
        assert r3.status_code == 200

        # Turn 4 (SSE error -> must NOT write another dump)
        r4 = await client.post(
            "/v1/messages",
            headers=headers,
            json={
                "model": "openrouter/google/gemini-4-neon",
                "system": "System instructions.",
                "tools": [CALCULATOR_TOOL, WEATHER_TOOL],
                "messages": [{"role": "user", "content": "Step 4"}],
            },
        )
        assert r4.status_code == 502

    dumps = list((tmp_path / "cc-sess-42" / "google__gemini-4-neon").rglob("*.json"))
    assert len(dumps) == 1
    doc = json.loads(dumps[0].read_text(encoding="utf-8"))
    assert doc["previous_meta"]["prompt_tokens"] == 15000
    assert doc["current_meta"]["prompt_tokens"] == 18000
    assert doc["diff_summary"]["tools_changed"] is True
    assert doc["diff_summary"]["tools_diff"]["added"] == ["get_weather"]
    assert doc["diff_summary"]["actual_provider_changed"] is True
    assert len(doc["previous_request"]["tools"]) == 1
    assert len(doc["current_request"]["tools"]) == 2

    stderr = capsys.readouterr().err
    assert "[CACHE MISS 2.8% < 20%]" in stderr
    assert "provider=Google->Google AI Studio" in stderr


@pytest.mark.asyncio
async def test_bridge_openrouter_cache_miss_debug_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class ZeroCacheClient:
        def __init__(self, **_: Any):
            pass

        async def __aenter__(self) -> "ZeroCacheClient":
            return self

        async def __aexit__(self, *_: Any) -> None:
            return None

        def stream(self, *_: Any, **__: Any) -> FakeStreamResponse:
            return FakeStreamResponse(_sse_response_chunks(prompt_tokens=10000, cached_tokens=0))

    monkeypatch.setattr(httpx, "AsyncClient", ZeroCacheClient)

    bridge = AnthropicBridge(
        ProxyConfig(
            openrouter_api_key="test-key",
            cache_miss_debug=False,
            cache_miss_dir=tmp_path,
        )
    )
    assert bridge._cache_miss_tracker is None

    async with AsyncClient(
        transport=ASGITransport(app=bridge.app),
        base_url="http://test",
    ) as client:
        for i in range(3):
            resp = await client.post(
                "/v1/messages",
                headers={"x-claude-code-session-id": "sess-off"},
                json={
                    "model": "openrouter/google/gemini-4-neon",
                    "messages": [{"role": "user", "content": f"Turn {i}"}],
                },
            )
            assert resp.status_code == 200

    assert not any(tmp_path.iterdir())


def test_cli_flags_default_enabled_and_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = build_arg_parser()

    default_args = parser.parse_args([])
    assert default_args.no_cache_miss_debug is False
    assert _parse_threshold_pct(default_args.cache_miss_threshold) == pytest.approx(0.20)
    assert _parse_max_files(default_args.cache_miss_max_files) == 10

    disabled_args = parser.parse_args(
        [
            "--no-cache-miss-debug",
            "--cache-miss-threshold",
            "35",
            "--cache-miss-max-files",
            "5",
            "--cache-miss-dir",
            "/tmp/custom-cache-dir",
        ]
    )
    assert disabled_args.no_cache_miss_debug is True
    assert _parse_threshold_pct(disabled_args.cache_miss_threshold) == pytest.approx(0.35)
    assert _parse_max_files(disabled_args.cache_miss_max_files) == 5
    assert disabled_args.cache_miss_dir == "/tmp/custom-cache-dir"

    monkeypatch.setenv("ANTHROPIC_BRIDGE_CACHE_MISS_THRESHOLD", "15")
    monkeypatch.setenv("ANTHROPIC_BRIDGE_CACHE_MISS_MAX_FILES", "7")
    assert _parse_threshold_pct(None) == pytest.approx(0.15)
    assert _parse_max_files(None) == 7
