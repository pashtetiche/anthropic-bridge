import asyncio
import hashlib
import json
import os
import sys
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ...logging import is_debug_enabled, log_timestamp
from ...telemetry import SessionTelemetryTracker
from ...transform import (
    convert_anthropic_messages_to_openai,
    convert_anthropic_tool_choice_to_openai,
    convert_anthropic_tools_to_openai,
)
from ..utils import (
    AnthropicSSEEmitter,
    classify_upstream_error,
    estimate_input_tokens,
    first_choice,
    is_transient_error,
    sse,
    yield_error_events,
)

SUBQ_API_URL = "https://api.subq.ai/v1/chat/completions"
SUBQ_RECOMMENDED_MIN_MAX_TOKENS = 16001
ENCRYPTED_REASONING_PREFIX = "rt1.0."


class SubQProvider:
    def __init__(
        self,
        target_model: str,
        api_key: str,
        telemetry_tracker: SessionTelemetryTracker | None = None,
    ):
        self.target_model = target_model.removeprefix("subq/")
        self.api_key = api_key
        self._telemetry_tracker = telemetry_tracker

    def _determine_reasoning_effort(self, payload: dict[str, Any]) -> str:
        """Map Anthropic thinking/effort settings to SubQ's {low, high, max}."""
        output_config = payload.get("output_config")
        if isinstance(output_config, dict):
            effort = output_config.get("effort")
            if effort in ("max", "xhigh"):
                return "max"
            if effort in ("high", "medium"):
                return "high"
            if effort in ("low", "minimal", "none"):
                return "low"

        thinking = payload.get("thinking")
        if isinstance(thinking, dict):
            if thinking.get("type") == "disabled":
                return "low"
            budget = thinking.get("budget_tokens")
            if isinstance(budget, int):
                if budget >= 32000:
                    return "max"
                if budget >= 10000:
                    return "high"
                if budget >= 1:
                    return "low"
            return "high"

        return "low"

    def get_reasoning_summary(self, payload: dict[str, Any]) -> str:
        effort = self._determine_reasoning_effort(payload)
        return f"effort={effort}"

    @staticmethod
    def _sanitize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Strip OpenRouter/Anthropic-specific fields that SubQ rejects."""
        sanitized: list[dict[str, Any]] = []
        for msg in messages:
            cleaned = dict(msg)
            cleaned.pop("cache_control", None)

            role = cleaned.get("role")
            if role == "assistant":
                cleaned.pop("reasoning", None)
                cleaned.pop("reasoning_content", None)
                cleaned.pop("reasoning_details", None)
                if isinstance(cleaned.get("tool_calls"), list):
                    cleaned["tool_calls"] = [
                        {k: v for k, v in tc.items() if k != "cache_control"}
                        if isinstance(tc, dict)
                        else tc
                        for tc in cleaned["tool_calls"]
                    ]
                if cleaned.get("content") is None and not cleaned.get("tool_calls"):
                    continue

            content = cleaned.get("content")
            if isinstance(content, list):
                cleaned_parts: list[dict[str, Any]] = []
                for part in content:
                    if isinstance(part, dict):
                        p = {k: v for k, v in part.items() if k != "cache_control"}
                        cleaned_parts.append(p)
                if role in ("system", "assistant") and all(
                    p.get("type") == "text" for p in cleaned_parts
                ):
                    joiner = "\n\n" if role == "system" else " "
                    cleaned["content"] = joiner.join(
                        str(p.get("text", "")) for p in cleaned_parts
                    )
                else:
                    cleaned["content"] = cleaned_parts

            sanitized.append(cleaned)
        return sanitized

    @staticmethod
    def _sanitize_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {k: v for k, v in tool.items() if k != "cache_control"}
            for tool in tools
        ]

    @staticmethod
    def _supports_inline_deferred_tools() -> bool:
        override = (
            os.environ.get("ANTHROPIC_BRIDGE_INLINE_DEFERRED_TOOLS", "")
            .strip()
            .lower()
        )
        if override in ("0", "false", "no", "off"):
            return False
        if override in ("1", "true", "yes", "on"):
            return True
        # Live verification on subq-savant-1.4 with Claude Code's core toolset
        # showed it cannot invoke deferred tools omitted from top-level `tools[]`
        # (it repeatedly emits `Bash` instead of the loaded deferred tool).
        return False

    def _build_request_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        inline_deferred = self._supports_inline_deferred_tools()
        raw_tools_in = payload.get("tools")
        raw_tool_choice = payload.get("tool_choice")
        forced_tool_names: set[str] | None = None
        if (
            isinstance(raw_tool_choice, dict)
            and raw_tool_choice.get("type") == "tool"
            and raw_tool_choice.get("name")
        ):
            forced_tool_names = {str(raw_tool_choice["name"])}

        raw_messages = convert_anthropic_messages_to_openai(
            payload.get("messages", []),
            payload.get("system"),
            tools=raw_tools_in,
            expand_tool_references=inline_deferred,
        )
        messages = self._sanitize_messages(raw_messages)

        subq_payload: dict[str, Any] = {
            "model": self.target_model,
            "messages": messages,
            "temperature": 1,
            "stream": True,
            "reasoning_effort": self._determine_reasoning_effort(payload),
        }

        max_tokens = payload.get("max_tokens")
        if isinstance(max_tokens, int) and max_tokens >= SUBQ_RECOMMENDED_MIN_MAX_TOKENS:
            # SubQ shares max_tokens between reasoning and answer; omit small caps
            # (or unset values) so reasoning does not starve visible output.
            subq_payload["max_tokens"] = max_tokens

        top_p = payload.get("top_p")
        if isinstance(top_p, (int, float)) and 0 <= top_p <= 1:
            subq_payload["top_p"] = top_p

        stop_sequences = payload.get("stop_sequences")
        if isinstance(stop_sequences, list):
            valid_stops = [
                s for s in stop_sequences if isinstance(s, str) and 0 < len(s) <= 256
            ][:4]
            if valid_stops:
                subq_payload["stop"] = valid_stops

        raw_tools = convert_anthropic_tools_to_openai(
            raw_tools_in,
            exclude_deferred=inline_deferred,
            keep_tool_names=forced_tool_names,
        )
        if raw_tools:
            subq_payload["tools"] = self._sanitize_tools(raw_tools)
            tool_choice = convert_anthropic_tool_choice_to_openai(
                payload.get("tool_choice")
            )
            if tool_choice:
                subq_payload["tool_choice"] = tool_choice

        if payload.get("session_id"):
            subq_payload["metadata"] = {
                "session_id": str(payload["session_id"])[:512]
            }

        return subq_payload

    async def handle(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        try:
            subq_payload = self._build_request_payload(payload)
            if is_debug_enabled():
                print(
                    f"{log_timestamp()} >>> [PROBE Bridge -> SubQ] "
                    f"model={subq_payload['model']}, msgs={len(subq_payload['messages'])}, "
                    f"tools={len(subq_payload.get('tools', []))}, "
                    f"reasoning_effort={subq_payload.get('reasoning_effort')}, "
                    f"max_tokens={subq_payload.get('max_tokens')}",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as e:
            async for event in yield_error_events(str(e), self.target_model):
                yield event
            return

        async for event in self._stream_subq(subq_payload):
            yield event

    async def _stream_subq(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        estimated_input = await asyncio.to_thread(
            estimate_input_tokens,
            payload.get("messages", []),
            payload.get("tools"),
        )

        emitter = AnthropicSSEEmitter(self.target_model, estimated_input)

        usage: dict[str, Any] | None = None
        total_reasoning_chars = 0
        reasoning_prefix_buf = ""
        reasoning_mode: str | None = None
        had_error = False
        saw_done = False

        t0 = time.monotonic()
        ttft: float | None = None
        actual_model = ""

        max_transient_retries = 1
        transient_retries = 0
        max_empty_stream_retries = 1
        empty_stream_retries = 0
        message_started = False
        total_attempts = 0
        max_total_attempts = 3

        while True:
            total_attempts += 1
            attempt_t0 = time.monotonic()
            saw_done = False
            total_reasoning_chars = 0
            reasoning_prefix_buf = ""
            reasoning_mode = None
            try:
                session_id = (payload.get("metadata") or {}).get("session_id")
                session_info = f" [session: {session_id}]" if session_id else ""
                print(
                    f"{log_timestamp()} [{self.target_model}] -> SubQ "
                    f"[attempt {total_attempts}/{max_total_attempts}]{session_info}...",
                    file=sys.stderr,
                    flush=True,
                )

                timeout_config = httpx.Timeout(
                    connect=10.0, read=60.0, write=10.0, pool=5.0
                )
                req_headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                }

                async with (
                    httpx.AsyncClient(timeout=timeout_config) as client,
                    client.stream(
                        "POST",
                        SUBQ_API_URL,
                        headers=req_headers,
                        json=payload,
                    ) as response,
                ):
                    elapsed = time.monotonic() - attempt_t0
                    if response.status_code != 200:
                        error_text = await response.aread()
                        decoded = error_text.decode(errors="replace")
                        error_type, clean_msg = classify_upstream_error(
                            response.status_code, decoded
                        )
                        print(
                            f"{log_timestamp()} [{self.target_model}] <- SubQ HTTP {response.status_code} "
                            f"in {elapsed:.1f}s | {clean_msg[:150]}",
                            file=sys.stderr,
                            flush=True,
                        )

                        if (
                            transient_retries < max_transient_retries
                            and is_transient_error(response.status_code, decoded)
                        ):
                            transient_retries += 1
                            backoff = 1.5
                            print(
                                f"{log_timestamp()} [{self.target_model}] "
                                f"[RETRY {transient_retries}/{max_transient_retries}] "
                                f"Waiting {backoff:.1f}s before retry...",
                                file=sys.stderr,
                                flush=True,
                            )
                            await asyncio.sleep(backoff)
                            continue

                        for _e in emitter.error_and_finish(
                            clean_msg, error_type=error_type
                        ):
                            yield _e
                        return

                    print(
                        f"{log_timestamp()} [{self.target_model}] <- SubQ HTTP 200 OK "
                        f"in {elapsed:.1f}s -> streaming to Claude Code",
                        file=sys.stderr,
                        flush=True,
                    )

                    if not message_started:
                        message_started = True
                        for _e in emitter.message_start():
                            yield _e

                    buffer = ""
                    async for chunk in response.aiter_text():
                        buffer += chunk
                        lines = buffer.split("\n")
                        buffer = lines.pop()

                        for raw_line in lines:
                            line = raw_line.strip()
                            if not line or not line.startswith("data: "):
                                continue

                            data_str = line[6:]
                            if data_str == "[DONE]":
                                saw_done = True
                                continue

                            try:
                                data = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue

                            if not isinstance(data, dict):
                                continue

                            if not actual_model and data.get("model"):
                                actual_model = str(data["model"])

                            if data.get("error"):
                                had_error = True
                                err_obj = data["error"]
                                if isinstance(err_obj, dict):
                                    message = str(
                                        err_obj.get("message") or "SubQ API error"
                                    )
                                    code = err_obj.get("code")
                                else:
                                    message = str(err_obj)
                                    code = None
                                err_type = (
                                    "rate_limit_error"
                                    if code == "rate_limit_exceeded"
                                    or (
                                        "rate" in message.lower()
                                        and "limit" in message.lower()
                                    )
                                    else "overloaded_error"
                                    if code == "model_overloaded"
                                    or "overload" in message.lower()
                                    else "api_error"
                                )
                                yield sse(
                                    "error",
                                    {
                                        "type": "error",
                                        "error": {
                                            "type": err_type,
                                            "message": message,
                                        },
                                    },
                                )
                                continue

                            if isinstance(data.get("usage"), dict):
                                usage = data["usage"]

                            choice = first_choice(data)
                            if choice is None:
                                continue

                            delta = choice.get("delta")
                            if not isinstance(delta, dict):
                                delta = {}

                            reasoning = delta.get("reasoning") or ""
                            content = delta.get("content") or ""
                            if ttft is None and (reasoning or content):
                                ttft = time.monotonic() - t0

                            if reasoning:
                                total_reasoning_chars += len(reasoning)
                                if reasoning_mode is None:
                                    reasoning_prefix_buf += reasoning
                                    if ENCRYPTED_REASONING_PREFIX.startswith(
                                        reasoning_prefix_buf
                                    ):
                                        if len(reasoning_prefix_buf) >= len(
                                            ENCRYPTED_REASONING_PREFIX
                                        ):
                                            reasoning_mode = "encrypted"
                                    elif reasoning_prefix_buf.startswith(
                                        ENCRYPTED_REASONING_PREFIX
                                    ):
                                        reasoning_mode = "encrypted"
                                    else:
                                        reasoning_mode = "plain"
                                        for _e in emitter.thinking_delta(
                                            reasoning_prefix_buf
                                        ):
                                            yield _e
                                elif reasoning_mode == "plain":
                                    for _e in emitter.thinking_delta(reasoning):
                                        yield _e

                            if content:
                                if reasoning_mode is None and reasoning_prefix_buf:
                                    reasoning_mode = "plain"
                                    for _e in emitter.thinking_delta(
                                        reasoning_prefix_buf
                                    ):
                                        yield _e
                                if emitter.thinking_started:
                                    for _e in emitter.close_thinking():
                                        yield _e
                                for _e in emitter.text_delta(content):
                                    yield _e

                            tool_calls = delta.get("tool_calls") or []
                            for tc in tool_calls:
                                if not isinstance(tc, dict):
                                    continue
                                if reasoning_mode is None and reasoning_prefix_buf:
                                    reasoning_mode = "plain"
                                    for _e in emitter.thinking_delta(
                                        reasoning_prefix_buf
                                    ):
                                        yield _e
                                if emitter.thinking_started:
                                    for _e in emitter.close_thinking():
                                        yield _e
                                idx = tc.get("index", 0)
                                if emitter.get_tool(idx) is None:
                                    tool_id = tc.get("id") or f"tool_{idx}"
                                    for _e in emitter.register_tool(idx, tool_id):
                                        yield _e

                                fn = tc.get("function") or {}
                                if isinstance(fn, dict):
                                    if fn.get("name"):
                                        for _e in emitter.start_tool(idx, fn["name"]):
                                            yield _e

                                    tool_entry = emitter.get_tool(idx)
                                    if (
                                        fn.get("arguments")
                                        and tool_entry
                                        and tool_entry["started"]
                                    ):
                                        for _e in emitter.tool_delta(
                                            idx, fn["arguments"]
                                        ):
                                            yield _e

                            if choice.get("finish_reason") == "tool_calls":
                                for key in emitter.tool_keys:
                                    for _e in emitter.close_tool(key):
                                        yield _e

                    if (
                        not saw_done
                        and not had_error
                        and not emitter.had_output
                        and not emitter.has_tools
                        and transient_retries < max_transient_retries
                    ):
                        transient_retries += 1
                        backoff = 1.5
                        print(
                            f"{log_timestamp()} [{self.target_model}] "
                            f"[INCOMPLETE STREAM] Stream closed before [DONE] with 0 output tokens. "
                            f"Retrying ({transient_retries}/{max_transient_retries}) after {backoff:.1f}s...",
                            file=sys.stderr,
                            flush=True,
                        )
                        if emitter.thinking_started:
                            for _e in emitter.close_thinking():
                                yield _e
                        total_reasoning_chars = 0
                        usage = None
                        await asyncio.sleep(backoff)
                        continue

                    if (
                        not emitter.had_output
                        and not emitter.has_tools
                        and not had_error
                        and empty_stream_retries < max_empty_stream_retries
                    ):
                        empty_stream_retries += 1
                        backoff = 1.0
                        reason_label = (
                            "[REASONING-ONLY STREAM] Upstream returned reasoning with 0 visible output tokens."
                            if (emitter.had_content or total_reasoning_chars > 0)
                            else "[EMPTY STREAM] Upstream returned 0 content tokens."
                        )
                        print(
                            f"{log_timestamp()} [{self.target_model}] {reason_label} "
                            f"Retrying ({empty_stream_retries}/{max_empty_stream_retries}) after {backoff:.1f}s...",
                            file=sys.stderr,
                            flush=True,
                        )
                        if emitter.thinking_started:
                            for _e in emitter.close_thinking():
                                yield _e
                        total_reasoning_chars = 0
                        usage = None
                        await asyncio.sleep(backoff)
                        continue

                break
            except asyncio.CancelledError:
                print(
                    f"{log_timestamp()} [{self.target_model}] [CANCELLED] "
                    f"Client cancelled connection (attempt {total_attempts})",
                    file=sys.stderr,
                    flush=True,
                )
                raise
            except (httpx.TransportError, httpx.TimeoutException) as e:
                err_name = type(e).__name__
                elapsed = time.monotonic() - attempt_t0
                print(
                    f"{log_timestamp()} [{self.target_model}] <- SubQ {err_name} ({e}) after {elapsed:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                if transient_retries < max_transient_retries:
                    transient_retries += 1
                    backoff = 1.5
                    await asyncio.sleep(backoff)
                    continue

                for _e in emitter.error_and_finish(
                    f"{err_name}: {e}",
                    error_type="rate_limit_error" if "Timeout" in err_name else "api_error",
                ):
                    yield _e
                return

        if not saw_done and not had_error:
            had_error = True
            err_msg = "SubQ stream closed before receiving [DONE]."
            print(
                f"{log_timestamp()} [{self.target_model}] [STREAM ERROR] {err_msg}",
                file=sys.stderr,
                flush=True,
            )
            yield sse(
                "error",
                {"type": "error", "error": {"type": "api_error", "message": err_msg}},
            )
        elif not emitter.had_output and not emitter.has_tools and not had_error:
            err_msg = (
                f"Model '{self.target_model}' returned reasoning tokens only without visible text or tool calls."
                if (emitter.had_content or total_reasoning_chars > 0)
                else f"No content received from SubQ API for model '{self.target_model}'."
            )
            yield sse(
                "error",
                {"type": "error", "error": {"type": "api_error", "message": err_msg}},
            )

        usage_summary = usage or {}
        prompt_details = usage_summary.get("prompt_tokens_details") or {}
        completion_details = usage_summary.get("completion_tokens_details") or {}

        prompt_t = int(usage_summary.get("prompt_tokens", 0) or 0)
        cached_t = int(prompt_details.get("cached_tokens", 0) or 0)
        completion_t = int(usage_summary.get("completion_tokens", 0) or 0)
        reasoning_t = int(completion_details.get("reasoning_tokens", 0) or 0)

        effort_str = str(payload.get("reasoning_effort") or "—")
        tools_list = payload.get("tools")
        if tools_list:
            tools_json = json.dumps(tools_list, ensure_ascii=False)
            tools_fp = hashlib.sha256(tools_json.encode()).hexdigest()[:5]
            tools_str = f"tools {len(tools_list)} [{tools_fp}]"
        else:
            tools_str = "tools —"
        hit_rate = f"{cached_t / prompt_t:.0%}" if prompt_t else "—"

        if is_debug_enabled():
            emitted_tools = [
                (emitter.get_tool(k) or {}).get("name") for k in emitter.tool_keys
            ]
            print(
                f"{log_timestamp()} >>> [PROBE SubQ -> Bridge] "
                f"reasoning_chars={total_reasoning_chars}, reasoning_mode={reasoning_mode}, "
                f"tools={emitted_tools}, saw_done={saw_done}",
                file=sys.stderr,
                flush=True,
            )

        total_elapsed = time.monotonic() - t0
        print(
            f"{log_timestamp()} [{self.target_model}] -> {actual_model or self.target_model} @ subq | "
            + " | ".join(
                [
                    tools_str,
                    f"in {prompt_t}",
                    f"cached {cached_t} ({hit_rate})",
                    f"out {completion_t}",
                    f"reason {reasoning_t}",
                    f"effort {effort_str}",
                    f"ttft {ttft:.1f}s" if ttft is not None else "ttft —",
                    f"total {total_elapsed:.1f}s",
                ]
            ),
            file=sys.stderr,
            flush=True,
        )

        if (
            self._telemetry_tracker is not None
            and not had_error
            and usage is not None
            and prompt_t > 0
        ):
            raw_sid = (payload.get("metadata") or {}).get("session_id")
            raw_cost = usage_summary.get("cost")
            emitted_tool_ids = [
                str(t["id"])
                for key in emitter.tool_keys
                if (t := emitter.get_tool(key)) is not None and t.get("id")
            ]
            self._telemetry_tracker.record_turn(
                session_id=str(raw_sid) if raw_sid else None,
                target_model=self.target_model,
                payload=payload,
                actual_model=actual_model or self.target_model,
                actual_provider="SubQ",
                prompt_tokens=prompt_t,
                cached_tokens=cached_t,
                cache_write_tokens=int(
                    prompt_details.get("cache_write_tokens", 0) or 0
                ),
                completion_tokens=completion_t,
                reasoning_tokens=reasoning_t,
                cost=float(raw_cost) if isinstance(raw_cost, (int, float)) else None,
                elapsed_s=total_elapsed,
                ttft_s=ttft,
                tool_use_ids=emitted_tool_ids,
            )

        for _e in emitter.finish(
            {
                "input_tokens": max(prompt_t - cached_t, 0),
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": cached_t,
                "output_tokens": completion_t,
            }
        ):
            yield _e
