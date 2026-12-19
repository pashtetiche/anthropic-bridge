import asyncio
import hashlib
import json
import os
import sys
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ...cache import get_reasoning_cache
from ...cache_debug import OpenRouterCacheMissTracker
from ...logging import is_debug_enabled, log_timestamp, update_last_request_log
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
from .mandatory_reasoning import (
    is_mandatory_reasoning_error,
    is_mandatory_reasoning_model,
    register_mandatory_reasoning_model,
)
from .registry import ProviderRegistry

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_HEADERS = {
    "HTTP-Referer": "https://github.com/Mng-dev-ai/claudex",
    "X-Title": "Claudex",
}
PRESET_PREFIX = "@preset/"


class OpenRouterProvider:
    def __init__(
        self,
        target_model: str,
        api_key: str,
        cache_miss_tracker: OpenRouterCacheMissTracker | None = None,
        telemetry_tracker: SessionTelemetryTracker | None = None,
    ):
        self.target_model = target_model.removeprefix("openrouter/")
        self.capability_model = self.target_model.removeprefix(PRESET_PREFIX)
        self.api_key = api_key
        self._cache_miss_tracker = cache_miss_tracker
        self._telemetry_tracker = telemetry_tracker
        self.provider_registry = ProviderRegistry(self.capability_model)
        self._is_gemini = (
            "gemini" in self.capability_model.lower()
            or "google/" in self.capability_model.lower()
        )
        # Gemini 3+ and Gemini 4+ (Hydrogen, Neon, Carbon, Argon, future element models)
        # use OpenRouter `reasoning.effort` -> Google `thinkingLevel` instead of budgets.
        self._is_gemini_level_model = self._is_gemini and not any(
            ver in self.capability_model.lower() for ver in ("gemini-1", "gemini-2")
        )
        self._is_gemini_4_plus = self._is_gemini_level_model and (
            "gemini-3" not in self.capability_model.lower()
        )
        self._is_anthropic = (
            "anthropic/" in self.target_model.lower()
            or "claude" in self.capability_model.lower()
        )

    @staticmethod
    def _budget_to_gemini_effort(budget_tokens: int) -> str:
        if budget_tokens >= 16000:
            return "high"
        if budget_tokens >= 8000:
            return "medium"
        return "low"

    def _normalize_effort(self, effort: str, effort_map: dict[str, str]) -> str:
        mapped = effort_map[effort]
        # Gemini 4+ models reject `minimal` thinking level with HTTP 400.
        if self._is_gemini_4_plus and mapped == "minimal":
            return "low"
        return mapped

    def _determine_reasoning(
        self, payload: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, bool]:
        EFFORT_MAP = {
            "max": "max",
            "xhigh": "xhigh",
            "high": "high",
            "medium": "medium",
            "low": "low",
            "minimal": "minimal",
            "none": "none",
        }
        output_config = payload.get("output_config") or {}
        has_format = bool(output_config.get("format"))
        effort = output_config.get("effort")
        thinking = payload.get("thinking")

        is_mandatory = is_mandatory_reasoning_model(
            self.target_model
        ) or is_mandatory_reasoning_model(self.capability_model)

        if is_mandatory:
            if effort in EFFORT_MAP and effort != "none":
                return {"effort": self._normalize_effort(effort, EFFORT_MAP)}, False
            if isinstance(thinking, dict) and thinking.get("budget_tokens"):
                if self._is_gemini_level_model:
                    return {
                        "effort": self._budget_to_gemini_effort(int(thinking["budget_tokens"]))
                    }, False
                return {"max_tokens": thinking["budget_tokens"]}, False
            if thinking and isinstance(thinking, dict) and thinking.get("type") != "disabled":
                return {"effort": "low"}, False
            return {"effort": "low"}, True

        if has_format:
            return None, False
        if effort in EFFORT_MAP:
            return {"effort": self._normalize_effort(effort, EFFORT_MAP)}, False
        if isinstance(thinking, dict) and thinking.get("budget_tokens"):
            if self._is_gemini_level_model:
                return {
                    "effort": self._budget_to_gemini_effort(int(thinking["budget_tokens"]))
                }, False
            return {"max_tokens": thinking["budget_tokens"]}, False
        if thinking and isinstance(thinking, dict) and thinking.get("type") != "disabled":
            return {"enabled": True}, False
        return {"enabled": False}, False

    def get_reasoning_summary(self, payload: dict[str, Any]) -> str:
        reasoning, is_forced = self._determine_reasoning(payload)
        if not reasoning:
            return "none"
        if "effort" in reasoning:
            summary = f"effort={reasoning['effort']}"
        elif "max_tokens" in reasoning:
            summary = f"max_tokens={reasoning['max_tokens']}"
        elif "enabled" in reasoning:
            summary = f"enabled={reasoning['enabled']}"
        else:
            summary = str(reasoning)
        return f"{summary} (forced)" if is_forced else summary

    def _supports_inline_deferred_tools(self) -> bool:
        override = (
            os.environ.get("ANTHROPIC_BRIDGE_INLINE_DEFERRED_TOOLS", "")
            .strip()
            .lower()
        )
        if override in ("0", "false", "no", "off"):
            return False
        if override in ("1", "true", "yes", "on"):
            return True
        # OpenAI Chat Completions restricts tool calls to functions declared in
        # top-level `tools[]`, so omitting deferred tools causes ToolSearch loops.
        # DeepSeek, Gemini 4+, Anthropic, Qwen, MiniMax, etc. natively invoke
        # deferred tools expanded inline inside `<functions>` blocks.
        return not self.provider_registry.is_openai

    async def handle(self, payload: dict[str, Any]) -> AsyncIterator[str]:
        try:
            self.provider_registry.reset()

            raw_tools = payload.get("tools")
            inline_deferred = self._supports_inline_deferred_tools()
            raw_tool_choice = payload.get("tool_choice")
            forced_tool_names: set[str] | None = None
            if (
                isinstance(raw_tool_choice, dict)
                and raw_tool_choice.get("type") == "tool"
                and raw_tool_choice.get("name")
            ):
                forced_tool_names = {str(raw_tool_choice["name"])}

            messages = self._convert_messages(
                payload,
                expand_tool_references=inline_deferred,
            )
            # print(
            #     f"[probe] MID={'ponytail' in json.dumps(messages, ensure_ascii=False).lower()}",
            #     file=sys.stderr, flush=True,
            # )
            tools = convert_anthropic_tools_to_openai(
                raw_tools,
                exclude_deferred=inline_deferred,
                keep_tool_names=forced_tool_names,
            )

            openrouter_payload: dict[str, Any] = {
                "model": self.target_model,
                "messages": messages,
                "temperature": payload.get("temperature", 1),
                "stream": True,
                "max_tokens": payload.get("max_tokens", 16000),
                "stream_options": {"include_usage": True},
                "usage": {"include": True},
            }

            if payload.get("session_id"):
                openrouter_payload["session_id"] = str(payload["session_id"])[:256]

            # Prompt caching control
            if payload.get("cache_control") is not None:
                if payload.get("cache_control") not in (False, "none"):
                    openrouter_payload["cache_control"] = payload["cache_control"]
            elif self._is_anthropic:
                ttl_env = os.environ.get("ANTHROPIC_CACHE_TTL") or os.environ.get(
                    "OPENROUTER_CACHE_TTL"
                )
                if ttl_env == "1h":
                    openrouter_payload["cache_control"] = {
                        "type": "ephemeral",
                        "ttl": "1h",
                    }
                else:
                    openrouter_payload["cache_control"] = {"type": "ephemeral"}

            if tools:
                openrouter_payload["tools"] = tools
                tool_choice = convert_anthropic_tool_choice_to_openai(
                    payload.get("tool_choice")
                )
                if tool_choice:
                    openrouter_payload["tool_choice"] = tool_choice

            reasoning, _ = self._determine_reasoning(payload)
            if reasoning is not None:
                openrouter_payload["reasoning"] = reasoning

            self.provider_registry.prepare_request(openrouter_payload, payload)

            if is_debug_enabled():
                outgoing_reasoning_summary = [
                    {
                        "idx": i,
                        "role": m.get("role"),
                        "reasoning_len": len(m.get("reasoning") or m.get("reasoning_content") or ""),
                        "details_types": [
                            d.get("type") for d in (m.get("reasoning_details") or []) if isinstance(d, dict)
                        ],
                        "tool_calls_count": len(m.get("tool_calls") or []),
                        "msg_hash": hashlib.sha256(
                            json.dumps(m, sort_keys=True, ensure_ascii=False).encode("utf-8")
                        ).hexdigest()[:8],
                    }
                    for i, m in enumerate(openrouter_payload["messages"])
                    if m.get("role") in ("assistant", "tool")
                ]
                if outgoing_reasoning_summary:
                    print(
                        f"{log_timestamp()} >>> [PROBE Bridge -> OpenRouter] Outgoing assistant/tool messages: {outgoing_reasoning_summary}",
                        file=sys.stderr,
                        flush=True,
                    )

                out_cc_top = openrouter_payload.get("cache_control")
                out_msg_cc = []
                for i, m in enumerate(openrouter_payload.get("messages", [])):
                    if "cache_control" in m:
                        out_msg_cc.append((i, m.get("role"), "msg_level"))
                    elif isinstance(m.get("content"), list):
                        if any(isinstance(b, dict) and "cache_control" in b for b in m["content"]):
                            out_msg_cc.append((i, m.get("role"), "block_level"))
                print(
                    f"{log_timestamp()} >>> [PROBE Bridge -> OpenRouter] CacheControl outgoing: top_level={out_cc_top}, "
                    f"msg_breakpoints={out_msg_cc} (last_breakpoint={out_msg_cc[-1] if out_msg_cc else None})",
                    file=sys.stderr,
                    flush=True,
                )

                if inline_deferred and isinstance(raw_tools, list) and len(tools) < len(raw_tools):
                    deferred_excluded = [
                        str(t.get("name", ""))
                        for t in raw_tools
                        if isinstance(t, dict)
                        and t.get("defer_loading")
                        and (
                            not forced_tool_names
                            or str(t.get("name", "")) not in forced_tool_names
                        )
                    ]
                    if deferred_excluded:
                        print(
                            f"{log_timestamp()} >>> [PROBE Bridge -> OpenRouter] Deferred tools excluded from top-level tools[] "
                            f"(incoming={len(raw_tools)}, outgoing={len(tools)}): {deferred_excluded}",
                            file=sys.stderr,
                            flush=True,
                        )

            # _out = json.dumps(openrouter_payload, ensure_ascii=False).lower()
            # print(f"[probe] OUT={'ponytail' in _out}", file=sys.stderr, flush=True)

        except Exception as e:
            async for event in yield_error_events(str(e), self.target_model):
                yield event
            return

        async for event in self._stream_openrouter(openrouter_payload):
            yield event

    def _convert_messages(
        self,
        payload: dict[str, Any],
        *,
        expand_tool_references: bool = False,
    ) -> list[dict[str, Any]]:
        messages = convert_anthropic_messages_to_openai(
            payload.get("messages", []),
            payload.get("system"),
            tools=payload.get("tools"),
            expand_tool_references=expand_tool_references,
        )

        raw_sid = payload.get("session_id")
        session_id = str(raw_sid)[:256] if raw_sid else None
        self._inject_cached_reasoning(messages, session_id=session_id)

        if (
            "grok" in self.capability_model.lower()
            or "x-ai" in self.capability_model.lower()
        ):
            instruction = (
                "IMPORTANT: When calling tools, you MUST use the OpenAI tool_calls format with JSON. "
                "NEVER use XML format like <xai:function_call>."
            )
            if messages and messages[0].get("role") == "system":
                sys_content = messages[0]["content"]
                if isinstance(sys_content, list):
                    sys_content.append({"type": "text", "text": instruction})
                elif isinstance(sys_content, str):
                    messages[0]["content"] = sys_content + "\n\n" + instruction
            else:
                messages.insert(0, {"role": "system", "content": instruction})

        return messages

    @staticmethod
    def _text_cache_key(session_id: str, text: str) -> str:
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
        return f"text:{session_id}:{digest}"

    @staticmethod
    def _extract_assistant_visible_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                str(b.get("text", ""))
                for b in content
                if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
            ]
            return " ".join(parts)
        return ""

    @staticmethod
    def _extract_reasoning_text(details: list[dict[str, Any]]) -> str:
        texts = [
            str(c.get("text") or c.get("summary") or "")
            for c in details
            if isinstance(c, dict) and (c.get("text") or c.get("summary"))
        ]
        return "\n".join(texts)

    def _inject_cached_reasoning(
        self,
        openai_messages: list[dict[str, Any]],
        session_id: str | None = None,
    ) -> None:
        cache = get_reasoning_cache()
        injected_hits: list[dict[str, Any]] = []
        for idx, msg in enumerate(openai_messages):
            if msg.get("role") != "assistant":
                continue

            if msg.get("tool_calls"):
                for tc in msg.get("tool_calls", []):
                    tool_id = tc.get("id", "")
                    cached = cache.get(tool_id)
                    if not cached:
                        continue
                    normalized_cached = self._merge_reasoning_details(cached)
                    before_count = len(msg.get("reasoning_details") or [])
                    if not msg.get("reasoning_details"):
                        msg["reasoning_details"] = []
                    self._append_unique_reasoning_details(
                        msg["reasoning_details"], normalized_cached
                    )
                    if not msg.get("reasoning"):
                        reasoning_text = self._extract_reasoning_text(normalized_cached)
                        if reasoning_text:
                            msg["reasoning"] = reasoning_text
                            msg["reasoning_content"] = reasoning_text
                    after_count = len(msg["reasoning_details"])
                    if after_count > before_count:
                        injected_hits.append({
                            "msg_idx": idx,
                            "tool_id": tool_id,
                            "before_details": before_count,
                            "after_details": after_count,
                            "types": [c.get("type") for c in normalized_cached if isinstance(c, dict)],
                        })
            elif session_id and not msg.get("reasoning_details"):
                visible_text = self._extract_assistant_visible_text(msg.get("content"))
                if not visible_text:
                    continue
                cache_key = self._text_cache_key(session_id, visible_text)
                cached = cache.get(cache_key)
                if not cached:
                    continue
                normalized_cached = self._merge_reasoning_details(cached)
                msg["reasoning_details"] = normalized_cached
                if not msg.get("reasoning"):
                    reasoning_text = self._extract_reasoning_text(normalized_cached)
                    if reasoning_text:
                        msg["reasoning"] = reasoning_text
                        msg["reasoning_content"] = reasoning_text
                injected_hits.append({
                    "msg_idx": idx,
                    "text_key": cache_key,
                    "before_details": 0,
                    "after_details": len(normalized_cached),
                    "types": [c.get("type") for c in normalized_cached if isinstance(c, dict)],
                })
        if is_debug_enabled() and injected_hits:
            print(
                f"{log_timestamp()} >>> [PROBE ReasoningCache -> OpenRouter] Injected cached reasoning: {injected_hits}",
                file=sys.stderr,
                flush=True,
            )

    # Backward compatibility alias
    _inject_gemini_reasoning = _inject_cached_reasoning

    @staticmethod
    def _merge_reasoning_details(details: list[Any]) -> list[dict[str, Any]]:
        if not details:
            return []
        merged: list[dict[str, Any]] = []
        for d in details:
            if not isinstance(d, dict):
                continue
            d_type = d.get("type")
            if (
                merged
                and merged[-1].get("type") == d_type
                and d_type in ("reasoning.text", "reasoning.summary")
                and not d.get("signature")
                and not merged[-1].get("signature")
                and merged[-1].get("index") == d.get("index")
                and merged[-1].get("format") == d.get("format")
                and merged[-1].get("id") == d.get("id")
            ):
                field = "text" if d_type == "reasoning.text" else "summary"
                merged[-1][field] = merged[-1].get(field, "") + d.get(field, "")
            else:
                merged.append(dict(d))
        return merged

    @classmethod
    def _pack_reasoning_signature(cls, details: list[dict[str, Any]]) -> str:
        if not details:
            return ""
        try:
            import base64

            merged = cls._merge_reasoning_details(details)
            encoded = base64.b64encode(
                json.dumps(merged, ensure_ascii=False).encode("utf-8")
            ).decode("ascii")
            return f"or_rd:{encoded}"
        except Exception:
            return ""

    @staticmethod
    async def _iter_sse_lines(response: httpx.Response) -> AsyncIterator[str]:
        buffer = ""
        async for chunk in response.aiter_text():
            buffer += chunk
            lines = buffer.split("\n")
            buffer = lines.pop()
            for line in lines:
                yield line
        if buffer.strip():
            yield buffer

    @staticmethod
    def _extract_stream_error(error: Any) -> tuple[str, str]:
        if isinstance(error, dict):
            message = str(error.get("message") or "OpenRouter API error")
            code = error.get("code")
        else:
            message = str(error)
            code = None
        lower = message.lower()
        error_type = (
            "rate_limit_error"
            if code == 429 or ("rate" in lower and "limit" in lower)
            else "overloaded_error"
            if code in (503, 529) and "overload" in lower
            else "api_error"
        )
        return error_type, message

    async def _stream_openrouter(
        self, payload: dict[str, Any]
    ) -> AsyncIterator[str]:
        estimated_input = await asyncio.to_thread(
            estimate_input_tokens,
            payload.get("messages", []),
            payload.get("tools"),
        )

        emitter = AnthropicSSEEmitter(self.target_model, estimated_input)

        usage: dict[str, Any] | None = None
        current_reasoning_details: list[dict[str, Any]] = []
        packed_sig_details_count = 0
        total_reasoning_chars = 0
        sample_reasoning_chunks: list[str] = []
        cached_tool_ids: list[str] = []
        accumulated_text_chunks: list[str] = []
        had_error = False

        t0 = time.monotonic()
        ttft: float | None = None
        actual_model = ""
        actual_provider = ""
        sent_session_header: str | None = None

        max_transient_retries = 1  # 1 initial + 1 retry = max 2 attempts
        transient_retries = 0
        max_empty_stream_retries = 1
        empty_stream_retries = 0
        reasoning_retried = False
        message_started = False
        total_attempts = 0
        max_total_attempts = 3
        saw_done = False
        finish_reason: str | None = None
        native_finish_reason: str | None = None

        while True:
            total_attempts += 1
            attempt_t0 = time.monotonic()
            saw_done = False
            finish_reason = None
            native_finish_reason = None
            try:
                session_info = (
                    f" [session: {payload['session_id']}]"
                    if payload.get("session_id")
                    else ""
                )
                print(
                    f"{log_timestamp()} [{self.target_model}] -> OpenRouter [attempt {total_attempts}/{max_total_attempts}]{session_info}...",
                    file=sys.stderr,
                    flush=True,
                )
                timeout_config = httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=5.0)
                req_headers = {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                    **OPENROUTER_HEADERS,
                }
                if payload.get("session_id"):
                    req_headers["x-session-id"] = str(payload["session_id"])[:256]
                sent_session_header = req_headers.get("x-session-id")

                async with (
                    httpx.AsyncClient(timeout=timeout_config) as client,
                    client.stream(
                        "POST",
                        OPENROUTER_API_URL,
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
                            f"{log_timestamp()} [{self.target_model}] <- OpenRouter HTTP {response.status_code} in {elapsed:.1f}s | {clean_msg[:120]}",
                            file=sys.stderr,
                            flush=True,
                        )

                        if not reasoning_retried and is_mandatory_reasoning_error(decoded):
                            reasoning_retried = True
                            register_mandatory_reasoning_model(self.target_model)
                            payload["reasoning"] = {"effort": "low"}
                            self.provider_registry.prepare_request(payload, {})
                            update_last_request_log("effort=low (forced)")
                            print(
                                f"{log_timestamp()} [{self.target_model}] [REASONING FORCED] Upstream requires reasoning. "
                                f"Enabling effort=low and retrying...",
                                file=sys.stderr,
                                flush=True,
                            )
                            continue

                        if transient_retries < max_transient_retries and is_transient_error(
                            response.status_code, decoded
                        ):
                            transient_retries += 1
                            backoff = 1.5
                            print(
                                f"{log_timestamp()} [{self.target_model}] [RETRY {transient_retries}/{max_transient_retries}] "
                                f"Waiting {backoff:.1f}s before retry...",
                                file=sys.stderr,
                                flush=True,
                            )
                            await asyncio.sleep(backoff)
                            continue

                        print(
                            f"{log_timestamp()} [{self.target_model}] [ABORT] Fast retry failed (total {time.monotonic() - t0:.1f}s). "
                            f"Returning {error_type} (HTTP {response.status_code}) to Claude Code: {clean_msg[:150]}",
                            file=sys.stderr,
                            flush=True,
                        )
                        for _e in emitter.error_and_finish(
                            clean_msg, error_type=error_type
                        ):
                            yield _e
                        return

                    print(
                        f"{log_timestamp()} [{self.target_model}] <- OpenRouter HTTP 200 OK in {elapsed:.1f}s -> streaming to Claude Code",
                        file=sys.stderr,
                        flush=True,
                    )

                    if not message_started:
                        message_started = True
                        for _e in emitter.message_start():
                            yield _e

                    async for raw_line in self._iter_sse_lines(response):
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

                        if not actual_model and data.get("model"):
                            actual_model = data["model"]
                            actual_provider = data.get("provider") or "?"

                        if data.get("error"):
                            if had_error:
                                continue
                            had_error = True
                            error_type, message = self._extract_stream_error(data["error"])
                            if is_mandatory_reasoning_error(message):
                                register_mandatory_reasoning_model(self.target_model)
                            print(
                                f"{log_timestamp()} [{self.target_model}] [STREAM ERROR] Upstream SSE error ({error_type}): {message}",
                                file=sys.stderr,
                                flush=True,
                            )
                            yield sse(
                                "error",
                                {
                                    "type": "error",
                                    "error": {"type": error_type, "message": message},
                                },
                            )
                            continue

                        if data.get("usage"):
                            usage = data["usage"]

                        choice = first_choice(data)
                        if choice is None:
                            continue

                        if choice.get("finish_reason"):
                            finish_reason = str(choice["finish_reason"])
                        if choice.get("native_finish_reason"):
                            native_finish_reason = str(choice["native_finish_reason"])

                        choice_error = choice.get("error")
                        if choice_error or choice.get("finish_reason") == "error":
                            if had_error:
                                continue
                            had_error = True
                            if choice_error:
                                error_type, message = self._extract_stream_error(choice_error)
                            else:
                                native_hint = (
                                    f" (native_finish={native_finish_reason})"
                                    if native_finish_reason
                                    else ""
                                )
                                error_type = "api_error"
                                message = f"Upstream stream terminated with finish_reason='error'{native_hint}."
                            if is_mandatory_reasoning_error(message):
                                register_mandatory_reasoning_model(self.target_model)
                            print(
                                f"{log_timestamp()} [{self.target_model}] [STREAM ERROR] Upstream SSE choice error "
                                f"({error_type}, finish={finish_reason}, native={native_finish_reason or '—'}): {message}",
                                file=sys.stderr,
                                flush=True,
                            )
                            yield sse(
                                "error",
                                {
                                    "type": "error",
                                    "error": {"type": error_type, "message": message},
                                },
                            )
                            continue

                        delta = choice.get("delta", {})
                        if not isinstance(delta, dict):
                            delta = {}

                        if delta.get("reasoning_details"):
                            self._append_stream_reasoning_details(
                                current_reasoning_details, delta["reasoning_details"]
                            )

                        reasoning = delta.get("reasoning") or ""
                        if reasoning:
                            total_reasoning_chars += len(reasoning)
                            if len(sample_reasoning_chunks) < 8:
                                sample_reasoning_chunks.append(reasoning)
                        content = delta.get("content") or ""

                        if ttft is None and (reasoning or content):
                            ttft = time.monotonic() - t0

                        if reasoning:
                            for _e in emitter.thinking_delta(reasoning):
                                yield _e
                        else:
                            # summary/text из reasoning_details только если плоского reasoning нет
                            # (openai дублирует контент в оба поля — избегаем двойного эмита)
                            for rd in (delta.get("reasoning_details") or []):
                                if not isinstance(rd, dict):
                                    continue
                                rd_type = rd.get("type")
                                if rd_type == "reasoning.summary":
                                    rd_chunk = rd.get("summary") or ""
                                elif rd_type == "reasoning.text":
                                    rd_chunk = rd.get("text") or ""
                                else:
                                    rd_chunk = ""
                                if rd_chunk:
                                    total_reasoning_chars += len(rd_chunk)
                                    if len(sample_reasoning_chunks) < 8:
                                        sample_reasoning_chunks.append(rd_chunk)
                                    if ttft is None:
                                        ttft = time.monotonic() - t0
                                    for _e in emitter.thinking_delta(rd_chunk):
                                        yield _e

                        if content:
                            if emitter.thinking_started:
                                sig = self._pack_reasoning_signature(current_reasoning_details)
                                packed_sig_details_count = len(current_reasoning_details)
                                for _e in emitter.close_thinking(signature=sig):
                                    yield _e

                            result = self.provider_registry.process_text_content(content, "")
                            clean_text = result.cleaned_text

                            if clean_text:
                                accumulated_text_chunks.append(clean_text)
                                for _e in emitter.text_delta(clean_text):
                                    yield _e

                            for tc in result.extracted_tool_calls:
                                for _e in emitter.close_text():
                                    yield _e
                                for _e in emitter.add_tool(tc.id, tc.id, tc.name):
                                    yield _e
                                for _e in emitter.tool_delta(tc.id, json.dumps(tc.arguments)):
                                    yield _e
                                for _e in emitter.close_tool(tc.id):
                                    yield _e
                                if current_reasoning_details:
                                    get_reasoning_cache().set(
                                        tc.id, self._merge_reasoning_details(current_reasoning_details)
                                    )
                                    cached_tool_ids.append(tc.id)

                        tool_calls = delta.get("tool_calls") or []
                        for tc in tool_calls:
                            idx = tc.get("index", 0)
                            if emitter.get_tool(idx) is None:
                                if emitter.thinking_started:
                                    sig = self._pack_reasoning_signature(current_reasoning_details)
                                    packed_sig_details_count = len(current_reasoning_details)
                                    for _e in emitter.close_thinking(signature=sig):
                                        yield _e
                                tool_id = tc.get("id") or f"tool_{idx}"
                                for _e in emitter.register_tool(idx, tool_id):
                                    yield _e

                            fn = tc.get("function", {})
                            if fn.get("name"):
                                for _e in emitter.start_tool(idx, fn["name"]):
                                    yield _e

                            tool_entry = emitter.get_tool(idx)
                            if fn.get("arguments") and tool_entry and tool_entry["started"]:
                                for _e in emitter.tool_delta(idx, fn["arguments"]):
                                    yield _e

                        finish = choice.get("finish_reason")
                        if finish == "tool_calls":
                            for key in emitter.tool_keys:
                                t = emitter.get_tool(key)
                                was_open = t is not None and not t["closed"]
                                for _e in emitter.close_tool(key):
                                    yield _e
                                if was_open and t and current_reasoning_details:
                                    get_reasoning_cache().set(
                                        t["id"], self._merge_reasoning_details(current_reasoning_details)
                                    )
                                    cached_tool_ids.append(t["id"])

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
                            if emitter.had_content
                            else "[EMPTY STREAM] Upstream returned 0 content tokens."
                        )
                        diag_parts = [
                            f"finish={finish_reason or 'none'}",
                            f"saw_done={saw_done}",
                            f"reasoning_chars={total_reasoning_chars}",
                            f"max_tokens={payload.get('max_tokens')}",
                        ]
                        if native_finish_reason:
                            diag_parts.insert(1, f"native={native_finish_reason}")
                        if usage:
                            diag_parts.append(f"usage_out={usage.get('completion_tokens', 0)}")
                        else:
                            diag_parts.append("usage=none")
                        print(
                            f"{log_timestamp()} [{self.target_model}] {reason_label} "
                            f"({', '.join(diag_parts)}). "
                            f"Retrying ({empty_stream_retries}/{max_empty_stream_retries}) after {backoff:.1f}s...",
                            file=sys.stderr,
                            flush=True,
                        )
                        if emitter.thinking_started:
                            prev_sig = self._pack_reasoning_signature(current_reasoning_details)
                            for _e in emitter.close_thinking(signature=prev_sig):
                                yield _e
                        emitter.had_content = False
                        current_reasoning_details.clear()
                        packed_sig_details_count = 0
                        total_reasoning_chars = 0
                        sample_reasoning_chunks.clear()
                        cached_tool_ids.clear()
                        accumulated_text_chunks.clear()
                        usage = None
                        ttft = None
                        await asyncio.sleep(backoff)
                        continue

                break
            except asyncio.CancelledError:
                print(
                    f"{log_timestamp()} [{self.target_model}] [CANCELLED] Client cancelled connection (attempt {total_attempts})",
                    file=sys.stderr,
                    flush=True,
                )
                raise
            except (httpx.TransportError, httpx.TimeoutException) as e:
                err_name = type(e).__name__
                elapsed = time.monotonic() - attempt_t0
                print(
                    f"{log_timestamp()} [{self.target_model}] <- OpenRouter {err_name} ({e}) after {elapsed:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )
                if transient_retries < max_transient_retries:
                    transient_retries += 1
                    backoff = 1.5
                    print(
                        f"{log_timestamp()} [{self.target_model}] [RETRY {transient_retries}/{max_transient_retries}] "
                        f"Waiting {backoff:.1f}s before retry...",
                        file=sys.stderr,
                        flush=True,
                    )
                    await asyncio.sleep(backoff)
                    continue

                print(
                    f"{log_timestamp()} [{self.target_model}] [ABORT] Fast retry failed after {total_attempts} attempts: {err_name} ({e}). "
                    f"Returning rate_limit_error (HTTP 429) to Claude Code.",
                    file=sys.stderr,
                    flush=True,
                )
                for _e in emitter.error_and_finish(f"{err_name}: {e}", error_type="rate_limit_error" if "Timeout" in err_name else "api_error"):
                    yield _e
                return

        # Cache reasoning details for tools closed at stream end and text-only assistant turns
        if current_reasoning_details:
            merged_for_cache = self._merge_reasoning_details(current_reasoning_details)
            for key in emitter.tool_keys:
                t = emitter.get_tool(key)
                if t and not t["closed"]:
                    get_reasoning_cache().set(t["id"], merged_for_cache)
                    cached_tool_ids.append(t["id"])
            if not emitter.has_tools and accumulated_text_chunks and payload.get("session_id"):
                text_key = self._text_cache_key(
                    str(payload["session_id"]), "".join(accumulated_text_chunks)
                )
                get_reasoning_cache().set(text_key, merged_for_cache)
                cached_tool_ids.append(text_key)

        # Emit trailing encrypted reasoning if thinking was already closed or never started
        if not emitter.thinking_started and current_reasoning_details:
            trailing_encrypted = [
                d
                for d in current_reasoning_details[packed_sig_details_count:]
                if isinstance(d, dict) and d.get("type") == "reasoning.encrypted"
            ]
            if trailing_encrypted:
                redacted_data = self._pack_reasoning_signature(trailing_encrypted)
                for _e in emitter.emit_redacted_thinking(redacted_data):
                    yield _e

        if not emitter.had_output and not emitter.has_tools and not had_error:
            diag_parts = [
                f"finish={finish_reason or 'none'}",
                f"saw_done={saw_done}",
                f"reasoning_chars={total_reasoning_chars}",
                f"max_tokens={payload.get('max_tokens')}",
                f"usage={'present' if usage else 'none'}",
            ]
            if native_finish_reason:
                diag_parts.insert(1, f"native={native_finish_reason}")
            print(
                f"{log_timestamp()} [{self.target_model}] [ABORT] No visible output after {total_attempts} attempt(s) "
                f"({', '.join(diag_parts)}).",
                file=sys.stderr,
                flush=True,
            )
            if emitter.had_content:
                detail = ""
                if finish_reason == "length":
                    detail = f" (finish_reason=length, max_tokens={payload.get('max_tokens')})"
                elif not saw_done:
                    detail = (
                        f" (stream truncated before [DONE], finish_reason={finish_reason or 'none'}"
                        + (f", native={native_finish_reason}" if native_finish_reason else "")
                        + ")"
                    )
                elif finish_reason:
                    detail = (
                        f" (finish_reason={finish_reason}"
                        + (f", native={native_finish_reason}" if native_finish_reason else "")
                        + ")"
                    )
                err_msg = (
                    f"Model '{self.target_model}' returned reasoning tokens only without visible text or tool calls{detail}."
                )
            else:
                err_msg = (
                    f"No content received from OpenRouter API for model "
                    f"'{self.target_model}'. The provider may be rate-limited "
                    f"or the model may not be available."
                )
            yield sse(
                "error",
                {
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": err_msg,
                    },
                },
            )
        elif not saw_done and not had_error:
            print(
                f"{log_timestamp()} [{self.target_model}] [INCOMPLETE STREAM] Stream ended without [DONE] "
                f"(finish={finish_reason or 'none'}, native={native_finish_reason or '—'}, "
                f"usage={'present' if usage else 'none'}).",
                file=sys.stderr,
                flush=True,
            )

        # --- usage: OpenRouter отдаёт в OpenAI-форме ---
        usage_summary = usage or {}
        prompt_details = usage_summary.get("prompt_tokens_details") or {}
        completion_details = usage_summary.get("completion_tokens_details") or {}

        prompt_t = usage_summary.get("prompt_tokens", 0) or 0
        cached_t = prompt_details.get("cached_tokens", 0) or 0
        cache_write_t = prompt_details.get("cache_write_tokens", 0) or 0
        completion_t = usage_summary.get("completion_tokens", 0) or 0
        reasoning_t = completion_details.get("reasoning_tokens", 0) or 0
        cost = usage_summary.get("cost")
        cost_details = usage_summary.get("cost_details") or {}
        upstream_cost = (
            cost_details.get("upstream_inference_cost")
            if isinstance(cost_details, dict)
            else None
        )

        reasoning_cfg = payload.get("reasoning") or {}
        if reasoning_cfg.get("effort"):
            effort_str = str(reasoning_cfg["effort"])
        elif reasoning_cfg.get("max_tokens"):
            effort_str = f"{reasoning_cfg['max_tokens']}t"
        elif reasoning_cfg.get("enabled") is True:
            effort_str = "on"
        elif reasoning_cfg.get("enabled") is False:
            effort_str = "off"
        else:
            effort_str = "—"

        tools_list = payload.get("tools")
        if tools_list:
            tools_json = json.dumps(tools_list, ensure_ascii=False)
            tools_fp = hashlib.sha256(tools_json.encode()).hexdigest()[:5]
            tools_str = f"tools {len(tools_list)} [{tools_fp}]"
        else:
            tools_str = "tools —"

        hit_rate = f"{cached_t / prompt_t:.0%}" if prompt_t else "—"
        cached_str = f"cached {cached_t} ({hit_rate})"
        if cache_write_t:
            cached_str += f" [write {cache_write_t}]"

        sig = self._pack_reasoning_signature(current_reasoning_details)

        if is_debug_enabled() and (total_reasoning_chars or current_reasoning_details or emitter.has_tools):
            details_types = [
                d.get("type") for d in current_reasoning_details if isinstance(d, dict)
            ]
            emitted_tools = [
                (emitter.get_tool(k) or {}).get("name") for k in emitter.tool_keys
            ]
            print(
                f"{log_timestamp()} >>> [PROBE OpenRouter -> Bridge] "
                f"reasoning_chars={total_reasoning_chars}, details_types={details_types}, "
                f"sig_len={len(sig)}, tools={emitted_tools}, cached_tool_ids={cached_tool_ids}, "
                f"first_chunks={sample_reasoning_chunks!r}",
                file=sys.stderr,
                flush=True,
            )

        total_elapsed = time.monotonic() - t0
        log_parts = [
            tools_str,
            f"in {prompt_t}",
            cached_str,
            f"out {completion_t}",
            f"reason {reasoning_t}",
            f"effort {effort_str}",
            f"ttft {ttft:.1f}s" if ttft is not None else "ttft —",
            f"total {total_elapsed:.1f}s",
        ]
        if cost is not None:
            if not cost and upstream_cost:
                log_parts.append(f"byok ${upstream_cost:.5f}")
            else:
                log_parts.append(f"${cost:.5f}")

        print(
            f"{log_timestamp()} [{self.target_model}] -> {actual_model or '?'} @ "
            f"{actual_provider or '?'} | " + " | ".join(log_parts),
            file=sys.stderr,
            flush=True,
        )

        if (
            self._telemetry_tracker is not None
            and not had_error
            and usage is not None
            and prompt_t > 0
        ):
            emitted_tool_ids = [
                str(t["id"])
                for key in emitter.tool_keys
                if (t := emitter.get_tool(key)) is not None and t.get("id")
            ]
            self._telemetry_tracker.record_turn(
                session_id=str(payload["session_id"]) if payload.get("session_id") else None,
                target_model=self.target_model,
                payload=payload,
                actual_model=actual_model,
                actual_provider=actual_provider,
                prompt_tokens=prompt_t,
                cached_tokens=cached_t,
                cache_write_tokens=cache_write_t,
                completion_tokens=completion_t,
                reasoning_tokens=reasoning_t,
                cost=float(cost) if isinstance(cost, (int, float)) else None,
                upstream_cost=(
                    float(upstream_cost)
                    if isinstance(upstream_cost, (int, float))
                    else None
                ),
                elapsed_s=total_elapsed,
                ttft_s=ttft,
                tool_use_ids=emitted_tool_ids,
            )

        if (
            self._cache_miss_tracker is not None
            and not had_error
            and usage is not None
            and prompt_t > 0
        ):
            miss_event = await asyncio.to_thread(
                self._cache_miss_tracker.record_and_check,
                session_id=str(payload["session_id"]) if payload.get("session_id") else None,
                target_model=self.target_model,
                payload=payload,
                actual_model=actual_model,
                actual_provider=actual_provider,
                prompt_tokens=prompt_t,
                cached_tokens=cached_t,
                cache_write_tokens=cache_write_t,
                completion_tokens=completion_t,
                reasoning_tokens=reasoning_t,
                session_header=sent_session_header,
            )
            if miss_event is not None:
                diff = miss_event.diff_summary
                if diff.get("prefix_identical"):
                    diff_note = "prefix_identical=True"
                elif diff.get("prefix_identical_ignoring_cache_control"):
                    diff_note = "prefix_identical_ignoring_cc=True (only cache_control changed)"
                elif diff.get("prefix_extended_in_last_message"):
                    div = diff.get("first_diff_text_divergence") or {}
                    added_chars = (div.get("curr_len", 0) or 0) - (div.get("prev_len", 0) or 0)
                    shared_msgs = diff.get("shared_prefix_messages_ignoring_cache_control", 0)
                    total_msgs = diff.get("messages_count_curr", 0)
                    diff_note = (
                        f"prefix_extended_in_last_msg=True "
                        f"(shared_msgs={shared_msgs}/{total_msgs}, appended +{added_chars} chars)"
                    )
                else:
                    changed = ",".join(diff.get("changed_fields") or []) or "unknown"
                    div = diff.get("first_diff_text_divergence")
                    if isinstance(div, dict):
                        diff_note = (
                            f"changed=[{changed}] "
                            f"(msg[{div['message_index']}] diverged at char "
                            f"{div['common_prefix_chars']}/{div['prev_len']} = "
                            f"{div['common_prefix_pct_of_prev']:.1f}%)"
                        )
                    else:
                        diff_note = f"changed=[{changed}]"
                print(
                    f"{log_timestamp()} [{self.target_model}] "
                    f"[CACHE MISS {miss_event.hit_rate:.1%} < {miss_event.threshold:.0%}] "
                    f"Saved dump -> {miss_event.file_path} "
                    f"({diff_note}, dt={miss_event.seconds_since_previous:.1f}s, "
                    f"provider={miss_event.prev_provider}->{miss_event.curr_provider})",
                    file=sys.stderr,
                    flush=True,
                )

        for _e in emitter.finish({
            # Anthropic считает input и кеш раздельно, OpenAI включает cached в prompt
            "input_tokens": max(prompt_t - cached_t, 0),
            "cache_creation_input_tokens": cache_write_t,
            "cache_read_input_tokens": cached_t,
            "output_tokens": completion_t,
        }, signature=sig):
            yield _e

    @staticmethod
    def _append_stream_reasoning_details(
        target: list[dict[str, Any]], details: list[Any]
    ) -> None:
        streamable_types = ("reasoning.text", "reasoning.summary")
        seen = {
            json.dumps(item, sort_keys=True)
            for item in target
            if not (item.get("type") in streamable_types and not item.get("signature"))
        }
        for item in details:
            if not isinstance(item, dict):
                continue
            if item.get("type") in streamable_types and not item.get("signature"):
                target.append(item)
                continue
            encoded = json.dumps(item, sort_keys=True)
            if encoded in seen:
                continue
            target.append(item)
            seen.add(encoded)

    @staticmethod
    def _append_unique_reasoning_details(
        target: list[dict[str, Any]], details: list[dict[str, Any]]
    ) -> None:
        seen = {json.dumps(item, sort_keys=True) for item in target}
        for item in details:
            encoded = json.dumps(item, sort_keys=True)
            if encoded in seen:
                continue
            target.append(item)
            seen.add(encoded)
