import asyncio
import json
import sys
import time
from collections.abc import AsyncIterator, Mapping
from typing import Any

import httpx

from ...logging import extract_client_reasoning_summary, is_debug_enabled, log_timestamp
from ...telemetry import SessionTelemetryTracker
from ..utils import (
    DEFAULT_USAGE,
    classify_upstream_error,
    is_transient_error,
    sse,
    yield_error_events,
)

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"


def _extract_anthropic_error(status_code: int, error_text: str) -> tuple[str, str]:
    error_type, clean_msg = classify_upstream_error(status_code, error_text)
    try:
        data = json.loads(error_text)
        if isinstance(data, dict):
            err_obj = data.get("error")
            if isinstance(err_obj, dict):
                native_type = err_obj.get("type")
                if isinstance(native_type, str) and native_type:
                    error_type = native_type
                native_msg = err_obj.get("message")
                if isinstance(native_msg, str) and native_msg:
                    clean_msg = native_msg
    except Exception:
        pass
    return error_type, clean_msg


def _parse_sse_frame(frame: str) -> tuple[str, dict[str, Any] | None]:
    event_name = ""
    data_lines: list[str] = []
    for raw_line in frame.split("\n"):
        line = raw_line.rstrip("\r")
        if not line or line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())

    if not data_lines:
        return event_name, None

    data_str = "\n".join(data_lines)
    if not data_str or data_str == "[DONE]":
        return event_name, None

    try:
        parsed = json.loads(data_str)
    except json.JSONDecodeError:
        return event_name, None

    if not isinstance(parsed, dict):
        return event_name, None

    if not event_name and isinstance(parsed.get("type"), str):
        event_name = parsed["type"]
    return event_name, parsed


def _extract_session_id_from_payload(payload: dict[str, Any]) -> str | None:
    if sid := payload.get("session_id"):
        return str(sid).strip()[:256]
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        for key in ("session_id", "session", "conversation_id"):
            if val := metadata.get(key):
                return str(val).strip()[:256]
        user_id = metadata.get("user_id")
        if isinstance(user_id, str):
            if user_id.startswith("{") and "session_id" in user_id:
                try:
                    parsed = json.loads(user_id)
                    if isinstance(parsed, dict) and (sid := parsed.get("session_id")):
                        return str(sid).strip()[:256]
                except Exception:
                    pass
            return user_id.strip()[:256]
    return None


class AnthropicProvider:
    """Thin passthrough adapter forwarding Anthropic Messages API requests directly."""

    def __init__(
        self,
        target_model: str,
        api_key: str,
        telemetry_tracker: SessionTelemetryTracker | None = None,
    ):
        self.target_model = target_model.removeprefix("anthropic/")
        self.api_key = api_key
        self._telemetry_tracker = telemetry_tracker

    def get_reasoning_summary(self, payload: dict[str, Any]) -> str:
        client_summary = extract_client_reasoning_summary(payload)
        if client_summary and client_summary != "none":
            return f"passthrough ({client_summary})"
        return "passthrough"

    def _build_headers(
        self, request_headers: Mapping[str, str] | None = None
    ) -> dict[str, str]:
        lower_headers = (
            {k.lower(): v for k, v in request_headers.items()}
            if request_headers
            else {}
        )
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "x-api-key": self.api_key,
            "anthropic-version": (
                lower_headers.get("anthropic-version") or DEFAULT_ANTHROPIC_VERSION
            ).strip(),
        }
        if beta := lower_headers.get("anthropic-beta", "").strip():
            headers["anthropic-beta"] = beta
        return headers

    def _build_request_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        req = dict(payload)
        req.pop("session_id", None)
        req["model"] = self.target_model
        req["stream"] = True
        return req

    async def handle(
        self,
        payload: dict[str, Any],
        *,
        request_headers: Mapping[str, str] | None = None,
    ) -> AsyncIterator[str]:
        try:
            req_payload = self._build_request_payload(payload)
            req_headers = self._build_headers(request_headers)
            session_id = _extract_session_id_from_payload(payload)

            if is_debug_enabled():
                beta_str = req_headers.get("anthropic-beta", "<none>")
                print(
                    f"{log_timestamp()} >>> [PROBE Bridge -> Anthropic] "
                    f"model={req_payload['model']}, msgs={len(req_payload.get('messages') or [])}, "
                    f"tools={len(req_payload.get('tools') or [])}, "
                    f"version={req_headers['anthropic-version']}, beta={beta_str}, "
                    f"max_tokens={req_payload.get('max_tokens')}",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as e:
            async for event in yield_error_events(str(e), self.target_model):
                yield event
            return

        async for event in self._stream_anthropic(
            req_payload,
            req_headers=req_headers,
            original_payload=payload,
            session_id=session_id,
        ):
            yield event

    def _record_summary_and_telemetry(
        self,
        *,
        original_payload: dict[str, Any],
        session_id: str | None,
        actual_model: str,
        usage: dict[str, Any],
        emitted_tool_ids: list[str],
        had_error: bool,
        t0: float,
        ttft: float | None,
    ) -> None:
        uncached_input_t = int(usage.get("input_tokens") or 0)
        cache_write_t = int(usage.get("cache_creation_input_tokens") or 0)
        cached_t = int(usage.get("cache_read_input_tokens") or 0)
        prompt_t = uncached_input_t + cache_write_t + cached_t
        completion_t = int(usage.get("output_tokens") or 0)
        hit_rate = f"{(cached_t / prompt_t) * 100:.0f}%" if prompt_t > 0 else "0%"
        total_elapsed = time.monotonic() - t0
        effort_str = self.get_reasoning_summary(original_payload)
        ttft_str = f"{ttft:.1f}s" if ttft is not None else "—"

        print(
            f"{log_timestamp()} [{self.target_model}] -> {actual_model or self.target_model} @ Anthropic | "
            + " | ".join(
                [
                    f"tools {len(emitted_tool_ids)}",
                    f"in {prompt_t}",
                    f"cached {cached_t} ({hit_rate})",
                    f"write {cache_write_t}",
                    f"out {completion_t}",
                    f"effort {effort_str}",
                    f"ttft {ttft_str}",
                    f"total {total_elapsed:.1f}s",
                ]
            ),
            file=sys.stderr,
            flush=True,
        )

        if (
            self._telemetry_tracker is not None
            and not had_error
            and prompt_t > 0
        ):
            self._telemetry_tracker.record_turn(
                session_id=session_id,
                target_model=self.target_model,
                payload=original_payload,
                actual_model=actual_model or self.target_model,
                actual_provider="Anthropic",
                prompt_tokens=prompt_t,
                cached_tokens=cached_t,
                cache_write_tokens=cache_write_t,
                completion_tokens=completion_t,
                reasoning_tokens=0,
                elapsed_s=total_elapsed,
                ttft_s=ttft,
                tool_use_ids=emitted_tool_ids,
            )

    async def _stream_anthropic(
        self,
        req_payload: dict[str, Any],
        *,
        req_headers: dict[str, str],
        original_payload: dict[str, Any],
        session_id: str | None,
    ) -> AsyncIterator[str]:
        t0 = time.monotonic()
        ttft: float | None = None
        actual_model = ""
        usage: dict[str, Any] = dict(DEFAULT_USAGE)
        emitted_tool_ids: list[str] = []
        had_error = False
        recorded = False
        message_started = False

        transient_retries = 0
        max_transient_retries = 1
        empty_stream_retries = 0
        max_empty_stream_retries = 1
        total_attempts = 0
        max_total_attempts = 3

        def _finalize_once() -> None:
            nonlocal recorded
            if recorded:
                return
            recorded = True
            self._record_summary_and_telemetry(
                original_payload=original_payload,
                session_id=session_id,
                actual_model=actual_model,
                usage=usage,
                emitted_tool_ids=emitted_tool_ids,
                had_error=had_error,
                t0=t0,
                ttft=ttft,
            )

        while True:
            total_attempts += 1
            attempt_t0 = time.monotonic()
            saw_message_start = False

            try:
                session_info = f" [session: {session_id}]" if session_id else ""
                print(
                    f"{log_timestamp()} [{self.target_model}] -> Anthropic "
                    f"[attempt {total_attempts}/{max_total_attempts}]{session_info}...",
                    file=sys.stderr,
                    flush=True,
                )

                timeout_config = httpx.Timeout(
                    connect=10.0, read=120.0, write=10.0, pool=5.0
                )

                async with (
                    httpx.AsyncClient(timeout=timeout_config) as client,
                    client.stream(
                        "POST",
                        ANTHROPIC_API_URL,
                        headers=req_headers,
                        json=req_payload,
                    ) as response,
                ):
                    elapsed = time.monotonic() - attempt_t0
                    if response.status_code != 200:
                        error_text = await response.aread()
                        decoded = error_text.decode(errors="replace")
                        error_type, clean_msg = _extract_anthropic_error(
                            response.status_code, decoded
                        )
                        print(
                            f"{log_timestamp()} [{self.target_model}] <- Anthropic HTTP {response.status_code} "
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

                        async for err_ev in yield_error_events(
                            clean_msg, self.target_model, error_type=error_type
                        ):
                            yield err_ev
                        return

                    print(
                        f"{log_timestamp()} [{self.target_model}] <- Anthropic HTTP 200 OK "
                        f"in {elapsed:.1f}s -> streaming to Claude Code",
                        file=sys.stderr,
                        flush=True,
                    )

                    buffer = ""
                    async for chunk in response.aiter_text():
                        buffer += chunk.replace("\r\n", "\n")
                        while "\n\n" in buffer:
                            raw_frame, buffer = buffer.split("\n\n", 1)
                            if not raw_frame.strip():
                                continue

                            event_name, data = _parse_sse_frame(raw_frame)
                            if event_name == "message_start":
                                saw_message_start = True
                                message_started = True
                                if data and isinstance(data.get("message"), dict):
                                    msg_obj = data["message"]
                                    if msg_obj.get("model"):
                                        actual_model = str(msg_obj["model"])
                                    if isinstance(msg_obj.get("usage"), dict):
                                        usage.update(msg_obj["usage"])
                            elif event_name == "content_block_start":
                                if ttft is None:
                                    ttft = time.monotonic() - t0
                                if data and isinstance(data.get("content_block"), dict):
                                    block = data["content_block"]
                                    if block.get("type") == "tool_use" and block.get("id"):
                                        emitted_tool_ids.append(str(block["id"]))
                            elif event_name == "content_block_delta":
                                if ttft is None:
                                    ttft = time.monotonic() - t0
                            elif event_name == "message_delta":
                                if data and isinstance(data.get("usage"), dict):
                                    usage.update(data["usage"])
                            elif event_name == "error":
                                had_error = True
                                if is_debug_enabled() and data:
                                    print(
                                        f"{log_timestamp()} >>> [PROBE Anthropic -> Bridge] SSE error: {data}",
                                        file=sys.stderr,
                                        flush=True,
                                    )
                            elif event_name == "message_stop":
                                _finalize_once()

                            yield raw_frame + "\n\n"

                    if buffer.strip():
                        event_name, data = _parse_sse_frame(buffer)
                        if (
                            event_name == "message_delta"
                            and data
                            and isinstance(data.get("usage"), dict)
                        ):
                            usage.update(data["usage"])
                        elif event_name == "error":
                            had_error = True
                        elif event_name == "message_stop":
                            _finalize_once()
                        yield buffer.rstrip("\n") + "\n\n"

                    if not saw_message_start:
                        if (
                            empty_stream_retries < max_empty_stream_retries
                            and total_attempts < max_total_attempts
                        ):
                            empty_stream_retries += 1
                            await asyncio.sleep(1.0)
                            continue
                        async for err_ev in yield_error_events(
                            "Empty response stream from Anthropic API",
                            self.target_model,
                        ):
                            yield err_ev
                        return

                    _finalize_once()
                    return

            except httpx.HTTPError as exc:
                if (
                    not message_started
                    and transient_retries < max_transient_retries
                    and total_attempts < max_total_attempts
                ):
                    transient_retries += 1
                    await asyncio.sleep(1.5)
                    continue

                if not message_started:
                    async for err_ev in yield_error_events(
                        f"Anthropic request failed: {exc}",
                        self.target_model,
                    ):
                        yield err_ev
                    return

                yield sse(
                    "error",
                    {
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": f"Anthropic stream interrupted: {exc}",
                        },
                    },
                )
                yield sse(
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                        "usage": dict(DEFAULT_USAGE),
                    },
                )
                yield sse("message_stop", {"type": "message_stop"})
                return
