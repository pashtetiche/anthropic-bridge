import hashlib
import json
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_CACHE_MISS_DIR = Path(tempfile.gettempdir()) / "anthropic-bridge-cache-misses"
DEFAULT_CACHE_MISS_THRESHOLD = 0.20
DEFAULT_CACHE_MISS_MAX_FILES = 10
DEFAULT_MAX_TRACKED_STREAMS = 64

_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9._@-]+")
_REASONING_KEYS = (
    "reasoning",
    "reasoning_effort",
    "thinking_budget",
    "enable_thinking",
    "reasoning_split",
)


def resolve_cache_miss_dir(cache_miss_dir: Path | str | None = None) -> Path:
    if cache_miss_dir is not None:
        return Path(cache_miss_dir)
    if env_dir := os.environ.get("ANTHROPIC_BRIDGE_CACHE_MISS_DIR", "").strip():
        return Path(env_dir)
    return DEFAULT_CACHE_MISS_DIR


def sanitize_path_component(value: str | None, fallback: str) -> str:
    if not value:
        return fallback
    cleaned = value.strip().replace("/", "__").replace("\\", "__")
    cleaned = _SAFE_COMPONENT_RE.sub("_", cleaned)
    cleaned = cleaned.lstrip(".")
    if not cleaned:
        return fallback
    if len(cleaned) > 96:
        digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
        cleaned = f"{cleaned[:87]}_{digest}"
    return cleaned


def _strip_cache_control(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: _strip_cache_control(v)
            for k, v in obj.items()
            if k != "cache_control"
        }
    if isinstance(obj, list):
        return [_strip_cache_control(item) for item in obj]
    return obj


def _json_hash(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def _extract_leading_system(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    leading: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") in ("system", "developer"):
            leading.append(msg)
        else:
            break
    return leading


def _extract_non_system_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    leading_count = len(_extract_leading_system(messages))
    return [m for m in messages[leading_count:] if isinstance(m, dict)]


def _extract_text_preview(obj: Any, max_len: int = 120) -> str:
    parts: list[str] = []

    def _collect(node: Any) -> None:
        if len(" ".join(parts)) >= max_len:
            return
        if isinstance(node, str):
            stripped = " ".join(node.split())
            if stripped:
                parts.append(stripped)
        elif isinstance(node, list):
            for item in node:
                _collect(item)
        elif isinstance(node, dict):
            if "text" in node and isinstance(node["text"], str):
                _collect(node["text"])
            elif "content" in node:
                _collect(node["content"])

    _collect(obj)
    joined = " ".join(parts)
    if len(joined) > max_len:
        return joined[: max_len - 3] + "..."
    return joined


def classify_context_stream(
    payload: dict[str, Any],
) -> tuple[str, str, str | None, dict[str, Any]]:
    """Derive a stable context-stream key inside `(session_id, model)`.

    Separates concurrent roles sharing the same session and model slug:
    - Multi-turn / tool-bearing conversations (main agent, Explore, general-purpose
      subagents) are anchored by the first non-system message (ignoring `cache_control`),
      so mutations to `tools`, `system`, or `reasoning` mid-conversation still compare
      against the same conversation's previous turn while parallel subagents stay isolated.
    - Single-turn tool-less calls (e.g. bash auto-mode verifiers, title/summary helpers)
      are grouped by their leading system prompt hash so repeated verifier calls compare
      against each other without clobbering the main agent's history.

    Returns `(context_stream, context_kind, conv_seed_key, context_preview)`.
    """
    messages = payload.get("messages") or []
    leading_sys = _extract_leading_system(messages)
    if not leading_sys and payload.get("system"):
        leading_sys = [{"role": "system", "content": payload["system"]}]
    non_sys = _extract_non_system_messages(messages)
    tools = payload.get("tools") or []

    has_tools = bool(tools)
    has_assistant = any(m.get("role") == "assistant" for m in non_sys)
    first_non_sys = non_sys[0] if non_sys else None

    sys_fp = _json_hash(_strip_cache_control(leading_sys))[:10] if leading_sys else "nosys"
    conv_fp = (
        _json_hash(_strip_cache_control(first_non_sys))[:10]
        if first_non_sys is not None
        else None
    )

    preview: dict[str, Any] = {
        "system_preview": _extract_text_preview(leading_sys) if leading_sys else "",
        "first_user_preview": _extract_text_preview(first_non_sys) if first_non_sys else "",
        "tools_count": len(tools),
        "messages_count": len(messages),
    }

    if conv_fp is not None and (has_tools or has_assistant):
        return f"conv_{conv_fp}", "conversation", None, preview

    conv_seed = f"conv_{conv_fp}" if conv_fp is not None else None
    return f"singleturn_{sys_fp}", "singleturn", conv_seed, preview


def _tool_name(tool: Any, idx: int) -> str:
    if isinstance(tool, dict):
        fn = tool.get("function")
        if isinstance(fn, dict) and fn.get("name"):
            return str(fn["name"])
        if tool.get("name"):
            return str(tool["name"])
    return f"<unnamed:{idx}>"


def _diff_tools(
    prev_tools: list[Any], curr_tools: list[Any]
) -> dict[str, Any]:
    prev_names = [_tool_name(t, i) for i, t in enumerate(prev_tools)]
    curr_names = [_tool_name(t, i) for i, t in enumerate(curr_tools)]
    prev_map = dict(zip(prev_names, prev_tools, strict=False))
    curr_map = dict(zip(curr_names, curr_tools, strict=False))

    prev_set = set(prev_names)
    curr_set = set(curr_names)
    added = [n for n in curr_names if n not in prev_set]
    removed = [n for n in prev_names if n not in curr_set]

    common_prev_order = [n for n in prev_names if n in curr_set]
    common_curr_order = [n for n in curr_names if n in prev_set]
    reordered = common_prev_order != common_curr_order

    modified = [
        n
        for n in common_curr_order
        if prev_map.get(n) != curr_map.get(n)
    ]
    modified_ignoring_cc = [
        n
        for n in common_curr_order
        if _strip_cache_control(prev_map.get(n)) != _strip_cache_control(curr_map.get(n))
    ]
    return {
        "added": added,
        "removed": removed,
        "reordered": reordered,
        "modified": modified,
        "modified_ignoring_cache_control": modified_ignoring_cc,
    }


def _diff_message_keys(prev_msg: Any, curr_msg: Any) -> list[str]:
    if not isinstance(prev_msg, dict) or not isinstance(curr_msg, dict):
        return ["<value>"]
    keys = sorted(set(prev_msg.keys()) | set(curr_msg.keys()))
    return [k for k in keys if prev_msg.get(k) != curr_msg.get(k)]


def _extract_message_text_for_diff(msg: Any) -> str | None:
    if not isinstance(msg, dict):
        return None
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(b, dict) and b.get("type") == "text" for b in content
    ):
        return "\n".join(str(b.get("text", "")) for b in content)
    return None


def _common_prefix_len(a: str, b: str) -> int:
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _compute_text_divergence(
    prev_msg: Any, curr_msg: Any, msg_idx: int
) -> dict[str, Any] | None:
    prev_text = _extract_message_text_for_diff(prev_msg)
    curr_text = _extract_message_text_for_diff(curr_msg)
    if prev_text is None or curr_text is None or prev_text == curr_text:
        return None

    common_len = _common_prefix_len(prev_text, curr_text)
    prev_len = len(prev_text)
    curr_len = len(curr_text)
    prev_non_content = _strip_cache_control(
        {k: v for k, v in prev_msg.items() if k != "content"}
    )
    curr_non_content = _strip_cache_control(
        {k: v for k, v in curr_msg.items() if k != "content"}
    )
    appended_only = (
        common_len == prev_len
        and curr_len > prev_len
        and prev_non_content == curr_non_content
    )

    ctx_before = 30
    ctx_after = 90
    start = max(0, common_len - ctx_before)
    return {
        "message_index": msg_idx,
        "role": curr_msg.get("role") if isinstance(curr_msg, dict) else None,
        "prev_len": prev_len,
        "curr_len": curr_len,
        "common_prefix_chars": common_len,
        "common_prefix_pct_of_prev": (
            round(common_len / prev_len * 100.0, 2) if prev_len else 0.0
        ),
        "appended_only": appended_only,
        "prev_snippet_at_diff": prev_text[start : common_len + ctx_after],
        "curr_snippet_at_diff": curr_text[start : common_len + ctx_after],
    }


def compute_request_diff(
    prev_payload: dict[str, Any],
    curr_payload: dict[str, Any],
    prev_meta: dict[str, Any] | None = None,
    curr_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare previous and current OpenRouter payloads to pinpoint cache-miss causes."""
    prev_meta = prev_meta or {}
    curr_meta = curr_meta or {}

    model_changed = prev_payload.get("model") != curr_payload.get("model")
    actual_model_changed = (
        bool(prev_meta.get("actual_model"))
        and bool(curr_meta.get("actual_model"))
        and prev_meta.get("actual_model") != curr_meta.get("actual_model")
    )
    actual_provider_changed = (
        bool(prev_meta.get("actual_provider"))
        and bool(curr_meta.get("actual_provider"))
        and prev_meta.get("actual_provider") != curr_meta.get("actual_provider")
    )

    reasoning_changed = any(
        prev_payload.get(k) != curr_payload.get(k) for k in _REASONING_KEYS
    )
    cache_control_changed = prev_payload.get("cache_control") != curr_payload.get(
        "cache_control"
    )
    temperature_changed = prev_payload.get("temperature") != curr_payload.get(
        "temperature"
    )
    response_format_changed = prev_payload.get("response_format") != curr_payload.get(
        "response_format"
    )
    session_id_changed = prev_payload.get("session_id") != curr_payload.get(
        "session_id"
    )
    tool_choice_changed = prev_payload.get("tool_choice") != curr_payload.get(
        "tool_choice"
    )

    prev_tools = prev_payload.get("tools") or []
    curr_tools = curr_payload.get("tools") or []
    tools_changed = prev_tools != curr_tools
    tools_changed_ignoring_cc = _strip_cache_control(
        prev_tools
    ) != _strip_cache_control(curr_tools)
    tools_diff = _diff_tools(prev_tools, curr_tools) if tools_changed else None

    prev_msgs = prev_payload.get("messages") or []
    curr_msgs = curr_payload.get("messages") or []

    prev_sys = _extract_leading_system(prev_msgs)
    curr_sys = _extract_leading_system(curr_msgs)
    system_changed = prev_sys != curr_sys
    system_changed_ignoring_cc = _strip_cache_control(
        prev_sys
    ) != _strip_cache_control(curr_sys)

    messages_shrank = len(curr_msgs) < len(prev_msgs)
    prefix_len = min(len(prev_msgs), len(curr_msgs))

    first_diff_idx: int | None = None
    first_diff_keys: list[str] = []
    for i in range(prefix_len):
        if prev_msgs[i] != curr_msgs[i]:
            first_diff_idx = i
            first_diff_keys = _diff_message_keys(prev_msgs[i], curr_msgs[i])
            break

    first_diff_idx_ignoring_cc: int | None = None
    first_diff_keys_ignoring_cc: list[str] = []
    for i in range(prefix_len):
        p_clean = _strip_cache_control(prev_msgs[i])
        c_clean = _strip_cache_control(curr_msgs[i])
        if p_clean != c_clean:
            first_diff_idx_ignoring_cc = i
            first_diff_keys_ignoring_cc = _diff_message_keys(p_clean, c_clean)
            break

    messages_prefix_changed = first_diff_idx is not None
    messages_prefix_changed_ignoring_cc = first_diff_idx_ignoring_cc is not None
    shared_prefix_messages = (
        first_diff_idx if first_diff_idx is not None else prefix_len
    )
    shared_prefix_messages_ignoring_cc = (
        first_diff_idx_ignoring_cc
        if first_diff_idx_ignoring_cc is not None
        else prefix_len
    )

    first_diff_text_divergence: dict[str, Any] | None = None
    if first_diff_idx_ignoring_cc is not None:
        first_diff_text_divergence = _compute_text_divergence(
            prev_msgs[first_diff_idx_ignoring_cc],
            curr_msgs[first_diff_idx_ignoring_cc],
            first_diff_idx_ignoring_cc,
        )

    last_message_appended_only = (
        len(prev_msgs) == len(curr_msgs)
        and len(prev_msgs) > 0
        and first_diff_idx_ignoring_cc == len(prev_msgs) - 1
        and first_diff_text_divergence is not None
        and bool(first_diff_text_divergence.get("appended_only"))
    )

    changed_fields: list[str] = []
    if model_changed:
        changed_fields.append("model")
    if actual_model_changed:
        changed_fields.append("actual_model")
    if actual_provider_changed:
        changed_fields.append("actual_provider")
    if reasoning_changed:
        changed_fields.append("reasoning")
    if response_format_changed:
        changed_fields.append("response_format")
    if tools_changed:
        changed_fields.append("tools")
    if tool_choice_changed:
        changed_fields.append("tool_choice")
    if system_changed:
        changed_fields.append("system")
    if messages_shrank:
        changed_fields.append("messages_shrank")
    if first_diff_idx is not None:
        keys_str = ",".join(first_diff_keys)
        changed_fields.append(f"messages[{first_diff_idx}]({keys_str})")
    if cache_control_changed:
        changed_fields.append("cache_control")
    if temperature_changed:
        changed_fields.append("temperature")
    if session_id_changed:
        changed_fields.append("session_id")

    prefix_identical = not any(
        (
            model_changed,
            reasoning_changed,
            response_format_changed,
            tools_changed,
            system_changed,
            messages_shrank,
            messages_prefix_changed,
            cache_control_changed,
            temperature_changed,
        )
    )
    prefix_identical_ignoring_cc = not any(
        (
            model_changed,
            reasoning_changed,
            response_format_changed,
            tools_changed_ignoring_cc,
            system_changed_ignoring_cc,
            messages_shrank,
            messages_prefix_changed_ignoring_cc,
            temperature_changed,
        )
    )
    prefix_extended_in_last_msg = last_message_appended_only and not any(
        (
            model_changed,
            reasoning_changed,
            response_format_changed,
            tools_changed_ignoring_cc,
            system_changed_ignoring_cc,
            temperature_changed,
        )
    )

    summary: dict[str, Any] = {
        "prefix_identical": prefix_identical,
        "prefix_identical_ignoring_cache_control": prefix_identical_ignoring_cc,
        "prefix_extended_in_last_message": prefix_extended_in_last_msg,
        "changed_fields": changed_fields,
        "model_changed": model_changed,
        "actual_model_changed": actual_model_changed,
        "actual_provider_changed": actual_provider_changed,
        "reasoning_changed": reasoning_changed,
        "response_format_changed": response_format_changed,
        "cache_control_changed": cache_control_changed,
        "temperature_changed": temperature_changed,
        "session_id_changed": session_id_changed,
        "tool_choice_changed": tool_choice_changed,
        "tools_changed": tools_changed,
        "tools_changed_ignoring_cache_control": tools_changed_ignoring_cc,
        "tools_count_prev": len(prev_tools),
        "tools_count_curr": len(curr_tools),
        "tools_hash_prev": _json_hash(prev_tools) if prev_tools else None,
        "tools_hash_curr": _json_hash(curr_tools) if curr_tools else None,
        "system_changed": system_changed,
        "system_changed_ignoring_cache_control": system_changed_ignoring_cc,
        "messages_count_prev": len(prev_msgs),
        "messages_count_curr": len(curr_msgs),
        "messages_shrank": messages_shrank,
        "shared_prefix_messages": shared_prefix_messages,
        "shared_prefix_messages_ignoring_cache_control": shared_prefix_messages_ignoring_cc,
        "last_message_appended_only": last_message_appended_only,
        "first_diff_message_index": first_diff_idx,
        "first_diff_message_keys": first_diff_keys,
        "first_diff_message_index_ignoring_cache_control": first_diff_idx_ignoring_cc,
        "first_diff_message_keys_ignoring_cache_control": first_diff_keys_ignoring_cc,
    }
    if first_diff_text_divergence is not None:
        summary["first_diff_text_divergence"] = first_diff_text_divergence
    if tools_diff is not None:
        summary["tools_diff"] = tools_diff
    return summary


@dataclass(frozen=True)
class RequestSnapshot:
    turn_number: int
    timestamp_iso: str
    monotonic_ts: float
    payload_json: str
    actual_model: str
    actual_provider: str
    prompt_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    hit_rate: float
    session_header: str | None

    def to_meta_dict(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "turn_number": self.turn_number,
            "timestamp": self.timestamp_iso,
            "actual_model": self.actual_model,
            "actual_provider": self.actual_provider,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "hit_rate_pct": round(self.hit_rate * 100.0, 2),
        }
        if self.session_header:
            meta["request_headers"] = {"x-session-id": self.session_header}
        return meta


@dataclass(frozen=True)
class CacheMissEvent:
    file_path: Path
    session_key: str
    target_model: str
    context_stream: str
    context_kind: str
    turn_number: int
    hit_rate: float
    threshold: float
    seconds_since_previous: float
    diff_summary: dict[str, Any]
    prev_provider: str
    curr_provider: str


class OpenRouterCacheMissTracker:
    """Tracks the previous OpenRouter request per `(session, model, context_stream)` in
    memory and dumps both previous + current full payloads to disk whenever cache hit
    rate drops below `threshold` (default 20%). Keeps up to `max_files` dumps per
    session/model/context_stream folder.
    """

    def __init__(
        self,
        base_dir: Path | str | None = None,
        threshold: float = DEFAULT_CACHE_MISS_THRESHOLD,
        max_files: int = DEFAULT_CACHE_MISS_MAX_FILES,
        max_tracked_streams: int = DEFAULT_MAX_TRACKED_STREAMS,
    ) -> None:
        self.base_dir = resolve_cache_miss_dir(base_dir)
        self.threshold = max(0.0, min(1.0, float(threshold)))
        self.max_files = max(1, int(max_files))
        self.max_tracked_streams = max(1, int(max_tracked_streams))
        self._lock = threading.Lock()
        self._last_requests: OrderedDict[tuple[str, str, str], RequestSnapshot] = (
            OrderedDict()
        )
        # Small side-cache so a tool-less Turn 1 (initially classified as singleturn)
        # can seamlessly promote into a `conv_*` stream if Turn 2 adds an assistant turn.
        self._singleturn_conv_seeds: OrderedDict[
            tuple[str, str, str], RequestSnapshot
        ] = OrderedDict()
        self._max_conv_seeds = max(16, self.max_tracked_streams // 2)
        self._write_seq = 0

    def record_and_check(
        self,
        *,
        session_id: str | None,
        target_model: str,
        payload: dict[str, Any],
        actual_model: str,
        actual_provider: str,
        prompt_tokens: int,
        cached_tokens: int,
        cache_write_tokens: int = 0,
        completion_tokens: int = 0,
        reasoning_tokens: int = 0,
        session_header: str | None = None,
    ) -> CacheMissEvent | None:
        if prompt_tokens <= 0:
            return None

        session_key = (session_id or "").strip() or "no-session"
        model_key = target_model.strip() or "unknown-model"
        context_stream, context_kind, conv_seed, context_preview = (
            classify_context_stream(payload)
        )
        stream_key = (session_key, model_key, context_stream)

        now_utc = datetime.now(timezone.utc)
        now_mono = time.monotonic()
        hit_rate = cached_tokens / prompt_tokens
        payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

        with self._lock:
            prev_snapshot = self._last_requests.get(stream_key)
            if prev_snapshot is None and context_kind == "conversation":
                prev_snapshot = self._singleturn_conv_seeds.pop(stream_key, None)

            turn_number = (prev_snapshot.turn_number + 1) if prev_snapshot else 1
            curr_snapshot = RequestSnapshot(
                turn_number=turn_number,
                timestamp_iso=now_utc.isoformat(),
                monotonic_ts=now_mono,
                payload_json=payload_json,
                actual_model=actual_model,
                actual_provider=actual_provider,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                cache_write_tokens=cache_write_tokens,
                completion_tokens=completion_tokens,
                reasoning_tokens=reasoning_tokens,
                hit_rate=hit_rate,
                session_header=session_header,
            )
            self._last_requests[stream_key] = curr_snapshot
            self._last_requests.move_to_end(stream_key)
            while len(self._last_requests) > self.max_tracked_streams:
                self._last_requests.popitem(last=False)

            if conv_seed is not None:
                seed_key = (session_key, model_key, conv_seed)
                # Store Turn-1 seed with turn_number=1 so a promoted Turn 2 starts at turn 2.
                seed_snapshot = (
                    curr_snapshot
                    if curr_snapshot.turn_number == 1
                    else RequestSnapshot(
                        turn_number=1,
                        timestamp_iso=curr_snapshot.timestamp_iso,
                        monotonic_ts=curr_snapshot.monotonic_ts,
                        payload_json=curr_snapshot.payload_json,
                        actual_model=curr_snapshot.actual_model,
                        actual_provider=curr_snapshot.actual_provider,
                        prompt_tokens=curr_snapshot.prompt_tokens,
                        cached_tokens=curr_snapshot.cached_tokens,
                        cache_write_tokens=curr_snapshot.cache_write_tokens,
                        completion_tokens=curr_snapshot.completion_tokens,
                        reasoning_tokens=curr_snapshot.reasoning_tokens,
                        hit_rate=curr_snapshot.hit_rate,
                        session_header=curr_snapshot.session_header,
                    )
                )
                self._singleturn_conv_seeds[seed_key] = seed_snapshot
                self._singleturn_conv_seeds.move_to_end(seed_key)
                while len(self._singleturn_conv_seeds) > self._max_conv_seeds:
                    self._singleturn_conv_seeds.popitem(last=False)

            if prev_snapshot is None or hit_rate >= self.threshold:
                return None

            self._write_seq += 1
            write_seq = self._write_seq

        dt_seconds = round(
            max(0.0, curr_snapshot.monotonic_ts - prev_snapshot.monotonic_ts), 2
        )
        prev_payload = json.loads(prev_snapshot.payload_json)
        curr_payload = json.loads(curr_snapshot.payload_json)
        prev_meta = prev_snapshot.to_meta_dict()
        curr_meta = curr_snapshot.to_meta_dict()
        diff_summary = compute_request_diff(
            prev_payload,
            curr_payload,
            prev_meta=prev_meta,
            curr_meta=curr_meta,
        )

        dump_doc: dict[str, Any] = {
            "event": "cache_miss",
            "timestamp": curr_snapshot.timestamp_iso,
            "session_id": session_key,
            "target_model": model_key,
            "context_stream": context_stream,
            "context_kind": context_kind,
            "context_preview": context_preview,
            "threshold_pct": round(self.threshold * 100.0, 2),
            "hit_rate_pct": round(hit_rate * 100.0, 2),
            "seconds_since_previous": dt_seconds,
            "previous_meta": prev_meta,
            "current_meta": curr_meta,
            "diff_summary": diff_summary,
            "previous_request": prev_payload,
            "current_request": curr_payload,
        }

        file_path = self._write_dump(
            session_key=session_key,
            model_key=model_key,
            context_stream=context_stream,
            now_utc=now_utc,
            turn_number=turn_number,
            write_seq=write_seq,
            hit_rate=hit_rate,
            dump_doc=dump_doc,
        )
        if file_path is None:
            return None

        return CacheMissEvent(
            file_path=file_path,
            session_key=session_key,
            target_model=model_key,
            context_stream=context_stream,
            context_kind=context_kind,
            turn_number=turn_number,
            hit_rate=hit_rate,
            threshold=self.threshold,
            seconds_since_previous=dt_seconds,
            diff_summary=diff_summary,
            prev_provider=prev_snapshot.actual_provider or "?",
            curr_provider=curr_snapshot.actual_provider or "?",
        )

    def _write_dump(
        self,
        *,
        session_key: str,
        model_key: str,
        context_stream: str,
        now_utc: datetime,
        turn_number: int,
        write_seq: int,
        hit_rate: float,
        dump_doc: dict[str, Any],
    ) -> Path | None:
        session_dir_name = sanitize_path_component(session_key, "no-session")
        model_dir_name = sanitize_path_component(model_key, "unknown-model")
        context_dir_name = sanitize_path_component(context_stream, "default")
        target_dir = self.base_dir / session_dir_name / model_dir_name / context_dir_name

        stamp = now_utc.strftime("%Y%m%d-%H%M%S")
        millis = f"{now_utc.microsecond // 1000:03d}"
        hit_pct_int = int(round(hit_rate * 100))
        filename = (
            f"{stamp}-{millis}_s{write_seq:04d}_t{turn_number:03d}_hit{hit_pct_int}pct.json"
        )
        final_path = target_dir / filename
        serialized = json.dumps(dump_doc, ensure_ascii=False, indent=2)

        with self._lock:
            try:
                target_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = target_dir / f".{filename}.tmp.{os.getpid()}.{threading.get_ident()}"
                tmp_path.write_text(serialized, encoding="utf-8")
                os.replace(tmp_path, final_path)

                self._prune_old_files(target_dir)
                self._update_latest_symlink(final_path)
            except OSError:
                return None

        return final_path

    def _prune_old_files(self, target_dir: Path) -> None:
        json_files = sorted(
            p for p in target_dir.iterdir() if p.is_file() and p.suffix == ".json"
        )
        excess = len(json_files) - self.max_files
        if excess > 0:
            for old_file in json_files[:excess]:
                try:
                    old_file.unlink()
                except OSError:
                    pass

    def _update_latest_symlink(self, final_path: Path) -> None:
        latest_link = self.base_dir / "latest.json"
        try:
            if latest_link.is_symlink() or latest_link.exists():
                latest_link.unlink()
            latest_link.symlink_to(final_path)
        except OSError:
            pass
