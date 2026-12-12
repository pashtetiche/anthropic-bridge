import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .cache_debug import DEFAULT_CACHE_MISS_THRESHOLD, classify_context_stream

DEFAULT_MAX_TELEMETRY_STREAMS = 128
DEFAULT_MAX_TOOL_INDEX = 2048
DEFAULT_MAX_SERVED_TURNS = 2048
CACHE_MISS_MIN_PROMPT_TOKENS = 4096
IDLE_REPORT_THRESHOLD_SECONDS = 60.0

SUPPORTED_HOOK_EVENTS = frozenset(
    {
        "PostToolBatch",
        "PostToolUse",
        "PostToolUseFailure",
        "UserPromptSubmit",
        "SessionStart",
    }
)


def format_tokens_compact(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.2f}M"
    if tokens >= 1_000:
        return f"{tokens / 1_000:.1f}k"
    return str(tokens)


def format_usd(amount: float) -> str:
    if amount <= 0.0:
        return "$0"
    if amount < 0.01:
        formatted = f"{amount:.4f}".rstrip("0").rstrip(".")
        return f"${formatted}"
    return f"${amount:.2f}"


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


@dataclass(frozen=True)
class TurnTelemetry:
    session_id: str
    context_stream: str
    turn: int
    timestamp: float
    monotonic: float
    stream_started_monotonic: float
    target_model: str
    actual_model: str
    actual_provider: str
    prompt_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cost_usd: float | None
    is_byok: bool
    elapsed_s: float
    ttft_s: float | None
    tool_use_ids: tuple[str, ...]
    prev_hit_rate: float | None
    prev_provider: str | None
    stream_total_cost: float
    session_total_cost: float
    stream_total_prompt_tokens: int
    stream_total_cached_tokens: int

    @property
    def turn_uid(self) -> str:
        return f"{self.session_id}:{self.context_stream}:{self.turn}"

    @property
    def hit_rate(self) -> float:
        return self.cached_tokens / self.prompt_tokens if self.prompt_tokens > 0 else 0.0

    @property
    def avg_hit_rate(self) -> float:
        return (
            self.stream_total_cached_tokens / self.stream_total_prompt_tokens
            if self.stream_total_prompt_tokens > 0
            else 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "context_stream": self.context_stream,
            "turn": self.turn,
            "timestamp": self.timestamp,
            "target_model": self.target_model,
            "actual_model": self.actual_model,
            "actual_provider": self.actual_provider,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "hit_rate": round(self.hit_rate, 4),
            "avg_hit_rate": round(self.avg_hit_rate, 4),
            "cost_usd": self.cost_usd,
            "is_byok": self.is_byok,
            "stream_total_cost": round(self.stream_total_cost, 6),
            "session_total_cost": round(self.session_total_cost, 6),
            "elapsed_s": round(self.elapsed_s, 3),
            "ttft_s": round(self.ttft_s, 3) if self.ttft_s is not None else None,
            "prev_hit_rate": (
                round(self.prev_hit_rate, 4) if self.prev_hit_rate is not None else None
            ),
            "prev_provider": self.prev_provider,
            "tool_use_ids": list(self.tool_use_ids),
        }


@dataclass
class _StreamState:
    started_monotonic: float
    turn: int = 0
    total_cost: float = 0.0
    total_prompt_tokens: int = 0
    total_cached_tokens: int = 0
    last_hit_rate: float | None = None
    last_provider: str | None = None


def _resolve_effective_cost(
    cost: float | None, upstream_cost: float | None
) -> tuple[float | None, bool]:
    if cost is not None and cost > 0:
        return float(cost), False
    if upstream_cost is not None and upstream_cost > 0:
        return float(upstream_cost), True
    if cost is not None:
        return 0.0, False
    return None, False


def _extract_hook_tool_ids(hook_body: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    tool_calls = hook_body.get("tool_calls")
    if isinstance(tool_calls, list):
        for item in tool_calls:
            if isinstance(item, dict):
                tid = item.get("tool_use_id")
                if isinstance(tid, str) and tid:
                    ids.append(tid)
    single_tid = hook_body.get("tool_use_id")
    if isinstance(single_tid, str) and single_tid and single_tid not in ids:
        ids.append(single_tid)
    return ids


class SessionTelemetryTracker:
    """In-memory per-session/per-stream telemetry tracker for Claude Code HTTP hooks.

    Tracks OpenRouter turn usage (context size, prompt cache hit rate, USD cost,
    upstream provider, and elapsed time) indexed by both `(session_id, context_stream)`
    and emitted `tool_use_id`, so parallel subagents sharing a `session_id` stay
    isolated and single-turn helper calls (e.g. auto-mode verifiers) never clobber
    the main conversation's metrics.
    """

    def __init__(
        self,
        *,
        cache_miss_threshold: float = DEFAULT_CACHE_MISS_THRESHOLD,
        max_streams: int = DEFAULT_MAX_TELEMETRY_STREAMS,
        max_tool_index: int = DEFAULT_MAX_TOOL_INDEX,
        max_served_turns: int = DEFAULT_MAX_SERVED_TURNS,
    ) -> None:
        self.cache_miss_threshold = max(0.0, min(1.0, float(cache_miss_threshold)))
        self.max_streams = max(1, int(max_streams))
        self.max_tool_index = max(1, int(max_tool_index))
        self.max_served_turns = max(1, int(max_served_turns))
        self._lock = threading.Lock()
        self._streams: OrderedDict[tuple[str, str], _StreamState] = OrderedDict()
        self._session_cost: OrderedDict[str, float] = OrderedDict()
        self._by_tool_use_id: OrderedDict[str, TurnTelemetry] = OrderedDict()
        self._latest_by_session: OrderedDict[str, TurnTelemetry] = OrderedDict()
        self._served_turns: OrderedDict[str, float] = OrderedDict()

    def record_turn(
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
        cost: float | None = None,
        upstream_cost: float | None = None,
        elapsed_s: float = 0.0,
        ttft_s: float | None = None,
        tool_use_ids: Iterable[str] = (),
        now_wall: float | None = None,
        now_mono: float | None = None,
    ) -> TurnTelemetry | None:
        if not session_id:
            return None
        session_key = str(session_id).strip()[:256]
        if not session_key or prompt_tokens <= 0:
            return None

        context_stream, context_kind, _, _ = classify_context_stream(payload)
        effective_cost, is_byok = _resolve_effective_cost(cost, upstream_cost)
        wall = time.time() if now_wall is None else now_wall
        mono = time.monotonic() if now_mono is None else now_mono
        clean_tool_ids = tuple(str(tid) for tid in tool_use_ids if tid)

        with self._lock:
            prev_session_cost = self._session_cost.get(session_key, 0.0)
            new_session_cost = prev_session_cost + (effective_cost or 0.0)
            self._session_cost[session_key] = new_session_cost
            self._session_cost.move_to_end(session_key)
            while len(self._session_cost) > self.max_streams:
                self._session_cost.popitem(last=False)

            # Single-turn tool-less helper calls (auto-mode bash verifier, title
            # generators) still count toward session spend, but must not overwrite
            # the conversation stream's turn metrics.
            if context_kind != "conversation":
                return None

            stream_key = (session_key, context_stream)
            state = self._streams.get(stream_key)
            if state is None:
                state = _StreamState(started_monotonic=mono - max(0.0, elapsed_s))
                self._streams[stream_key] = state
            else:
                self._streams.move_to_end(stream_key)

            prev_hit_rate = state.last_hit_rate
            prev_provider = state.last_provider

            state.turn += 1
            state.total_cost += effective_cost or 0.0
            state.total_prompt_tokens += prompt_tokens
            state.total_cached_tokens += cached_tokens
            state.last_hit_rate = cached_tokens / prompt_tokens
            state.last_provider = actual_provider or state.last_provider

            while len(self._streams) > self.max_streams:
                self._streams.popitem(last=False)

            record = TurnTelemetry(
                session_id=session_key,
                context_stream=context_stream,
                turn=state.turn,
                timestamp=wall,
                monotonic=mono,
                stream_started_monotonic=state.started_monotonic,
                target_model=target_model,
                actual_model=actual_model,
                actual_provider=actual_provider,
                prompt_tokens=prompt_tokens,
                cached_tokens=cached_tokens,
                cache_write_tokens=cache_write_tokens,
                completion_tokens=completion_tokens,
                reasoning_tokens=reasoning_tokens,
                cost_usd=effective_cost,
                is_byok=is_byok,
                elapsed_s=elapsed_s,
                ttft_s=ttft_s,
                tool_use_ids=clean_tool_ids,
                prev_hit_rate=prev_hit_rate,
                prev_provider=prev_provider,
                stream_total_cost=state.total_cost,
                session_total_cost=new_session_cost,
                stream_total_prompt_tokens=state.total_prompt_tokens,
                stream_total_cached_tokens=state.total_cached_tokens,
            )

            self._latest_by_session[session_key] = record
            self._latest_by_session.move_to_end(session_key)
            while len(self._latest_by_session) > self.max_streams:
                self._latest_by_session.popitem(last=False)

            for tid in clean_tool_ids:
                self._by_tool_use_id[tid] = record
                self._by_tool_use_id.move_to_end(tid)
            while len(self._by_tool_use_id) > self.max_tool_index:
                self._by_tool_use_id.popitem(last=False)

            return record

    def format_line(
        self,
        record: TurnTelemetry,
        *,
        now_wall: float | None = None,
        now_mono: float | None = None,
    ) -> str:
        wall = time.time() if now_wall is None else now_wall
        mono = time.monotonic() if now_mono is None else now_mono

        hit_pct = round(record.hit_rate * 100)
        avg_pct = round(record.avg_hit_rate * 100)
        is_cache_miss = (
            record.turn >= 2
            and record.prompt_tokens >= CACHE_MISS_MIN_PROMPT_TOKENS
            and record.hit_rate < self.cache_miss_threshold
        )
        provider_switched = (
            bool(record.prev_provider)
            and bool(record.actual_provider)
            and record.prev_provider != "?"
            and record.actual_provider != "?"
            and record.prev_provider != record.actual_provider
        )

        cache_notes: list[str] = []
        if is_cache_miss:
            cache_notes.append("MISS")
            if record.prev_hit_rate is not None:
                cache_notes.append(f"prev {round(record.prev_hit_rate * 100)}%")
        else:
            if record.cache_write_tokens > 0:
                cache_notes.append(f"write {format_tokens_compact(record.cache_write_tokens)}")
            if record.turn >= 2:
                cache_notes.append(f"avg {avg_pct}%")
        if provider_switched:
            cache_notes.append(f"provider {record.prev_provider}->{record.actual_provider}")

        cache_part = f"cache {hit_pct}%"
        if cache_notes:
            cache_part += f" ({', '.join(cache_notes)})"

        parts: list[str] = [
            f"turn {record.turn}",
            f"ctx {format_tokens_compact(record.prompt_tokens)}",
            cache_part,
        ]

        if record.cost_usd is not None or record.stream_total_cost > 0:
            byok_prefix = "byok " if record.is_byok else ""
            if record.cost_usd is not None:
                cost_str = (
                    f"cost {byok_prefix}+{format_usd(record.cost_usd)} / "
                    f"{format_usd(record.stream_total_cost)}"
                )
            else:
                cost_str = f"cost {format_usd(record.stream_total_cost)}"
            if record.session_total_cost > record.stream_total_cost + 0.0005:
                cost_str += f" (session {format_usd(record.session_total_cost)})"
            parts.append(cost_str)

        elapsed_total = max(0.0, mono - record.stream_started_monotonic)
        idle_s = max(0.0, mono - record.monotonic)
        elapsed_part = f"elapsed {format_duration(elapsed_total)}"
        if idle_s >= IDLE_REPORT_THRESHOLD_SECONDS:
            elapsed_part += f" (idle {format_duration(idle_s)})"
        parts.append(elapsed_part)

        parts.append(time.strftime("%H:%M", time.localtime(wall)))

        model_label = record.actual_model or record.target_model
        if model_label:
            if record.actual_provider and record.actual_provider != "?":
                parts.append(f"{model_label} @ {record.actual_provider}")
            else:
                parts.append(model_label)

        return "Session telemetry: " + " | ".join(parts)

    def build_hook_response(
        self,
        hook_body: dict[str, Any],
        *,
        now_wall: float | None = None,
        now_mono: float | None = None,
    ) -> dict[str, Any]:
        event_name = str(hook_body.get("hook_event_name") or "").strip()
        if event_name not in SUPPORTED_HOOK_EVENTS:
            return {}

        if event_name == "SessionStart" and hook_body.get("source") != "resume":
            return {}

        raw_sid = hook_body.get("session_id")
        session_id = str(raw_sid).strip()[:256] if raw_sid else None
        tool_ids = _extract_hook_tool_ids(hook_body)
        mono = time.monotonic() if now_mono is None else now_mono
        wall = time.time() if now_wall is None else now_wall

        with self._lock:
            record: TurnTelemetry | None = None
            for tid in tool_ids:
                record = self._by_tool_use_id.get(tid)
                if record is not None:
                    break
            if record is None and session_id:
                record = self._latest_by_session.get(session_id)

            if record is None:
                return {}

            already_served = record.turn_uid in self._served_turns
            idle_s = max(0.0, mono - record.monotonic)

            if event_name in ("PostToolBatch", "PostToolUse", "PostToolUseFailure"):
                if already_served:
                    return {}
            elif event_name == "UserPromptSubmit":
                if already_served and idle_s < IDLE_REPORT_THRESHOLD_SECONDS:
                    return {}

            self._served_turns[record.turn_uid] = mono
            self._served_turns.move_to_end(record.turn_uid)
            while len(self._served_turns) > self.max_served_turns:
                self._served_turns.popitem(last=False)

        line = self.format_line(record, now_wall=wall, now_mono=mono)
        return {
            "hookSpecificOutput": {
                "hookEventName": event_name,
                "additionalContext": line,
            }
        }

    def get_session_snapshot(
        self,
        session_id: str,
        *,
        now_wall: float | None = None,
        now_mono: float | None = None,
    ) -> dict[str, Any] | None:
        session_key = session_id.strip()[:256]
        if not session_key:
            return None
        with self._lock:
            record = self._latest_by_session.get(session_key)
        if record is None:
            return None
        return {
            "telemetry": self.format_line(record, now_wall=now_wall, now_mono=now_mono),
            "latest_turn": record.to_dict(),
        }
