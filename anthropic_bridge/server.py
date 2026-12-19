import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from .cache import get_reasoning_cache
from .cache_debug import (
    DEFAULT_CACHE_MISS_MAX_FILES,
    DEFAULT_CACHE_MISS_THRESHOLD,
    OpenRouterCacheMissTracker,
)
from .logging import (
    extract_client_reasoning_summary,
    is_debug_enabled,
    log_timestamp,
    record_request_log,
    setup_access_logging,
)
from .protocol import collect_anthropic_response, estimate_anthropic_input_tokens
from .providers import (
    AnthropicProvider,
    CopilotProvider,
    OpenAIProvider,
    OpenRouterProvider,
    SubQProvider,
)
from .providers.openai.auth import auth_file_exists
from .telemetry import SessionTelemetryTracker

ProviderType = Literal["openrouter", "copilot", "openai", "subq", "anthropic"]
SESSION_HASH_INCLUDE_SYSTEM = False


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


def _derive_session_id_hash(body: dict[str, Any]) -> str | None:
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None

    leading_users: list[dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if not leading_users and role in ("system", "developer"):
            continue
        if role == "user":
            leading_users.append(msg)
        else:
            break

    if not leading_users:
        return None

    cleaned_users = [_strip_cache_control(msg) for msg in leading_users]
    user_key: Any = cleaned_users[0] if len(cleaned_users) == 1 else cleaned_users
    if SESSION_HASH_INCLUDE_SYSTEM:
        hash_target: Any = {
            "system": _strip_cache_control(body.get("system")),
            "first_user": user_key,
        }
    else:
        hash_target = user_key

    serialized = json.dumps(hash_target, sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:32]
    return f"h-{digest}"


def _extract_session_id_with_source(
    request: Request, body: dict[str, Any]
) -> tuple[str | None, str | None]:
    for header, source in (
        ("x-claude-code-session-id", "claude-code"),
        ("x-session-id", "header"),
        ("session-id", "header"),
        ("x-claude-session-id", "claude-code"),
        ("claude-session-id", "claude-code"),
        ("claude-code-session-id", "claude-code"),
        ("anthropic-session-id", "header"),
    ):
        if val := request.headers.get(header):
            return str(val).strip()[:256], source

    if body_sid := body.get("session_id"):
        return str(body_sid).strip()[:256], "header"

    if metadata := body.get("metadata"):
        if isinstance(metadata, dict):
            for key in ("session_id", "session", "conversation_id"):
                if val := metadata.get(key):
                    return str(val).strip()[:256], "header"

            if user_id := metadata.get("user_id"):
                if isinstance(user_id, str):
                    if user_id.startswith("{") and "session_id" in user_id:
                        try:
                            parsed = json.loads(user_id)
                            if isinstance(parsed, dict) and (sid := parsed.get("session_id")):
                                return str(sid).strip()[:256], "claude-code"
                        except Exception:
                            pass
                    return user_id.strip()[:256], "header"

    if hashed_sid := _derive_session_id_hash(body):
        return hashed_sid, "hash"

    return None, None


def _extract_session_id(request: Request, body: dict[str, Any]) -> str | None:
    session_id, _ = _extract_session_id_with_source(request, body)
    return session_id


@dataclass
class ProxyConfig:
    openrouter_api_key: str | None = None
    copilot_token: str | None = None
    subq_api_key: str | None = None
    anthropic_api_key: str | None = None
    cache_miss_debug: bool = True
    cache_miss_dir: Path | str | None = None
    cache_miss_threshold: float = DEFAULT_CACHE_MISS_THRESHOLD
    cache_miss_max_files: int = DEFAULT_CACHE_MISS_MAX_FILES


class AnthropicBridge:
    def __init__(self, config: ProxyConfig):
        self.config = config
        self.app = FastAPI(title="Anthropic Bridge")
        self._openrouter_clients: dict[str, OpenRouterProvider] = {}
        self._openai_clients: dict[str, OpenAIProvider] = {}
        self._copilot_clients: dict[str, CopilotProvider] = {}
        self._subq_clients: dict[str, SubQProvider] = {}
        self._anthropic_clients: dict[str, AnthropicProvider] = {}
        self._cache_miss_tracker: OpenRouterCacheMissTracker | None = (
            OpenRouterCacheMissTracker(
                base_dir=config.cache_miss_dir,
                threshold=config.cache_miss_threshold,
                max_files=config.cache_miss_max_files,
            )
            if config.cache_miss_debug
            else None
        )
        self._telemetry_tracker = SessionTelemetryTracker(
            cache_miss_threshold=config.cache_miss_threshold
        )
        self._setup_routes()
        self._setup_cors()
        setup_access_logging()
        get_reasoning_cache()

    def _setup_cors(self) -> None:
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )

    def _setup_routes(self) -> None:
        @self.app.api_route("/", methods=["GET", "HEAD"])
        async def root() -> dict[str, str]:
            return {"status": "ok", "message": "Anthropic Bridge"}

        @self.app.api_route("/health", methods=["GET", "HEAD"])
        async def health() -> dict[str, str]:
            return {"status": "ok"}

        @self.app.api_route("/api/hello", methods=["GET", "HEAD"])
        async def api_hello() -> JSONResponse:
            return JSONResponse(
                {
                    "status": "ok",
                    "service": "anthropic-bridge",
                    "message": "Hello! This is an Anthropic-to-OpenRouter/Copilot bridge.",
                    "endpoints": {
                        "messages": "/v1/messages",
                        "count_tokens": "/v1/messages/count_tokens",
                        "telemetry_hook": "/hooks/telemetry",
                        "telemetry_snapshot": "/v1/telemetry/{session_id}",
                        "health": "/health",
                    },
                },
                headers={"X-Service": "anthropic-bridge"},
            )

        @self.app.post("/hooks/telemetry")
        async def telemetry_hook(request: Request) -> JSONResponse:
            try:
                body = await request.json()
            except Exception:
                return JSONResponse({})
            if not isinstance(body, dict):
                return JSONResponse({})

            response_body = self._telemetry_tracker.build_hook_response(body)
            if is_debug_enabled():
                import sys

                event_name = body.get("hook_event_name", "?")
                sid = body.get("session_id", "?")
                injected = (
                    response_body.get("hookSpecificOutput", {}).get("additionalContext")
                    if response_body
                    else None
                )
                print(
                    f"{log_timestamp()} >>> [HOOK /hooks/telemetry] event={event_name} "
                    f"session={sid} -> {injected or '<empty>'}",
                    file=sys.stderr,
                    flush=True,
                )
            return JSONResponse(response_body)

        @self.app.get("/v1/telemetry/{session_id}")
        async def telemetry_snapshot(session_id: str) -> JSONResponse:
            snapshot = self._telemetry_tracker.get_session_snapshot(session_id)
            if snapshot is None:
                return JSONResponse(
                    status_code=404,
                    content={"error": "No telemetry recorded for session."},
                )
            return JSONResponse(snapshot)

        @self.app.post("/v1/messages/count_tokens")
        async def count_tokens(request: Request) -> JSONResponse:
            body = await request.json()
            session_id = _extract_session_id(request, body)
            model = body.get("model", "")
            client_reasoning = extract_client_reasoning_summary(body)
            client_addr = (
                f"{request.client.host}:{request.client.port}"
                if request.client
                else ""
            )
            record_request_log(
                client_addr=client_addr,
                model=model,
                client_reasoning=client_reasoning,
                bridge_reasoning="count_tokens",
                session_id=session_id,
            )
            return JSONResponse({"input_tokens": estimate_anthropic_input_tokens(body)})

        @self.app.post("/v1/messages", response_model=None)
        async def messages(request: Request) -> StreamingResponse | JSONResponse:
            body = await request.json()
            session_id, session_source = _extract_session_id_with_source(request, body)
            if session_id:
                if "session_id" not in body:
                    body["session_id"] = session_id
                print(
                    f"{log_timestamp()} [session] source={session_source} id={session_id}",
                    file=sys.stderr,
                    flush=True,
                )

            if is_debug_enabled():
                thinking_blocks = []
                for m_idx, msg in enumerate(body.get("messages", [])):
                    content = msg.get("content")
                    if isinstance(content, list):
                        for _b_idx, block in enumerate(content):
                            if isinstance(block, dict) and block.get("type") in ("thinking", "redacted_thinking"):
                                sig = block.get("signature", "")
                                thinking_blocks.append({
                                    "msg_idx": m_idx,
                                    "role": msg.get("role"),
                                    "type": block.get("type"),
                                    "text_len": len(block.get("thinking", "")),
                                    "preview": block.get("thinking", "")[:60],
                                    "signature": (sig[:25] + "...") if len(sig) > 25 else sig,
                                    "sig_len": len(sig),
                                })
                if thinking_blocks:
                    print(
                        f"{log_timestamp()} >>> [PROBE Client -> Bridge] Incoming request has {len(thinking_blocks)} thinking block(s): {thinking_blocks}",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    has_tool_history = any(
                        isinstance(m.get("content"), list)
                        and any(isinstance(b, dict) and b.get("type") in ("tool_use", "tool_result") for b in m["content"])
                        for m in body.get("messages", [])
                    )
                    if has_tool_history:
                        print(
                            f"{log_timestamp()} >>> [PROBE Client -> Bridge] Incoming request has tool_use/tool_result, but NO thinking blocks in history!",
                            file=sys.stderr,
                            flush=True,
                        )

                assistant_shape = []
                for m_idx, msg in enumerate(body.get("messages", [])):
                    if msg.get("role") != "assistant":
                        continue
                    c = msg.get("content")
                    if isinstance(c, list):
                        types = [b.get("type") for b in c if isinstance(b, dict)]
                        has_or_rd = any(
                            isinstance(b, dict)
                            and b.get("type") == "thinking"
                            and str(b.get("signature", "")).startswith("or_rd:")
                            for b in c
                        )
                        assistant_shape.append({
                            "idx": m_idx,
                            "thinking": types.count("thinking"),
                            "redacted": types.count("redacted_thinking"),
                            "or_rd": has_or_rd,
                            "text": types.count("text"),
                            "tool_use": types.count("tool_use"),
                        })
                    else:
                        assistant_shape.append({"idx": m_idx, "str_len": len(c) if isinstance(c, str) else 0})
                if assistant_shape:
                    print(
                        f"{log_timestamp()} >>> [PROBE Client -> Bridge] Assistant history shape: {assistant_shape}",
                        file=sys.stderr,
                        flush=True,
                    )

                # Анализ входящих меток cache_control
                system_val = body.get("system")
                sys_cc = False
                if isinstance(system_val, list):
                    sys_cc = any(isinstance(b, dict) and "cache_control" in b for b in system_val)
                elif isinstance(system_val, dict) and "cache_control" in system_val:
                    sys_cc = True

                tools_val = body.get("tools") or []
                tools_cc = any(isinstance(t, dict) and "cache_control" in t for t in tools_val)

                msg_cc_indices = []
                for m_idx, msg in enumerate(body.get("messages", [])):
                    c = msg.get("content")
                    if isinstance(c, list):
                        if any(isinstance(b, dict) and "cache_control" in b for b in c):
                            msg_cc_indices.append((m_idx, msg.get("role")))
                    elif isinstance(msg, dict) and "cache_control" in msg:
                        msg_cc_indices.append((m_idx, msg.get("role")))

                print(
                    f"{log_timestamp()} >>> [PROBE Client -> Bridge] CacheControl incoming: "
                    f"system_cc={sys_cc}, tools_cc={tools_cc} (of {len(tools_val)}), "
                    f"msg_breakpoints={msg_cc_indices} (total msgs: {len(body.get('messages', []))})",
                    file=sys.stderr,
                    flush=True,
                )

                if session_id:
                    print(f"{log_timestamp()} [debug] session_id={session_id}", file=sys.stderr, flush=True)

            model = body.get("model", "")
            client_reasoning = extract_client_reasoning_summary(body)
            client_addr = (
                f"{request.client.host}:{request.client.port}"
                if request.client
                else ""
            )

            provider = self._get_provider(model)
            if provider is None:
                record_request_log(
                    client_addr=client_addr,
                    model=model,
                    client_reasoning=client_reasoning,
                    bridge_reasoning="none (unauthorized)",
                    session_id=session_id,
                )
                return JSONResponse(
                    status_code=401,
                    content={
                        "error": {
                            "type": "authentication_error",
                            "message": self._get_provider_error_message(model),
                        }
                    },
                )

            bridge_reasoning = (
                provider.get_reasoning_summary(body)
                if hasattr(provider, "get_reasoning_summary")
                else "none"
            )
            record_request_log(
                client_addr=client_addr,
                model=model,
                client_reasoning=client_reasoning,
                bridge_reasoning=bridge_reasoning,
                session_id=session_id,
            )

            stream = (
                provider.handle(body, request_headers=request.headers)
                if isinstance(provider, AnthropicProvider)
                else provider.handle(body)
            )

            if body.get("stream") is not True:
                message, error = await collect_anthropic_response(stream)
                if error:
                    err_obj = error.get("error", {})
                    err_type = (
                        err_obj.get("type", "api_error")
                        if isinstance(err_obj, dict)
                        else "api_error"
                    )
                    status_code = 502
                    if err_type == "rate_limit_error":
                        status_code = 429
                    elif err_type == "overloaded_error":
                        status_code = 529
                    elif err_type == "invalid_request_error":
                        status_code = 400
                    elif err_type == "authentication_error":
                        status_code = 401
                    return JSONResponse(status_code=status_code, content=error)
                if message is None:
                    return JSONResponse(
                        status_code=502,
                        content={
                            "type": "error",
                            "error": {
                                "type": "api_error",
                                "message": "Provider returned no message.",
                            },
                        },
                    )
                return JSONResponse(message)

            return StreamingResponse(
                stream,
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
            )

    def _get_provider(
        self, model: str
    ) -> (
        AnthropicProvider
        | CopilotProvider
        | OpenAIProvider
        | OpenRouterProvider
        | SubQProvider
        | None
    ):
        requested_provider = self._get_requested_provider(model)

        if requested_provider:
            requested_model = self._model_for_provider(model, requested_provider)
            return self._make_provider(requested_model, requested_provider)

        for provider_type in ("openrouter", "copilot", "openai"):
            provider_model = self._model_for_provider(model, provider_type)
            provider = self._make_provider(provider_model, provider_type)
            if provider:
                return provider

        return None

    def _get_provider_error_message(self, model: str) -> str:
        requested_provider = self._get_requested_provider(model)
        if requested_provider is None:
            return (
                "No provider configured. Set OPENROUTER_API_KEY, "
                "GITHUB_COPILOT_TOKEN, SUBQ_API_KEY, or configure OpenAI auth."
            )

        messages = {
            "openai": "OpenAI auth not configured. Run 'codex login' to use openai/* models.",
            "copilot": "GitHub Copilot token not configured. Set GITHUB_COPILOT_TOKEN to use copilot/* models.",
            "openrouter": "OpenRouter API key not configured. Set OPENROUTER_API_KEY to use openrouter/* models.",
            "subq": "SubQ API key not configured. Set SUBQ_API_KEY to use subq/* models.",
            "anthropic": (
                "Anthropic direct API key not configured. "
                "Set ANTHROPIC_API_KEY_CUSTOM_30d (or ANTHROPIC_DIRECT_API_KEY) "
                "to use anthropic/* models."
            ),
        }
        return messages[requested_provider]

    def _get_requested_provider(self, model: str) -> ProviderType | None:
        if model.startswith("openai/"):
            return "openai"
        if model.startswith("copilot/"):
            return "copilot"
        if model.startswith("openrouter/"):
            return "openrouter"
        if model.startswith("subq/") or model.startswith("subq-"):
            return "subq"
        if model.startswith("anthropic/"):
            return "anthropic"
        return None

    def _model_for_provider(self, model: str, provider_type: ProviderType) -> str:
        model_name = model.split("/", 1)[1] if "/" in model else model
        if provider_type == "openrouter":
            return f"openrouter/{model_name}"
        if provider_type == "copilot":
            return f"copilot/{model_name}"
        if provider_type == "subq":
            return f"subq/{model_name}"
        if provider_type == "anthropic":
            return f"anthropic/{model_name}"
        return f"openai/{model_name}"

    def _make_provider(
        self, model: str, provider_type: ProviderType
    ) -> (
        AnthropicProvider
        | CopilotProvider
        | OpenAIProvider
        | OpenRouterProvider
        | SubQProvider
        | None
    ):
        if provider_type == "openrouter" and self.config.openrouter_api_key:
            if model not in self._openrouter_clients:
                self._openrouter_clients[model] = OpenRouterProvider(
                    model,
                    self.config.openrouter_api_key,
                    cache_miss_tracker=self._cache_miss_tracker,
                    telemetry_tracker=self._telemetry_tracker,
                )
            return self._openrouter_clients[model]

        if provider_type == "copilot" and self.config.copilot_token:
            if model not in self._copilot_clients:
                self._copilot_clients[model] = CopilotProvider(
                    model, self.config.copilot_token
                )
            return self._copilot_clients[model]

        if provider_type == "subq" and self.config.subq_api_key:
            if model not in self._subq_clients:
                self._subq_clients[model] = SubQProvider(
                    model,
                    self.config.subq_api_key,
                    telemetry_tracker=self._telemetry_tracker,
                )
            return self._subq_clients[model]

        if provider_type == "anthropic" and self.config.anthropic_api_key:
            if model not in self._anthropic_clients:
                self._anthropic_clients[model] = AnthropicProvider(
                    model,
                    self.config.anthropic_api_key,
                    telemetry_tracker=self._telemetry_tracker,
                )
            return self._anthropic_clients[model]

        if provider_type == "openai" and auth_file_exists():
            if model not in self._openai_clients:
                self._openai_clients[model] = OpenAIProvider(model)
            return self._openai_clients[model]

        return None


def create_app(
    openrouter_api_key: str | None = None,
    copilot_token: str | None = None,
    subq_api_key: str | None = None,
    anthropic_api_key: str | None = None,
    *,
    cache_miss_debug: bool = True,
    cache_miss_dir: Path | str | None = None,
    cache_miss_threshold: float = DEFAULT_CACHE_MISS_THRESHOLD,
    cache_miss_max_files: int = DEFAULT_CACHE_MISS_MAX_FILES,
) -> FastAPI:
    config = ProxyConfig(
        openrouter_api_key=openrouter_api_key,
        copilot_token=copilot_token,
        subq_api_key=subq_api_key,
        anthropic_api_key=anthropic_api_key,
        cache_miss_debug=cache_miss_debug,
        cache_miss_dir=cache_miss_dir,
        cache_miss_threshold=cache_miss_threshold,
        cache_miss_max_files=cache_miss_max_files,
    )
    return AnthropicBridge(config).app
