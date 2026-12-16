# AGENTS.md

This file provides guidance to Codex (Codex.ai/code) when working with code in this repository.

## Project Overview

anthropic-bridge is a proxy server that translates Anthropic Messages API requests into OpenRouter API format, enabling use of various LLM providers (Gemini, OpenAI, Grok, DeepSeek, Qwen, MiniMax) through an Anthropic-compatible interface.

## Commands

```bash
# Install dependencies
pip install -e ".[test,dev]"

# Run server (requires OPENROUTER_API_KEY env var)
OPENROUTER_API_KEY=your_key anthropic-bridge --port 8080 --host 127.0.0.1

# Lint
ruff check anthropic_bridge/ tests/

# Type check
mypy anthropic_bridge/

# Run deterministic tests
pytest tests/ -v

# Run live upstream tests
ANTHROPIC_BRIDGE_LIVE_TESTS=1 OPENROUTER_API_KEY=your_key pytest tests/test_integration.py -v
```

## Architecture

**Request Flow**: Anthropic API request → `server.py` → provider client → upstream API → Anthropic JSON or SSE response

**Core Components**:
- `server.py` - FastAPI app exposing `/v1/messages`, `/v1/messages/count_tokens`, `/hooks/telemetry`, and `/v1/telemetry/{session_id}`, with strict provider-prefix routing and non-stream aggregation
- `transform.py` - Converts Anthropic messages/tools/tool_choice into upstream request shapes (including demoting mid-conversation `role="system"` messages to `role="user"` to preserve prompt caching and chronological order)
- `protocol.py` - Parses Anthropic-style SSE, aggregates non-stream responses, and estimates approximate token counts
- `telemetry.py` - Thread-safe in-memory per-session/per-stream telemetry tracker (`SessionTelemetryTracker`) powering Claude Code HTTP hooks (`PostToolBatch`, `UserPromptSubmit`, `PostToolUse`, `PostToolUseFailure`, `SessionStart`)

**Provider System** (`providers/`):
- `openrouter/client.py` - OpenRouter chat-completions streaming adapter
- `openai/client.py` - OpenAI Responses API adapter via Codex auth
- `copilot/client.py` - GitHub Copilot adapter for Responses API and chat-completions style models
- `anthropic/client.py` - Direct Anthropic Messages API passthrough adapter (`anthropic/*` strict prefix only, forwarding `anthropic-beta` / `anthropic-version`, SSE passthrough, and telemetry)
- `openrouter/registry.py` - Selects provider-specific request/response tweaks based on model ID
- Provider implementations (Grok, Gemini, OpenAI, etc.) handle model-specific quirks like XML tool call parsing or reasoning options

**Caching & Reasoning Continuity**:
- **Prompt Caching**: `transform.py` preserves `cache_control` breakpoints across `system`, `messages`, and `tools`. For Claude models on OpenRouter, 5-minute ephemeral caching (`cache_control: {"type": "ephemeral"}`) is enabled by default to trigger upstream prompt caching. Can be extended via `ANTHROPIC_CACHE_TTL=1h`. Mid-conversation `role="system"` messages emitted by Claude Code 2.1+ (`# Environment`, `PostToolBatch`/`UserPromptSubmit` hook `additionalContext`, `tool_addition`) are demoted in-place to `role="user"` (normalized to `list[{"type": "text", ...}]` and merged into an immediately preceding `user` message to stay compatible with models forbidding consecutive `user` turns such as DeepSeek reasoner). Keeping only leading `role="system"` prevents DeepSeek/Gemini/OpenRouter from hoisting mid-conversation `system` injections into the top system prompt (which otherwise busts 100% of conversation history cache on every new injection and breaks chronological order).
- **Session Telemetry HTTP Hook (`/hooks/telemetry`)**: `SessionTelemetryTracker` (`telemetry.py`) records per-turn OpenRouter usage (`turn`, `ctx`, `cache %`, `avg %`, `write`, `MISS` + `prev %`, upstream provider switches, per-turn/stream/session USD cost including BYOK, `elapsed`/`idle`, wall-clock time, `actual_model @ actual_provider`) synchronously before `emitter.finish()`. Indexed by both `(session_id, context_stream)` and emitted `tool_use_id` so parallel subagents sharing a `session_id` stay isolated, while `singleturn` helper calls (auto-mode verifiers, title generators) still roll up into `session_total_cost` without overwriting conversation turn metrics. `POST /hooks/telemetry` returns fail-open `{}` or `hookSpecificOutput.additionalContext` for Claude Code native `"type": "http"` hooks (`PostToolBatch`, `UserPromptSubmit`, etc.) with per-turn deduplication; `GET /v1/telemetry/{session_id}` returns the latest turn JSON snapshot.
- **Reasoning Preservation (Preserved Thinking)**: Chain of Thought traces are preserved across agent tool steps and user turns. Outgoing reasoning is encoded into the Anthropic `thinking` block's `signature` (`or_rd:...`) and reconstructed on subsequent steps. `ReasoningCache` (`cache.py`) acts as a fallback keyed by `tool_call_id`.
- **Debugging & Probe Logs**: Setting `ANTHROPIC_BRIDGE_DEBUG=1` enables granular `[PROBE ...]` logs showing thinking blocks, `cache_control` breakpoints, and reasoning details traveling between Client, Bridge, and OpenRouter. Each bridge startup in debug mode also tees all stdout/stderr/uvicorn logs to a fresh per-session file `/tmp/anthropic-bridge-debug-<YYYYmmdd-HHMMSS>-pid<pid>.log` and updates `/tmp/anthropic-bridge-debug-latest.log` (override directory via `ANTHROPIC_BRIDGE_DEBUG_DIR`). All server and provider logs are timestamped at the beginning of each line (`YYYY-MM-DD HH:MM:SS`).
- **OpenRouter Cache-Miss Debug Dumps (Enabled by Default)**: `OpenRouterCacheMissTracker` (`cache_debug.py`) keeps the previous OpenRouter request per `(session_id, model, context_stream)` in memory (bounded LRU, zero disk writes on cache hits) and writes a single JSON dump to `/tmp/anthropic-bridge-cache-misses/<session_id>/<model>/<context_stream>/` whenever a follow-up request has `< 20%` cache hit rate. Context streams automatically isolate concurrent roles sharing the same `(session_id, model)` slug: multi-turn/tool conversations (main agent, `Explore`, `general-purpose` subagents) anchor on `conv_<first_user_hash>`, while single-turn tool-less calls (bash auto-mode verifier, helpers) group under `singleturn_<system_hash>`, so interleaving subagents or verifiers never triggers false misses or clobbers the main conversation's baseline. Each dump contains `previous_request`, `current_request` (full OpenRouter payload including `tools`, `messages`, `reasoning`, `cache_control`), usage/provider metadata, `context_preview`, and an automatic `diff_summary` to separate client/bridge prefix mutations from upstream provider misses/routing changes. Retains up to 10 most recent dumps per context folder and updates `/tmp/anthropic-bridge-cache-misses/latest.json`. Disable with `--no-cache-miss-debug` (customize with `--cache-miss-threshold`, `--cache-miss-max-files`, `--cache-miss-dir`).

## Gemini 4+ Caching & Reasoning Rules (Reference)

Priority target for Google models is Gemini 4+ (`gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-carbon`, `gemini-4-argon`, and future element models) via OpenRouter:

- **Implicit Caching Only (95% discount) & Jan 12, 2027 Update**: Gemini 4+ supports implicit/automatic caching only (no explicit `cachedContents` objects, no storage fees). Minimum input floor is **4,096 tokens**; shorter prompts always report `0%` cached. Until January 12, 2027, cache writes are free (best-effort up to 24h RAM / 12h encrypted SSD). Starting **January 12, 2027** (announced Dec 11, 2026), Gemini 4 cache writes remain automatic by default, gain a predictable default minimum **5-minute TTL** for the 95% read discount (`0.05x`), and incur a **1.25x** write rate (with per-request opt-out `cache_control: {"mode": "off"}` / `cacheControl: {"mode": "OFF"}` on direct Gemini APIs; no request changes needed to keep caching active).
- **Retention & ZDR**: Best-effort TTL up to 24h in RAM and up to 12h in encrypted durable SSD storage (same 95% discount). ZDR disables durable SSD caching (RAM-only). Keep-alive requests do not guarantee retention.
- **Trailing 2,050-Token Window**: Every Gemini 4 request recomputes at least the trailing **2,050 tokens** at standard input rates. If a follow-up turn adds `< 2,050` tokens (thoughts + output + tool call/result + new user message), cache lookup snaps back by 2,050 tokens into the prior turn. Partial hit rates on short chat follow-ups are expected, not a prefix regression.
- **Fixed Prompt-Prefix Order (first token diff breaks everything below)**:
  1. `thinking_level` (serialized **first** — changing `reasoning.effort` mid-session invalidates **100%** of the cache), structured output JSON mode toggle, built-in server tools (`google_search`, `code_execution`, `url_context`).
  2. `tools` (**serialized BEFORE `system_instruction`**): built-in tools -> deferred tools (sorted by `name`) -> custom functions (in array order) -> MCP tools. Adding, removing, or reordering any non-deferred tool busts both `system_instruction` and all conversation history.
  3. `system_instruction` (single immutable field; keep completely static — no timestamps, UUIDs, or session IDs).
  4. Conversation history (oldest first, including thoughts/signatures/tool calls/results) -> injected `response_format` JSON schema -> grounding context -> latest user message (put volatile metadata here).
- **Reasoning Mapping on OpenRouter**: Use `reasoning.effort` (`low`, `medium`, `high`, `xhigh` where supported; never `minimal` on Gemini 4+, never `reasoning.max_tokens`, never top-level `thinking_level`). Keep `reasoning.effort` constant within a session to preserve Step 1 cache hits.
- **OpenRouter Sticky Routing & Signatures**: Always forward `session_id` / `x-session-id` so OpenRouter pins a session to one upstream (`Google` Vertex AI vs `Google AI Studio`; caches are project-isolated), and always round-trip `reasoning_details` (`or_rd:...`) byte-for-byte on assistant turns (including `reasoning.summary` merging and `ReasoningCache` fallback for both tool turns and text-only turns on `--resume`).
- **OpenRouter `cache_control` & `ToolSearch` (`defer_loading`) Behavior (Live-Verified)**:
  - On Gemini 4 via OpenRouter, `cache_control: {"type": "ephemeral"}` incurs `0` `cache_write_tokens` and uses the same 95% implicit cache as requests without `cache_control`.
  - **Inline Deferred Tool Resolution (Cache-Preserving `ToolSearch`)**: On OpenRouter Chat Completions for non-OpenAI models (DeepSeek, Gemini 4+, Anthropic, Qwen, MiniMax, Grok, etc.), the bridge excludes `defer_loading: true` tools (including `DeferredToolPlaceholder` and dynamically discovered `ToolSearch` schemas) from top-level `tools[]` and expands `tool_reference` blocks inside `tool_result` (and `tool_addition` blocks in mid-conversation `role="system"` messages) inline as `<functions>\n{...}\n</functions>` at the tail of conversation history. This keeps top-level `tools[]` byte-for-byte immutable across `ToolSearch` calls and deferred MCP tool reorderings, preserving ~96–100% KV cache on DeepSeek and full prefix caching (minus the trailing 2,050-token window) on Gemini 4+. OpenAI Chat Completions models (`openai/*`, `gpt-*`, `o1/o3/o4`) and SubQ (`SubQProvider`, live-verified on `subq-savant-1.4`) keep deferred tools in `tools[]` by default because they cannot reliably invoke undeclared tools alongside Claude Code's core toolset. Override via `ANTHROPIC_BRIDGE_INLINE_DEFERRED_TOOLS=0|1`.
  - Do **not** forward `defer_loading: true` blindly in `convert_anthropic_tools_to_openai` for Chat Completions: OpenRouter withholds `function.defer_loading: true` tools from Gemini 4 while Chat Completions cannot resolve Anthropic `tool_reference` blocks upstream.

## Autonomous Debugging via Claude Code

Agents can reproduce and verify Claude Code client behavior, caching, subagents, and auto-mode verifiers without manual user clicks:

1. **Isolate sandbox & server**:
   - Use a temporary workspace (e.g., `/tmp/cc_sandbox`) with a dummy `CLAUDE.md` marker and test file; remove all `/tmp` artifacts when done.
   - If running your own mock or test bridge instance, bind an unused port (e.g., `18085`), manage its lifecycle in a `try/finally` block, and verify with `ps` that no stray process remains. Do not kill or spam the user's running bridge unless asked.
   - If live upstream calls are needed and `OPENROUTER_API_KEY` is not in the shell environment (do not read secret files like `~/.envrc.private`), either test protocol/transform behavior with a local mock responder or ask the user to start/restart their debug bridge and read `/tmp/anthropic-bridge-debug-latest.log`.
   - **Native Anthropic Reference (`anthropic/*` Ground-Truth Baseline)**: The user keeps `ANTHROPIC_API_KEY=""` for normal Claude Code -> bridge routing, and may have an optional, temporary (~30-day) direct Anthropic API key exported as `ANTHROPIC_API_KEY_CUSTOM_30d` (fallback alias `ANTHROPIC_DIRECT_API_KEY`). When set in the bridge process environment, explicit `anthropic/<claude-model>` requests (e.g. `anthropic/claude-sonnet-4-6`) pass straight through `AnthropicProvider` to `api.anthropic.com` with full `[PROBE ...]` logs and `/hooks/telemetry` tracking. Because `anthropic/*` is strict-prefix-only and excluded from the unprefixed fallback chain, normal unprefixed models will not accidentally spend this quota. Do not inspect `.envrc.private` directly and do not require `ANTHROPIC_API_KEY_CUSTOM_30d` in CI/unit tests.

2. **Drive `claude` headlessly (`-p`)**:
   - Basic tool-loop + multi-turn resume:
     `ANTHROPIC_BASE_URL=http://127.0.0.1:<port> ANTHROPIC_API_KEY=dummy claude -p --model <model> --output-format json --permission-mode bypassPermissions --setting-sources project "<prompt>"`
     Extract `session_id` from JSON output and pass `--resume <session_id>` for cross-turn verification.
   - Subagent & Auto-Mode verifier testing:
     Set `CLAUDE_CODE_SUBAGENT_MODEL`, `CLAUDE_CODE_AUTO_MODE_MODEL`, and `ANTHROPIC_DEFAULT_HAIKU_MODEL` in the subprocess env, use `--permission-mode auto`, and prompt a mutating `Bash` command (read-only commands like `ls` fast-path past the classifier) or an `Agent` call (`Explore` vs `general-purpose`).

3. **Verify in debug logs**:
   - Check `/tmp/anthropic-bridge-debug-latest.log` for `[PROBE Client -> Bridge]`, `[PROBE ReasoningCache -> OpenRouter]`, `[PROBE Bridge -> OpenRouter]`, `[PROBE OpenRouter -> Bridge]`, and the final `in ... | cached ... | out ... | reason ...` summary line.
   - Note that Claude Code's built-in `Explore` subagent intentionally omits `CLAUDE.md` and full system instructions, whereas `general-purpose` includes `CLAUDE.md`. Also note that Auto-Mode classifier calls are single-turn (`[user, user]` without an `assistant` turn), so models whose upstream KV cache requires multi-turn `assistant` history (e.g., `tencent/hy4-flash`) will report `0%` cache hits in `CLAUDE_CODE_AUTO_MODE_MODEL`.
