import argparse
import os

import uvicorn

from .cache_debug import (
    DEFAULT_CACHE_MISS_MAX_FILES,
    DEFAULT_CACHE_MISS_THRESHOLD,
    resolve_cache_miss_dir,
)
from .logging import setup_access_logging, setup_debug_log_file
from .server import create_app


def _parse_threshold_pct(cli_value: float | None) -> float:
    raw = cli_value
    if raw is None:
        env_val = os.environ.get("ANTHROPIC_BRIDGE_CACHE_MISS_THRESHOLD", "").strip()
        if env_val:
            try:
                raw = float(env_val)
            except ValueError:
                raw = DEFAULT_CACHE_MISS_THRESHOLD * 100.0
        else:
            raw = DEFAULT_CACHE_MISS_THRESHOLD * 100.0
    clamped = max(0.0, min(100.0, raw))
    return clamped / 100.0


def _parse_max_files(cli_value: int | None) -> int:
    raw = cli_value
    if raw is None:
        env_val = os.environ.get("ANTHROPIC_BRIDGE_CACHE_MISS_MAX_FILES", "").strip()
        if env_val:
            try:
                raw = int(env_val)
            except ValueError:
                raw = DEFAULT_CACHE_MISS_MAX_FILES
        else:
            raw = DEFAULT_CACHE_MISS_MAX_FILES
    return max(1, raw)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Anthropic Bridge Server")
    parser.add_argument("--port", type=int, default=8080, help="Port to run on")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind to")
    parser.add_argument(
        "--no-cache-miss-debug",
        action="store_true",
        help="Disable OpenRouter cache-miss request dumping (enabled by default)",
    )
    parser.add_argument(
        "--cache-miss-threshold",
        type=float,
        default=None,
        help="Cache hit percentage threshold below which OpenRouter cache-miss dumps are saved (default: 20)",
    )
    parser.add_argument(
        "--cache-miss-max-files",
        type=int,
        default=None,
        help="Max cache-miss dump files retained per session/model folder (default: 10)",
    )
    parser.add_argument(
        "--cache-miss-dir",
        default=None,
        help="Base directory for OpenRouter cache-miss dumps (default: /tmp/anthropic-bridge-cache-misses)",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    copilot_token = os.environ.get("GITHUB_COPILOT_TOKEN", "")
    subq_api_key = os.environ.get("SUBQ_API_KEY", "")
    anthropic_api_key = (
        os.environ.get("ANTHROPIC_API_KEY_CUSTOM_30d", "")
        or os.environ.get("ANTHROPIC_DIRECT_API_KEY", "")
    )

    cache_miss_enabled = not args.no_cache_miss_debug
    cache_miss_threshold = _parse_threshold_pct(args.cache_miss_threshold)
    cache_miss_max_files = _parse_max_files(args.cache_miss_max_files)
    cache_miss_dir = resolve_cache_miss_dir(args.cache_miss_dir)

    debug_log_path = setup_debug_log_file()
    log_config = setup_access_logging()

    app = create_app(
        openrouter_api_key=api_key or None,
        copilot_token=copilot_token or None,
        subq_api_key=subq_api_key or None,
        anthropic_api_key=anthropic_api_key or None,
        cache_miss_debug=cache_miss_enabled,
        cache_miss_dir=cache_miss_dir,
        cache_miss_threshold=cache_miss_threshold,
        cache_miss_max_files=cache_miss_max_files,
    )

    print(f"Starting Anthropic Bridge on {args.host}:{args.port}")
    print(f"  Telemetry hook: http://{args.host}:{args.port}/hooks/telemetry")
    if debug_log_path:
        print(f"  Debug log: {debug_log_path} (latest: {debug_log_path.parent / 'anthropic-bridge-debug-latest.log'})")
    if cache_miss_enabled:
        print(
            f"  OpenRouter cache-miss debug: enabled "
            f"(<{cache_miss_threshold:.0%} hit, max {cache_miss_max_files} files/model -> {cache_miss_dir})"
        )
    else:
        print("  OpenRouter cache-miss debug: disabled (--no-cache-miss-debug)")
    print("  OpenAI: openai/* models")
    if copilot_token:
        print("  Copilot: copilot/* models")
    else:
        print("  Copilot: disabled (set GITHUB_COPILOT_TOKEN)")
    if api_key:
        print("  OpenRouter: openrouter/* models")
    else:
        print("  OpenRouter: disabled (set OPENROUTER_API_KEY)")
    if subq_api_key:
        print("  SubQ: subq/* (and subq-*) models")
    else:
        print("  SubQ: disabled (set SUBQ_API_KEY)")
    if anthropic_api_key:
        print("  Anthropic Direct: anthropic/* models")
    else:
        print(
            "  Anthropic Direct: disabled "
            "(set ANTHROPIC_API_KEY_CUSTOM_30d or ANTHROPIC_DIRECT_API_KEY)"
        )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info", log_config=log_config)


if __name__ == "__main__":
    main()
