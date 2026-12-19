import json
from typing import Any

DROP_KEYS = [
    "n",
    "presence_penalty",
    "frequency_penalty",
    "best_of",
    "logit_bias",
    "seed",
    "stream_options",
    "logprobs",
    "top_logprobs",
    "response_format",
    "service_tier",
    "parallel_tool_calls",
    "functions",
    "function_call",
    "developer",
    "strict",
    "reasoning_effort",
]


def remove_uri_format(schema: Any) -> Any:
    if not schema or not isinstance(schema, dict):
        return schema

    if schema.get("type") == "string" and schema.get("format") == "uri":
        schema = {k: v for k, v in schema.items() if k != "format"}

    result: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "properties" and isinstance(value, dict):
            result[key] = {k: remove_uri_format(v) for k, v in value.items()}
        elif key == "items":
            if isinstance(value, list):
                result[key] = remove_uri_format(value[0]) if value else {}
            elif isinstance(value, dict):
                result[key] = remove_uri_format(value)
            else:
                result[key] = {}
        elif key == "additionalProperties" and isinstance(value, dict):
            result[key] = remove_uri_format(value)
        elif key in ("anyOf", "allOf", "oneOf") and isinstance(value, list):
            result[key] = [remove_uri_format(item) for item in value]
        else:
            result[key] = (
                remove_uri_format(value) if isinstance(value, (dict, list)) else value
            )

    # Convert list of types (e.g. ["string", "null"]) to single type + nullable
    type_val = result.get("type")
    if isinstance(type_val, list):
        if "null" in type_val:
            result["nullable"] = True
        non_null = [t for t in type_val if t != "null"]
        result["type"] = non_null[0] if non_null else "string"

    # OpenAPI/Gemini compatibility: array must have items
    if result.get("type") == "array" and "items" not in result:
        result["items"] = {}

    # If items is present but type is not set, set type to array
    if "items" in result and "type" not in result:
        result["type"] = "array"

    # If properties is present but type is not set, set type to object
    if "properties" in result and "type" not in result:
        result["type"] = "object"

    return result


def extract_text_content(content: Any) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    if block.get("text"):
                        text_parts.append(block["text"])
                elif block.get("content"):
                    text_parts.append(extract_text_content(block["content"]))
                else:
                    text_parts.append(extract_text_content(block))
        return "\n".join(text_parts)

    if isinstance(content, dict):
        if content.get("text"):
            return str(content["text"])
        elif content.get("content"):
            return extract_text_content(content["content"])
        cleaned = {k: v for k, v in content.items() if k != "cache_control"}
        return json.dumps(cleaned, sort_keys=True)

    return json.dumps(content, sort_keys=True)


def sanitize_anthropic_request(req: dict[str, Any]) -> list[str]:
    dropped: list[str] = []

    if "stop" in req:
        stop = req.pop("stop")
        req["stop_sequences"] = stop if isinstance(stop, list) else [stop]

    if "user" in req:
        req["metadata"] = {**req.get("metadata", {}), "user_id": req.pop("user")}
        dropped.append("user")

    for key in DROP_KEYS:
        if key in req:
            dropped.append(key)
            del req[key]

    if req.get("max_tokens") is None:
        req["max_tokens"] = 4096

    return dropped


def _build_openai_tool_function(tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": tool["name"],
        "description": tool.get("description", ""),
        "parameters": remove_uri_format(tool.get("input_schema", {})),
    }


def build_tool_schema_index(
    tools: list[dict[str, Any]] | None,
) -> dict[str, dict[str, Any]]:
    if not tools:
        return {}

    index: dict[str, dict[str, Any]] = {}
    for tool in tools:
        if isinstance(tool, dict) and tool.get("name"):
            index[str(tool["name"])] = _build_openai_tool_function(tool)
    return index


def _format_inline_functions(fn_defs: list[dict[str, Any]]) -> str:
    lines = [
        json.dumps(fn, sort_keys=True, ensure_ascii=False)
        for fn in fn_defs
    ]
    return "<functions>\n" + "\n".join(lines) + "\n</functions>"


def _expand_tool_result_content(
    result_content: Any,
    tool_index: dict[str, dict[str, Any]],
) -> str:
    if isinstance(result_content, str):
        return result_content

    if isinstance(result_content, list) and tool_index:
        has_tool_ref = any(
            isinstance(item, dict) and item.get("type") == "tool_reference"
            for item in result_content
        )
        if has_tool_ref:
            resolved_fns: list[dict[str, Any]] = []
            other_parts: list[str] = []
            for item in result_content:
                if isinstance(item, dict) and item.get("type") == "tool_reference":
                    ref_name = item.get("tool_name") or item.get("name")
                    if isinstance(ref_name, str) and ref_name in tool_index:
                        resolved_fns.append(tool_index[ref_name])
                    else:
                        cleaned = {
                            k: v for k, v in item.items() if k != "cache_control"
                        }
                        other_parts.append(
                            json.dumps(cleaned, sort_keys=True, ensure_ascii=False)
                        )
                elif isinstance(item, dict) and item.get("type") == "text" and "text" in item:
                    text_val = str(item["text"])
                    if text_val:
                        other_parts.append(text_val)
                else:
                    other_parts.append(
                        json.dumps(item, sort_keys=True, ensure_ascii=False)
                    )
            if resolved_fns:
                parts = [*other_parts, _format_inline_functions(resolved_fns)]
                return "\n".join(parts)

    return json.dumps(result_content, sort_keys=True)


def _expand_tool_addition_block(
    item: dict[str, Any],
    tool_index: dict[str, dict[str, Any]],
) -> str | None:
    block_type = item.get("type")
    if block_type == "tool_reference":
        ref_name = item.get("tool_name") or item.get("name")
        if isinstance(ref_name, str) and ref_name in tool_index:
            return _format_inline_functions([tool_index[ref_name]])
        return None

    if block_type != "tool_addition":
        return None

    tool_spec = item.get("tool")
    if not isinstance(tool_spec, dict):
        return None

    spec_type = tool_spec.get("type")
    if spec_type == "tool_reference":
        ref_name = tool_spec.get("tool_name") or tool_spec.get("name")
        if isinstance(ref_name, str) and ref_name in tool_index:
            return _format_inline_functions([tool_index[ref_name]])
    elif spec_type == "tool_definition":
        definition = tool_spec.get("definition")
        if isinstance(definition, dict) and definition.get("name"):
            return _format_inline_functions([_build_openai_tool_function(definition)])

    return None


def convert_anthropic_tools_to_openai(
    tools: list[dict[str, Any]] | None,
    *,
    exclude_deferred: bool = False,
    keep_tool_names: set[str] | None = None,
) -> list[dict[str, Any]]:
    if not tools:
        return []

    should_filter_deferred = exclude_deferred and any(
        isinstance(t, dict) and not t.get("defer_loading") for t in tools
    )

    result: list[dict[str, Any]] = []
    for tool in tools:
        if (
            should_filter_deferred
            and tool.get("defer_loading")
            and (not keep_tool_names or tool.get("name") not in keep_tool_names)
        ):
            continue
        entry: dict[str, Any] = {
            "type": "function",
            "function": _build_openai_tool_function(tool),
        }
        if "cache_control" in tool:
            entry["cache_control"] = tool["cache_control"]
        result.append(entry)
    return result


def convert_anthropic_tool_choice_to_openai(
    tool_choice: dict[str, Any] | None,
) -> str | dict[str, Any] | None:
    if not tool_choice:
        return None

    choice_type = tool_choice.get("type")
    if choice_type == "none":
        return "none"
    elif choice_type == "any":
        return "required"
    elif choice_type == "auto":
        return "auto"
    elif choice_type == "tool" and tool_choice.get("name"):
        return {"type": "function", "function": {"name": tool_choice["name"]}}
    return "auto"


def _is_billing_header_text(text: str) -> bool:
    return text.lstrip().lower().startswith("x-anthropic-billing-header:")


def _strip_billing_header_from_str(text: str) -> str:
    if not _is_billing_header_text(text):
        return text
    lines = text.splitlines()
    while lines and _is_billing_header_text(lines[0]):
        lines.pop(0)
    return "\n".join(lines).lstrip("\n")


def normalize_system_message(
    system: str | list[dict[str, Any]] | None,
) -> str | None:
    if isinstance(system, list):
        parts: list[str] = []
        for item in system:
            text = item.get("text", "") if isinstance(item, dict) else str(item)
            cleaned = _strip_billing_header_from_str(text)
            if cleaned:
                parts.append(cleaned)
        return "\n\n".join(parts) if parts else None
    if isinstance(system, str):
        cleaned = _strip_billing_header_from_str(system)
        return cleaned or None
    return system


def convert_anthropic_messages_to_openai(
    messages: list[dict[str, Any]],
    system: str | list[dict[str, Any]] | None = None,
    *,
    tools: list[dict[str, Any]] | None = None,
    expand_tool_references: bool = False,
) -> list[dict[str, Any]]:
    openai_messages: list[dict[str, Any]] = []
    tool_index = build_tool_schema_index(tools) if expand_tool_references else {}

    if isinstance(system, list):
        filtered_system = [
            item
            for item in system
            if not _is_billing_header_text(
                item.get("text", "") if isinstance(item, dict) else str(item)
            )
        ]
        has_cache_control = any(
            isinstance(item, dict) and "cache_control" in item
            for item in filtered_system
        )
        if filtered_system and has_cache_control:
            system_blocks: list[dict[str, Any]] = []
            for item in filtered_system:
                block: dict[str, Any] = {
                    "type": "text",
                    "text": item.get("text", "") if isinstance(item, dict) else str(item),
                }
                if isinstance(item, dict) and "cache_control" in item:
                    block["cache_control"] = item["cache_control"]
                system_blocks.append(block)
            openai_messages.append({"role": "system", "content": system_blocks})
        elif filtered_system:
            system_text = normalize_system_message(filtered_system)
            if system_text:
                openai_messages.append({"role": "system", "content": system_text})
    elif isinstance(system, str) and system:
        cleaned_system = _strip_billing_header_from_str(system)
        if cleaned_system:
            openai_messages.append({"role": "system", "content": cleaned_system})

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")

        if role == "user":
            if isinstance(content, list):
                content_parts: list[dict[str, Any]] = []
                deferred_tool_images: list[dict[str, Any]] = []
                seen_tool_ids: set[str] = set()

                for block in content:
                    block_type = block.get("type")
                    if block_type == "text":
                        text_part: dict[str, Any] = {
                            "type": "text",
                            "text": block.get("text", ""),
                        }
                        if "cache_control" in block:
                            text_part["cache_control"] = block["cache_control"]
                        content_parts.append(text_part)
                    elif block_type == "image":
                        source = block.get("source", {})
                        img_part: dict[str, Any] = {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{source.get('media_type')};base64,{source.get('data')}"
                            },
                        }
                        if "cache_control" in block:
                            img_part["cache_control"] = block["cache_control"]
                        content_parts.append(img_part)
                    elif block_type == "tool_result":
                        tool_id = block.get("tool_use_id")
                        if tool_id and tool_id not in seen_tool_ids:
                            if content_parts:
                                openai_messages.append(
                                    {"role": "user", "content": list(content_parts)}
                                )
                                content_parts.clear()
                            seen_tool_ids.add(tool_id)
                            raw_result_content = block.get("content", "")
                            if isinstance(raw_result_content, list) and any(
                                isinstance(item, dict) and item.get("type") == "image"
                                for item in raw_result_content
                            ):
                                text_parts_tr: list[str] = []
                                for item in raw_result_content:
                                    if isinstance(item, dict) and item.get("type") == "image":
                                        source = item.get("source")
                                        if (
                                            isinstance(source, dict)
                                            and source.get("media_type")
                                            and source.get("data")
                                        ):
                                            deferred_tool_images.append(
                                                {
                                                    "type": "image_url",
                                                    "image_url": {
                                                        "url": f"data:{source['media_type']};base64,{source['data']}"
                                                    },
                                                }
                                            )
                                            text_parts_tr.append("[image]")
                                        else:
                                            text_parts_tr.append(
                                                json.dumps(item, sort_keys=True, ensure_ascii=False)
                                            )
                                    elif (
                                        isinstance(item, dict)
                                        and item.get("type") == "text"
                                        and "text" in item
                                    ):
                                        text_val = str(item["text"])
                                        if text_val:
                                            text_parts_tr.append(text_val)
                                    elif (
                                        expand_tool_references
                                        and isinstance(item, dict)
                                        and item.get("type") == "tool_reference"
                                    ):
                                        text_parts_tr.append(
                                            _expand_tool_result_content([item], tool_index)
                                        )
                                    else:
                                        text_parts_tr.append(
                                            json.dumps(item, sort_keys=True, ensure_ascii=False)
                                        )
                                result_content = "\n".join(text_parts_tr)
                            elif expand_tool_references:
                                result_content = _expand_tool_result_content(
                                    raw_result_content, tool_index
                                )
                            elif isinstance(raw_result_content, str):
                                result_content = raw_result_content
                            else:
                                result_content = json.dumps(
                                    raw_result_content, sort_keys=True
                                )
                            tool_msg: dict[str, Any] = {
                                "role": "tool",
                                "content": result_content,
                                "tool_call_id": tool_id,
                            }
                            if "cache_control" in block:
                                tool_msg["cache_control"] = block["cache_control"]
                            openai_messages.append(tool_msg)

                if deferred_tool_images:
                    content_parts.extend(deferred_tool_images)
                if content_parts:
                    openai_messages.append({"role": "user", "content": content_parts})
            else:
                openai_messages.append({"role": "user", "content": content})

        elif role == "assistant":
            if isinstance(content, list):
                text_parts: list[str] = []
                thinking_parts: list[str] = []
                reasoning_details_list: list[dict[str, Any]] = []
                tool_calls: list[dict[str, Any]] = []
                seen_ids: set[str] = set()
                has_cache_control = any(
                    isinstance(b, dict) and "cache_control" in b for b in content
                )

                for block in content:
                    block_type = block.get("type")
                    if block_type == "text":
                        text_parts.append(block.get("text", ""))
                    elif block_type == "thinking":
                        t_text = block.get("thinking", "")
                        if t_text:
                            thinking_parts.append(t_text)
                        sig = block.get("signature", "")
                        if sig and sig.startswith("or_rd:"):
                            try:
                                import base64

                                raw_json = base64.b64decode(sig[6:]).decode("utf-8")
                                parsed_rd = json.loads(raw_json)
                                if isinstance(parsed_rd, list):
                                    reasoning_details_list.extend(parsed_rd)
                            except Exception:
                                pass
                        elif sig:
                            reasoning_details_list.append({
                                "type": "reasoning.text",
                                "text": t_text,
                                "signature": sig,
                            })
                    elif block_type == "redacted_thinking":
                        data = block.get("data", "")
                        if data and data.startswith("or_rd:"):
                            try:
                                import base64

                                raw_json = base64.b64decode(data[6:]).decode("utf-8")
                                parsed_rd = json.loads(raw_json)
                                if isinstance(parsed_rd, list):
                                    reasoning_details_list.extend(parsed_rd)
                            except Exception:
                                reasoning_details_list.append({
                                    "type": "reasoning.encrypted",
                                    "data": data,
                                })
                        elif data:
                            reasoning_details_list.append({
                                "type": "reasoning.encrypted",
                                "data": data,
                            })
                    elif block_type == "tool_use":
                        block_id = block.get("id")
                        if block_id and block_id not in seen_ids:
                            seen_ids.add(block_id)
                            tc_entry: dict[str, Any] = {
                                "id": block_id,
                                "type": "function",
                                "function": {
                                    "name": block.get("name"),
                                    "arguments": json.dumps(block.get("input", {}), sort_keys=True),
                                },
                            }
                            if "cache_control" in block:
                                tc_entry["cache_control"] = block["cache_control"]
                            tool_calls.append(tc_entry)

                assistant_msg: dict[str, Any] = {"role": "assistant"}

                if thinking_parts:
                    full_thinking = "\n".join(thinking_parts)
                    assistant_msg["reasoning"] = full_thinking
                    assistant_msg["reasoning_content"] = full_thinking

                if reasoning_details_list:
                    assistant_msg["reasoning_details"] = reasoning_details_list
                elif thinking_parts:
                    assistant_msg["reasoning_details"] = [
                        {"type": "reasoning.text", "text": "\n".join(thinking_parts)}
                    ]

                if has_cache_control and text_parts:
                    assistant_blocks: list[dict[str, Any]] = []
                    for block in content:
                        if block.get("type") == "text":
                            t_part: dict[str, Any] = {
                                "type": "text",
                                "text": block.get("text", ""),
                            }
                            if "cache_control" in block:
                                t_part["cache_control"] = block["cache_control"]
                            assistant_blocks.append(t_part)
                    assistant_msg["content"] = assistant_blocks
                elif text_parts:
                    assistant_msg["content"] = " ".join(text_parts)
                elif tool_calls or thinking_parts or reasoning_details_list:
                    assistant_msg["content"] = None
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls

                if (
                    assistant_msg.get("content") is not None
                    or assistant_msg.get("tool_calls")
                    or assistant_msg.get("reasoning")
                    or assistant_msg.get("reasoning_details")
                ):
                    openai_messages.append(assistant_msg)
            else:
                openai_messages.append({"role": "assistant", "content": content})

        elif role == "system":
            sys_blocks: list[dict[str, Any]] = []
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        expanded_text = (
                            _expand_tool_addition_block(item, tool_index)
                            if expand_tool_references
                            else None
                        )
                        s_block: dict[str, Any] = {
                            "type": "text",
                            "text": expanded_text
                            if expanded_text is not None
                            else item.get("text", "")
                            if item.get("type") == "text"
                            else extract_text_content(item),
                        }
                        if "cache_control" in item:
                            s_block["cache_control"] = item["cache_control"]
                        sys_blocks.append(s_block)
                    else:
                        sys_blocks.append({"type": "text", "text": str(item)})
            else:
                text_val = extract_text_content(content)
                if text_val:
                    sys_blocks.append({"type": "text", "text": text_val})

            if (
                "cache_control" in msg
                and sys_blocks
                and "cache_control" not in sys_blocks[-1]
            ):
                sys_blocks[-1]["cache_control"] = msg["cache_control"]

            has_non_system_before = any(
                m.get("role") != "system" for m in openai_messages
            )
            if not has_non_system_before:
                sys_msg: dict[str, Any] = {"role": "system"}
                if isinstance(content, list):
                    sys_msg["content"] = sys_blocks
                else:
                    sys_msg["content"] = extract_text_content(content)
                if "cache_control" in msg:
                    sys_msg["cache_control"] = msg["cache_control"]
                openai_messages.append(sys_msg)
            elif sys_blocks:
                # Mid-conversation `role="system"` messages (e.g. Claude Code's
                # `# Environment`, `PostToolBatch`/`UserPromptSubmit` hook context,
                # `tool_addition`) get hoisted into the leading system prompt by
                # DeepSeek/Gemini/OpenRouter, shifting and invalidating 100% of
                # the conversation KV cache and breaking chronological order.
                # Demote them in-place to `role="user"`, merging into an immediately
                # preceding `user` message to stay compatible with models that
                # forbid consecutive `user` turns (e.g. DeepSeek reasoner).
                if openai_messages and openai_messages[-1].get("role") == "user":
                    prev_content = openai_messages[-1].get("content")
                    if isinstance(prev_content, list):
                        prev_content.extend(sys_blocks)
                    elif isinstance(prev_content, str):
                        openai_messages[-1]["content"] = [
                            {"type": "text", "text": prev_content},
                            *sys_blocks,
                        ]
                    else:
                        openai_messages[-1]["content"] = sys_blocks
                else:
                    openai_messages.append({"role": "user", "content": sys_blocks})

    return openai_messages
