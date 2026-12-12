from anthropic_bridge.transform import (
    convert_anthropic_tools_to_openai,
    remove_uri_format,
)


def test_remove_uri_format():
    schema = {
        "type": "string",
        "format": "uri",
    }
    cleaned = remove_uri_format(schema)
    assert cleaned == {"type": "string"}


def test_array_without_items_gets_items():
    schema = {
        "type": "object",
        "properties": {
            "tags": {
                "type": "array",
            }
        },
    }
    cleaned = remove_uri_format(schema)
    assert cleaned["properties"]["tags"]["items"] == {}


def test_nested_array_without_items_gets_items():
    schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "object",
                "properties": {
                    "where": {
                        "type": "array",
                        "items": {
                            "type": "array",
                        },
                    }
                },
            }
        },
    }
    cleaned = remove_uri_format(schema)
    where = cleaned["properties"]["query"]["properties"]["where"]
    assert where["type"] == "array"
    assert "items" in where
    assert where["items"]["type"] == "array"
    assert where["items"]["items"] == {}


def test_tuple_array_items_converted_to_single_schema():
    schema = {
        "type": "array",
        "items": [{"type": "string"}, {"type": "integer"}],
    }
    cleaned = remove_uri_format(schema)
    assert cleaned["items"] == {"type": "string"}


def test_list_type_with_null_converted_to_nullable():
    schema = {
        "type": ["string", "null"],
    }
    cleaned = remove_uri_format(schema)
    assert cleaned["type"] == "string"
    assert cleaned["nullable"] is True


def test_convert_anthropic_tools_to_openai_sanitizes_tools():
    tools = [
        {
            "name": "search",
            "description": "search tool",
            "input_schema": {
                "type": "object",
                "properties": {
                    "filters": {
                        "type": "array",
                    }
                },
            },
        }
    ]
    openai_tools = convert_anthropic_tools_to_openai(tools)
    assert len(openai_tools) == 1
    params = openai_tools[0]["function"]["parameters"]
    assert params["properties"]["filters"]["items"] == {}


def test_convert_anthropic_tools_preserves_cache_control():
    tools = [
        {
            "name": "lookup",
            "description": "lookup tool",
            "input_schema": {"type": "object", "properties": {}},
            "cache_control": {"type": "ephemeral"},
        }
    ]
    openai_tools = convert_anthropic_tools_to_openai(tools)
    assert openai_tools[0]["cache_control"] == {"type": "ephemeral"}


def test_convert_anthropic_messages_preserves_cache_control_on_system_and_blocks():
    from anthropic_bridge.transform import convert_anthropic_messages_to_openai

    system = [
        {"type": "text", "text": "Stable instructions", "cache_control": {"type": "ephemeral"}}
    ]
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Code context...",
                    "cache_control": {"type": "ephemeral"},
                },
                {"type": "text", "text": "What is this?"},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {
                    "type": "text",
                    "text": "Here is the response",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tool_123",
                    "content": "output",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]

    converted = convert_anthropic_messages_to_openai(messages, system=system)

    # System message converted as structured list with cache_control
    assert converted[0]["role"] == "system"
    assert converted[0]["content"] == [
        {"type": "text", "text": "Stable instructions", "cache_control": {"type": "ephemeral"}}
    ]

    # User content blocks preserve cache_control
    assert converted[1]["role"] == "user"
    assert converted[1]["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in converted[1]["content"][1]

    # Assistant content block preserves cache_control
    assert converted[2]["role"] == "assistant"
    assert converted[2]["content"][0]["cache_control"] == {"type": "ephemeral"}

    # Tool message preserves cache_control
    assert converted[3]["role"] == "tool"
    assert converted[3]["cache_control"] == {"type": "ephemeral"}


def test_convert_anthropic_messages_preserves_thinking_and_signature():
    import base64
    import json

    from anthropic_bridge.transform import convert_anthropic_messages_to_openai

    rd_data = [{"type": "reasoning.encrypted", "data": "secret_blob"}]
    packed_sig = f"or_rd:{base64.b64encode(json.dumps(rd_data).encode()).decode()}"

    messages = [
        {"role": "user", "content": "Run tool"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "I need to call the tool to get info.",
                    "signature": packed_sig,
                },
                {
                    "type": "tool_use",
                    "id": "call_abc",
                    "name": "lookup",
                    "input": {"q": "test"},
                },
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "call_abc", "content": "result"}
            ],
        },
    ]

    converted = convert_anthropic_messages_to_openai(messages)
    assert len(converted) == 3

    asst_msg = converted[1]
    assert asst_msg["role"] == "assistant"
    assert asst_msg["reasoning"] == "I need to call the tool to get info."
    assert asst_msg["reasoning_content"] == "I need to call the tool to get info."
    assert asst_msg["reasoning_details"] == rd_data
    assert len(asst_msg["tool_calls"]) == 1
    assert asst_msg["tool_calls"][0]["id"] == "call_abc"


def test_convert_anthropic_messages_plain_thinking_without_signature():
    from anthropic_bridge.transform import convert_anthropic_messages_to_openai

    messages = [
        {"role": "user", "content": "Help me think"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "Step-by-step thinking for Kimi/DeepSeek",
                    "signature": "",
                },
                {"type": "text", "text": "Here is the answer."},
            ],
        },
    ]

    converted = convert_anthropic_messages_to_openai(messages)
    asst_msg = converted[1]
    assert asst_msg["role"] == "assistant"
    assert asst_msg["reasoning"] == "Step-by-step thinking for Kimi/DeepSeek"
    assert asst_msg["reasoning_details"] == [
        {"type": "reasoning.text", "text": "Step-by-step thinking for Kimi/DeepSeek"}
    ]
    assert asst_msg["content"] == "Here is the answer."


def test_convert_anthropic_messages_redacted_thinking_or_rd():
    import base64
    import json

    from anthropic_bridge.transform import convert_anthropic_messages_to_openai

    encrypted = [
        {
            "type": "reasoning.encrypted",
            "data": "ENC_BLOB",
            "format": "google-gemini-v1",
            "index": 0,
        }
    ]
    packed = f"or_rd:{base64.b64encode(json.dumps(encrypted).encode()).decode()}"

    messages = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "content": [{"type": "redacted_thinking", "data": packed}],
        },
    ]

    converted = convert_anthropic_messages_to_openai(messages)
    assert len(converted) == 2
    assert converted[1]["role"] == "assistant"
    assert converted[1]["content"] is None
    assert converted[1]["reasoning_details"] == encrypted


def test_convert_anthropic_messages_preserves_cache_control_on_in_conversation_system():
    from anthropic_bridge.transform import convert_anthropic_messages_to_openai

    messages = [
        {"role": "user", "content": "Hello"},
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "# Environment\nCWD: /tmp",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]

    converted = convert_anthropic_messages_to_openai(messages)
    # In-conversation system right after user is demoted and merged into the user
    # message so upstreams (DeepSeek, Gemini, OpenRouter) do not hoist it to the top
    # system prompt and bust conversation KV cache.
    assert len(converted) == 1
    assert converted[0] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "Hello"},
            {
                "type": "text",
                "text": "# Environment\nCWD: /tmp",
                "cache_control": {"type": "ephemeral"},
            },
        ],
    }


def test_convert_anthropic_messages_demotes_post_tool_system_to_user_consistently():
    from anthropic_bridge.cache_debug import compute_request_diff
    from anthropic_bridge.transform import convert_anthropic_messages_to_openai

    turn1 = convert_anthropic_messages_to_openai(
        [
            {"role": "user", "content": [{"type": "text", "text": "Read a.txt"}]},
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "# Environment",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
        ],
        system="Static top system.",
    )
    turn2 = convert_anthropic_messages_to_openai(
        [
            {"role": "user", "content": [{"type": "text", "text": "Read a.txt"}]},
            {"role": "system", "content": "# Environment"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "call_1", "name": "Read", "input": {"file_path": "a.txt"}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "alpha"}],
            },
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "PostToolBatch hook additional context: Session telemetry: turn 1",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
        ],
        system="Static top system.",
    )
    turn3 = convert_anthropic_messages_to_openai(
        [
            {"role": "user", "content": [{"type": "text", "text": "Read a.txt"}]},
            {"role": "system", "content": "# Environment"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "call_1", "name": "Read", "input": {"file_path": "a.txt"}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "alpha"}],
            },
            {
                "role": "system",
                "content": "PostToolBatch hook additional context: Session telemetry: turn 1",
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Done"}],
            },
            {"role": "user", "content": "Next question"},
            {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": "UserPromptSubmit hook additional context: Session telemetry: turn 2",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
        ],
        system="Static top system.",
    )

    # Only index 0 has role="system" across all turns
    for msgs in (turn1, turn2, turn3):
        assert [i for i, m in enumerate(msgs) if m["role"] == "system"] == [0]
        # No consecutive user messages
        for a, b in zip(msgs, msgs[1:], strict=False):
            assert not (a["role"] == "user" and b["role"] == "user")

    # PostToolBatch stays chronologically right after tool result as role="user"
    assert turn2[3]["role"] == "tool"
    assert turn2[4]["role"] == "user"
    assert "Session telemetry: turn 1" in turn2[4]["content"][0]["text"]

    # Prefixes stay 100% byte-identical (ignoring cache_control) across turns
    diff12 = compute_request_diff({"messages": turn1}, {"messages": turn2})
    diff23 = compute_request_diff({"messages": turn2}, {"messages": turn3})
    assert diff12["prefix_identical_ignoring_cache_control"] is True
    assert diff23["prefix_identical_ignoring_cache_control"] is True


def test_convert_anthropic_messages_strips_billing_header_from_system():
    from anthropic_bridge.transform import (
        convert_anthropic_messages_to_openai,
        normalize_system_message,
    )

    system = [
        {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.327.abc; cc_entrypoint=sdk-cli;"},
        {"type": "text", "text": "Actual instructions", "cache_control": {"type": "ephemeral"}},
    ]
    converted = convert_anthropic_messages_to_openai(
        [{"role": "user", "content": "Hi"}],
        system=system,
    )
    assert converted[0] == {
        "role": "system",
        "content": [
            {"type": "text", "text": "Actual instructions", "cache_control": {"type": "ephemeral"}}
        ],
    }
    assert normalize_system_message(system) == "Actual instructions"
    assert normalize_system_message("x-anthropic-billing-header: cc_version=1.0;\nActual") == "Actual"
    assert normalize_system_message([system[0]]) is None


def test_in_conversation_system_preserves_non_text_blocks_when_cache_control_moves():
    from anthropic_bridge.transform import (
        convert_anthropic_messages_to_openai,
        extract_text_content,
    )

    tool_addition = {
        "type": "tool_addition",
        "tool": {"type": "tool_definition", "definition": {"name": "mcp__docs__update"}},
    }

    step1 = [
        {"role": "user", "content": "Hello"},
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "Hook text"},
                {**tool_addition, "cache_control": {"type": "ephemeral", "ttl": "1h"}},
            ],
        },
    ]
    step2 = [
        {"role": "user", "content": "Hello"},
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "Hook text"},
                tool_addition,
            ],
        },
    ]

    out1 = convert_anthropic_messages_to_openai(step1)
    out2 = convert_anthropic_messages_to_openai(step2)

    assert len(out1) == 1
    assert len(out2) == 1
    assert out1[0]["role"] == "user"
    assert out2[0]["role"] == "user"
    assert isinstance(out1[0]["content"], list)
    assert isinstance(out2[0]["content"], list)
    assert len(out1[0]["content"]) == 3
    assert len(out2[0]["content"]) == 3
    assert out1[0]["content"][2]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in out2[0]["content"][2]
    assert "cache_control" not in out1[0]["content"][2]["text"]
    assert [b["text"] for b in out1[0]["content"]] == [b["text"] for b in out2[0]["content"]]

    # extract_text_content(list) also preserves non-text blocks without leaking cache_control
    flat = extract_text_content(step1[1]["content"])
    assert "Hook text" in flat
    assert "mcp__docs__update" in flat
    assert "cache_control" not in flat


def test_convert_anthropic_messages_sorts_tool_argument_keys():
    from anthropic_bridge.transform import convert_anthropic_messages_to_openai

    messages = [
        {
            "role": "assistant",
            "content": [
                {
                    "type": "tool_use",
                    "id": "call_1",
                    "name": "read",
                    "input": {"z": 1, "a": 2},
                }
            ],
        }
    ]
    converted = convert_anthropic_messages_to_openai(messages)
    assert converted[0]["tool_calls"][0]["function"]["arguments"] == '{"a": 2, "z": 1}'


def test_convert_anthropic_tools_exclude_deferred_and_keep_forced():
    tools = [
        {"name": "Agent", "description": "Spawn agent", "input_schema": {"type": "object", "properties": {}}},
        {
            "name": "DeferredToolPlaceholder",
            "description": "never call",
            "input_schema": {"type": "object", "properties": {}},
            "defer_loading": True,
        },
        {
            "name": "ExitPlanMode",
            "description": "Exit plan mode",
            "input_schema": {"type": "object", "properties": {"plan": {"type": "string"}}},
            "defer_loading": True,
        },
        {"name": "ToolSearch", "description": "Search deferred tools", "input_schema": {"type": "object", "properties": {}}},
    ]

    # Legacy default keeps all tools
    legacy = convert_anthropic_tools_to_openai(tools)
    assert [t["function"]["name"] for t in legacy] == [
        "Agent",
        "DeferredToolPlaceholder",
        "ExitPlanMode",
        "ToolSearch",
    ]

    # exclude_deferred=True drops defer_loading tools
    filtered = convert_anthropic_tools_to_openai(tools, exclude_deferred=True)
    assert [t["function"]["name"] for t in filtered] == ["Agent", "ToolSearch"]

    # keep_tool_names preserves a forced deferred tool
    with_forced = convert_anthropic_tools_to_openai(
        tools, exclude_deferred=True, keep_tool_names={"ExitPlanMode"}
    )
    assert [t["function"]["name"] for t in with_forced] == [
        "Agent",
        "ExitPlanMode",
        "ToolSearch",
    ]

    # Safety: if every tool is deferred, do not return an empty list
    all_deferred = [t for t in tools if t.get("defer_loading")]
    assert len(convert_anthropic_tools_to_openai(all_deferred, exclude_deferred=True)) == 2


def test_tool_search_inline_expansion_keeps_prefix_identical_across_turns():
    import json

    from anthropic_bridge.cache_debug import compute_request_diff
    from anthropic_bridge.transform import convert_anthropic_messages_to_openai

    core_tools = [
        {"name": "Bash", "description": "Run shell", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}},
        {"name": "Read", "description": "Read file", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}}},
        {"name": "ToolSearch", "description": "Load deferred tools", "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}}},
        {"name": "Write", "description": "Write file", "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}}}},
    ]
    placeholder = {
        "name": "DeferredToolPlaceholder",
        "description": "never call",
        "input_schema": {"type": "object", "properties": {}},
        "defer_loading": True,
    }
    exit_plan = {
        "name": "ExitPlanMode",
        "description": "Exit plan mode",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "format": "uri"},
                "tags": {"type": "array"},
            },
        },
        "defer_loading": True,
    }
    codegraph_query = {
        "name": "mcp__codegraph__query",
        "description": "Query code graph",
        "input_schema": {
            "type": "object",
            "properties": {"symbol": {"type": "string"}},
            "required": ["symbol"],
        },
        "defer_loading": True,
    }

    # Turn 1: core tools + DeferredToolPlaceholder
    t1_raw_tools = [*core_tools[:3], placeholder, core_tools[3]]
    t1_msgs = [{"role": "user", "content": "Help me inspect the codebase"}]
    req1 = {
        "tools": convert_anthropic_tools_to_openai(t1_raw_tools, exclude_deferred=True),
        "messages": convert_anthropic_messages_to_openai(
            t1_msgs,
            system="Static system prompt",
            tools=t1_raw_tools,
            expand_tool_references=True,
        ),
    }

    # Turn 2: Claude Code inserts ExitPlanMode alphabetically in the middle of tools[]
    t2_raw_tools = [core_tools[0], exit_plan, core_tools[1], core_tools[2], placeholder, core_tools[3]]
    t2_msgs = [
        *t1_msgs,
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "ts_1", "name": "ToolSearch", "input": {"query": "select:ExitPlanMode"}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "ts_1",
                    "content": [{"type": "tool_reference", "tool_name": "ExitPlanMode"}],
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]
    req2 = {
        "tools": convert_anthropic_tools_to_openai(t2_raw_tools, exclude_deferred=True),
        "messages": convert_anthropic_messages_to_openai(
            t2_msgs,
            system="Static system prompt",
            tools=t2_raw_tools,
            expand_tool_references=True,
        ),
    }

    # Turn 3: Claude Code adds mcp__codegraph__query AND reorders deferred tools
    t3_raw_tools = [
        core_tools[0],
        core_tools[1],
        core_tools[2],
        core_tools[3],
        codegraph_query,
        placeholder,
        exit_plan,
    ]
    t3_msgs = [
        *t2_msgs,
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "ts_2", "name": "ToolSearch", "input": {"query": "select:mcp__codegraph__query"}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "ts_2",
                    "content": [
                        {"type": "text", "text": "Loaded 1 tool:"},
                        {"type": "tool_reference", "tool_name": "mcp__codegraph__query"},
                    ],
                }
            ],
        },
    ]
    req3 = {
        "tools": convert_anthropic_tools_to_openai(t3_raw_tools, exclude_deferred=True),
        "messages": convert_anthropic_messages_to_openai(
            t3_msgs,
            system="Static system prompt",
            tools=t3_raw_tools,
            expand_tool_references=True,
        ),
    }

    # Top-level tools[] stay 100% identical across all 3 turns
    assert req1["tools"] == req2["tools"] == req3["tools"]
    assert [t["function"]["name"] for t in req1["tools"]] == ["Bash", "Read", "ToolSearch", "Write"]

    # ToolSearch tool_result expands into sanitized <functions> JSON inline
    t2_tool_msg = req2["messages"][-1]
    assert t2_tool_msg["role"] == "tool"
    assert t2_tool_msg["cache_control"] == {"type": "ephemeral"}
    assert t2_tool_msg["content"].startswith("<functions>\n")
    assert t2_tool_msg["content"].endswith("\n</functions>")
    expanded_exit = json.loads(t2_tool_msg["content"].splitlines()[1])
    assert expanded_exit["name"] == "ExitPlanMode"
    assert "format" not in expanded_exit["parameters"]["properties"]["url"]
    assert expanded_exit["parameters"]["properties"]["tags"]["items"] == {}

    # Mixed text + tool_reference preserves text and appends <functions>
    t3_tool_msg = req3["messages"][-1]
    assert t3_tool_msg["content"].startswith("Loaded 1 tool:\n<functions>\n")
    assert "mcp__codegraph__query" in t3_tool_msg["content"]

    # Cache-miss diff confirms ZERO prefix invalidation across Turn 1 -> 2 -> 3
    diff12 = compute_request_diff(req1, req2)
    diff23 = compute_request_diff(req2, req3)
    assert diff12["tools_changed"] is False
    assert diff12["prefix_identical_ignoring_cache_control"] is True
    assert diff23["tools_changed"] is False
    assert diff23["prefix_identical_ignoring_cache_control"] is True


def test_tool_addition_in_mid_conversation_system_expands_inline():
    from anthropic_bridge.transform import convert_anthropic_messages_to_openai

    tools = [
        {"name": "Bash", "description": "Run shell", "input_schema": {"type": "object", "properties": {}}},
        {
            "name": "mcp__db__query",
            "description": "Query database",
            "input_schema": {"type": "object", "properties": {"sql": {"type": "string"}}},
            "defer_loading": True,
        },
    ]
    messages = [
        {"role": "user", "content": "Start"},
        {
            "role": "system",
            "content": [
                {"type": "text", "text": "DB tool now available:"},
                {"type": "tool_addition", "tool": {"type": "tool_reference", "name": "mcp__db__query"}},
                {
                    "type": "tool_addition",
                    "tool": {
                        "type": "tool_definition",
                        "definition": {
                            "name": "inline_tool",
                            "description": "Defined by value",
                            "input_schema": {"type": "object", "properties": {"id": {"type": "integer"}}},
                        },
                    },
                },
            ],
        },
    ]

    converted = convert_anthropic_messages_to_openai(
        messages,
        system="Static sys",
        tools=tools,
        expand_tool_references=True,
    )
    assert len(converted) == 2
    assert converted[1]["role"] == "user"
    texts = [b["text"] for b in converted[1]["content"]]
    assert any("<functions>" in t and '"name": "mcp__db__query"' in t for t in texts)
    assert any("<functions>" in t and '"name": "inline_tool"' in t for t in texts)
