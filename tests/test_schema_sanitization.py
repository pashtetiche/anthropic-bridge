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
    assert len(converted) == 2
    assert converted[1] == {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": "# Environment\nCWD: /tmp",
                "cache_control": {"type": "ephemeral"},
            }
        ],
    }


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

    assert isinstance(out1[1]["content"], list)
    assert isinstance(out2[1]["content"], list)
    assert len(out1[1]["content"]) == 2
    assert len(out2[1]["content"]) == 2
    assert out1[1]["content"][1]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in out2[1]["content"][1]
    assert "cache_control" not in out1[1]["content"][1]["text"]
    assert [b["text"] for b in out1[1]["content"]] == [b["text"] for b in out2[1]["content"]]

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
