from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from brain import llm_proxy, runtime_settings
from protocol.models import ChatCompletionRequest


PLAN_SCHEMA = {
    "type": "object",
    "properties": {"stance": {"type": "string", "enum": ["balanced", "pressure", "defend"]}},
    "required": ["stance"],
    "additionalProperties": False,
}


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    runtime_settings.clear_cli()
    for name in ("AOE2_LLM_TOKEN", "AOE2_LLM_BASE_URL", "AOE2_LLM_MODEL", "AOE2_LLM_NUM_CTX",
                 "AOE2_LLM_THINK", "AOE2_AI_BACKEND"):
        monkeypatch.delenv(name, raising=False)
    yield
    runtime_settings.clear_cli()


def plan_request() -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate({
        "model": "qwen3:8b",
        "messages": [
            {"role": "system", "content": "Choose a stance using propose_plan."},
            {"role": "user", "content": '{"role":"commander"}'},
        ],
        "tools": [{"type": "function", "function": {
            "name": "propose_plan", "description": "Update the commander plan.", "parameters": PLAN_SCHEMA,
        }}],
        "tool_choice": {"type": "function", "function": {"name": "propose_plan"}},
    })


def test_local_ollama_sends_schema_and_native_thinking_controls(monkeypatch):
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("AOE2_LLM_MODEL", "qwen3:8b-override")
    req = plan_request()
    before = req.model_dump()
    captured = {}
    native_raw = {
        "model": "qwen3:8b-override",
        "message": {"role": "assistant", "content": '{"stance":"pressure"}'},
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 2700,
        "eval_count": 9,
        "total_duration": 123456,
        "prompt_eval_duration": 1234,
    }

    def post(url, headers, payload, timeout):
        captured.update(url=url, headers=headers, payload=copy.deepcopy(payload))
        return native_raw

    monkeypatch.setattr(llm_proxy, "post_openai", post)
    expected_payload = llm_proxy.build_openai_payload(req)
    response, sent, raw = llm_proxy.forward_openai(req)
    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert sent == captured["payload"] == expected_payload
    assert sent["model"] == "qwen3:8b-override"
    assert sent["format"] == PLAN_SCHEMA
    assert sent["think"] is False and sent["stream"] is False
    assert sent["options"] == {"temperature": 0.2, "num_ctx": 8192, "num_predict": 256}
    assert sent["keep_alive"] == "10m"
    assert "tools" not in sent and "tool_choice" not in sent and "max_tokens" not in sent
    assert "Return only the propose_plan arguments" in sent["messages"][0]["content"]
    assert "Numbers must stay within" not in sent["messages"][0]["content"]
    assert req.model_dump() == before
    choice = response.choices[0]
    assert choice.finish_reason == "tool_calls"
    call = choice.message.tool_calls[0]
    assert call["function"]["name"] == "propose_plan"
    assert json.loads(call["function"]["arguments"]) == {"stance": "pressure"}
    assert response.usage.model_dump() == {"prompt_tokens": 2700, "completion_tokens": 9, "total_tokens": 2709}
    assert raw["total_duration"] == 123456 and raw["prompt_eval_duration"] == 1234
    assert raw["usage"] == response.usage.model_dump()
    assert "usage" not in native_raw


def test_local_ollama_prompt_states_numeric_ranges(monkeypatch):
    # The format grammar enforces types and enums but not numeric bounds.
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    req = plan_request()
    req.tools[0].function.parameters = {"type": "object", "additionalProperties": False,
        "required": ["worker_target", "food_workers_ratio", "stance"], "properties": {
            "worker_target": {"type": "integer", "minimum": 8, "maximum": 60},
            "food_workers_ratio": {"type": "number", "minimum": .2, "maximum": .65},
            "stance": {"type": "string", "enum": ["balanced"]}}}
    system = llm_proxy.build_openai_payload(req)["messages"][0]["content"]
    assert system.endswith("Numbers must stay within: worker_target 8..60, food_workers_ratio 0.2..0.65.")


@pytest.mark.parametrize("base", [
    "http://localhost:11434", "http://localhost:11434/v1/", "http://[::1]:11434/v1",
])
def test_other_loopback_ollama_urls_use_native(base, monkeypatch):
    monkeypatch.setenv("AOE2_LLM_BASE_URL", base)
    assert llm_proxy.build_openai_payload(plan_request())["format"] == PLAN_SCHEMA


@pytest.mark.parametrize("base", [
    "https://api.openai.com/v1", "http://localhost:8080/v1", "http://127.0.0.1.evil.test:11434/v1",
    "http://localhost.evil.test:11434/v1", "http://evil.test:11434/127.0.0.1",
    "http://127.0.0.1:11434/proxy/v1", "http://user@127.0.0.1:11434/v1",
    "http://127.0.0.1:11434/v1?api_key=secret", "http://127.0.0.1:invalid/v1",
])
def test_non_ollama_urls_retain_openai_payload(base, monkeypatch):
    monkeypatch.setenv("AOE2_LLM_BASE_URL", base)
    sent = llm_proxy.build_openai_payload(plan_request())
    assert sent["tool_choice"]["function"]["name"] == "propose_plan"
    assert "format" not in sent and "think" not in sent and "thinking" not in sent


def test_deepseek_disables_thinking_when_a_tool_is_required(monkeypatch):
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "https://api.deepseek.com")
    sent = llm_proxy.build_openai_payload(plan_request())
    assert sent["thinking"] == {"type": "disabled"}
    assert sent["tool_choice"]["function"]["name"] == "propose_plan"
    req = plan_request()
    req.tool_choice = "auto"
    assert "thinking" not in llm_proxy.build_openai_payload(req)


@pytest.mark.parametrize("change", ["no_tools", "other_tool", "multiple_tools", "auto_choice"])
def test_legacy_local_requests_retain_openai_transport(change, monkeypatch):
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("AOE2_LLM_TOKEN", "ollama")
    req = plan_request()
    if change == "no_tools":
        req.tools = []
    elif change == "other_tool":
        req.tools[0].function.name = "gather"
    elif change == "multiple_tools":
        req.tools.append(req.tools[0].model_copy(deep=True))
    else:
        req.tool_choice = "auto"
    captured = {}

    def post(url, headers, payload, timeout):
        captured.update(url=url, payload=payload)
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    monkeypatch.setattr(llm_proxy, "post_openai", post)
    response, sent, _raw = llm_proxy.forward_openai(req)
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert sent == captured["payload"] and "format" not in sent
    assert response.choices[0].message.content == "ok"


@pytest.mark.parametrize("content", [
    'I recommend {"stance":"pressure"}', '```json\n{"stance":"pressure"}\n```',
    '{"stance":"pressure"} explanation', '{"stance":"pressure"',
    '[{"stance":"pressure"}]', 'null', '{"stance":NaN}',
])
def test_native_invalid_output_is_preserved_and_never_becomes_a_tool_call(content, monkeypatch):
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(llm_proxy, "post_openai", lambda *_: {
        "message": {"content": content}, "done": True, "done_reason": "stop",
    })
    response, _sent, raw = llm_proxy.forward_openai(plan_request())
    assert response.choices[0].message.content == content
    assert response.choices[0].message.tool_calls is None
    assert raw["message"]["content"] == content


@pytest.mark.parametrize("native_extra, expected_finish", [
    ({"done": True, "done_reason": "length"}, "length"),
    ({"done": False}, "length"),
])
def test_native_incomplete_output_is_not_applied(native_extra, expected_finish, monkeypatch):
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setattr(llm_proxy, "post_openai", lambda *_: {
        "message": {"content": '{"stance":"pressure"}'}, **native_extra,
    })
    response, _sent, _raw = llm_proxy.forward_openai(plan_request())
    assert response.choices[0].finish_reason == expected_finish
    assert response.choices[0].message.tool_calls is None


@pytest.mark.parametrize("configured, expected", [("4096", 4096), ("bad", 8192), ("-5", 2048), ("999999", 32768)])
def test_native_context_setting_is_explicit_and_bounded(configured, expected, monkeypatch):
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("AOE2_LLM_NUM_CTX", configured)
    req = plan_request()
    req.max_tokens = 100
    monkeypatch.setenv("AOE2_LLM_MAX_TOKENS", "100")
    options = llm_proxy.build_openai_payload(req)["options"]
    assert options["num_ctx"] == expected
    assert options["num_predict"] == 100


def test_remote_openai_still_requires_token(monkeypatch):
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "https://api.openai.com/v1")
    with pytest.raises(RuntimeError, match="missing_llm_token"):
        llm_proxy.forward_openai(plan_request())


def test_service_settings_ignore_legacy_client_overrides(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "https://service-provider.example/v1")
    monkeypatch.setenv("AOE2_LLM_MODEL", "service-model")
    monkeypatch.setenv("AOE2_LLM_MAX_TOKENS", "700")
    monkeypatch.setenv("AOE2_LLM_TEMPERATURE", "0.4")
    req = plan_request()
    req.model = "untrusted-client-model"
    req.max_tokens = 30000
    req.temperature = 2
    req.metadata = req.metadata.model_copy(update={
        "backend": "rules_compat", "llm_base_url": "http://untrusted-client.example/v1",
    })
    before = req.model_dump()
    assert llm_proxy.resolve_backend(req) == "openai"
    assert llm_proxy.llm_base_url(req) == "https://service-provider.example/v1"
    sent = llm_proxy.build_openai_payload(req)
    assert sent["model"] == "service-model"
    assert sent["temperature"] == 0.4
    assert sent["max_tokens"] == 700
    assert req.model_dump() == before


def test_local_ollama_legacy_chat_needs_no_placeholder_token(monkeypatch):
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    req = plan_request()
    req.tools = []
    captured = {}

    def post(url, headers, payload, timeout):
        captured.update(url=url, headers=headers)
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    monkeypatch.setattr(llm_proxy, "post_openai", post)
    response, _, _ = llm_proxy.forward_openai(req)
    assert response.choices[0].message.content == "ok"
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert "Authorization" not in captured["headers"]


@pytest.mark.parametrize("asked, max_tokens, expected", [
    (None, None, 256), (512, None, 512), (64, None, 64), (1024, None, 1024),
    (63, None, 256), (1025, None, 256), (True, None, 256), ("512", None, 256), (512.0, None, 256),   # outside what a planner may ask
    (512, "300", 300)])                                                                              # the operator's own cap still holds
def test_a_planner_may_ask_for_a_larger_output_budget_within_bounds(asked, max_tokens, expected, monkeypatch):
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    if max_tokens:
        monkeypatch.setenv("AOE2_LLM_MAX_TOKENS", max_tokens)
    req = plan_request()
    if asked is not None:
        req.metadata = req.metadata.model_copy(update={"plan_output_tokens": asked})
    assert llm_proxy.build_openai_payload(req)["options"]["num_predict"] == expected


def test_local_ollama_thinking_mode_and_typed_action_descriptions(monkeypatch):
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("AOE2_LLM_THINK", "true")
    monkeypatch.setenv("AOE2_LLM_NUM_CTX", "16384")
    monkeypatch.setenv("AOE2_LLM_MAX_TOKENS", "32768")
    req = plan_request()
    req.metadata = req.metadata.model_copy(update={"plan_output_tokens": 512})
    payload = llm_proxy.build_openai_payload(req)
    assert payload["think"] is True
    assert payload["options"]["num_ctx"] == 16384
    assert payload["options"]["num_predict"] == 512 + llm_proxy.THINKING_OUTPUT_TOKENS

    from brain.legislation.agent import CodingSession
    from brain.legislation.tools import action_tools
    from brain.cabinet.service import plan_request as build_plan_request
    session = object.__new__(CodingSession)
    session.requirement, session.base, session.data = {"proposal_id": "order-1"}, "a" * 64, {"steps": 0}
    schema = session.schema()
    brief = {"system": "Code agent", "context": {}, "schema": schema, "tools": action_tools(schema),
             "description": "Coding", "output_tokens": 8192, "orders": (), "statuses": []}
    leg_req, _ = build_plan_request(ChatCompletionRequest(model="qwen3:8b", messages=[]),
                                    "legislative_council", brief, "req-1")
    leg_payload = llm_proxy.build_openai_payload(leg_req)
    assert leg_payload["think"] is True
    assert leg_payload["options"]["num_predict"] == 8192
    assert "Actions: list (" in leg_payload["messages"][0]["content"]
    assert "read (" in leg_payload["messages"][0]["content"]


@pytest.mark.parametrize("base, model, expected", [
    ("https://generativelanguage.googleapis.com/v1beta", "gemini-flash-latest",
     "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent"),
    ("https://generativelanguage.googleapis.com", "gemini-flash-latest",
     "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent"),
    ("https://generativelanguage.googleapis.com/v1beta/models", "models/gemini-2.5-flash",
     "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"),
    ("https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent", "ignored",
     "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent"),
])
def test_gemini_generate_url_resolution(base, model, expected, monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    monkeypatch.setenv("AOE2_LLM_BASE_URL", base)
    monkeypatch.setenv("AOE2_LLM_MODEL", model)
    assert llm_proxy._gemini_generate_url(plan_request()) == expected


def test_gemini_openai_compat_path_uses_openai_payload(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
    monkeypatch.setenv("AOE2_LLM_MODEL", "gemini-2.5-flash")
    assert llm_proxy._gemini_generate_url(plan_request()) is None
    payload = llm_proxy.build_openai_payload(plan_request())
    assert payload["model"] == "gemini-2.5-flash"
    assert "contents" not in payload


def test_gemini_backend_accepts_custom_proxy_url(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "gemini")
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "https://proxy.example/gemini/v1beta")
    monkeypatch.setenv("AOE2_LLM_MODEL", "gemini-flash-latest")
    assert llm_proxy.is_openai_backend("gemini")
    assert llm_proxy.is_openai_backend("google")
    assert (
        llm_proxy._gemini_generate_url(plan_request())
        == "https://proxy.example/gemini/v1beta/models/gemini-flash-latest:generateContent"
    )


def test_gemini_requires_token(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "gemini")
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
    with pytest.raises(RuntimeError, match="missing_llm_token"):
        llm_proxy.forward_openai(plan_request())


@pytest.mark.parametrize("tool_choice, expected_config", [
    ("none", {"functionCallingConfig": {"mode": "NONE"}}),
    ("auto", {"functionCallingConfig": {"mode": "AUTO"}}),
    ("required", {"functionCallingConfig": {"mode": "ANY"}}),
    ({"type": "function", "function": {"name": "propose_plan"}},
     {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["propose_plan"]}}),
])
def test_gemini_payload_and_forward_headers(tool_choice, expected_config, monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "gemini")
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
    monkeypatch.setenv("AOE2_LLM_MODEL", "gemini-flash-latest")
    monkeypatch.setenv("AOE2_LLM_TOKEN", "goog-test-key")
    monkeypatch.setenv("AOE2_LLM_MAX_TOKENS", "4096")
    req = plan_request()
    req.messages.append(ChatCompletionRequest.model_validate({
        "messages": [{"role": "user", "content": "Player order: build 2 barracks."}]
    }).messages[0])
    req.tool_choice = tool_choice
    captured = {}

    def post(url, headers, payload, timeout):
        captured.update(url=url, headers=headers, payload=copy.deepcopy(payload), timeout=timeout)
        return {
            "responseId": "resp_1",
            "modelVersion": "gemini-flash-latest",
            "candidates": [{
                "index": 0,
                "finishReason": "STOP",
                "content": {
                    "role": "model",
                    "parts": [
                        {"thought": True, "text": "hidden reasoning"},
                        {"functionCall": {"name": "propose_plan", "args": {"stance": "pressure"}}},
                    ],
                },
            }],
            "usageMetadata": {
                "promptTokenCount": 120,
                "candidatesTokenCount": 14,
                "thoughtsTokenCount": 30,
                "totalTokenCount": 164,
            },
        }

    monkeypatch.setattr(llm_proxy, "post_openai", post)
    response, sent, raw = llm_proxy.forward_openai(req)
    assert captured["url"] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent"
    assert captured["headers"] == {"Content-Type": "application/json", "X-goog-api-key": "goog-test-key"}
    assert "Authorization" not in captured["headers"]
    assert sent == captured["payload"]
    assert sent["systemInstruction"] == {"parts": [{"text": "Choose a stance using propose_plan."}]}
    assert len(sent["contents"]) == 1
    assert sent["contents"][0] == {
        "role": "user",
        "parts": [{"text": '{"role":"commander"}'}, {"text": "Player order: build 2 barracks."}],
    }
    assert sent["generationConfig"] == {
        "temperature": 0.2,
        "maxOutputTokens": 4096,
        "thinkingConfig": {"thinkingBudget": 0},
    }
    assert sent["tools"] == [{
        "functionDeclarations": [{
            "name": "propose_plan",
            "description": "Update the commander plan.",
            "parametersJsonSchema": PLAN_SCHEMA,
        }]
    }]
    assert sent["toolConfig"] == expected_config

    choice = response.choices[0]
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content is None
    assert choice.message.tool_calls == [{
        "id": "call_gemini_1",
        "type": "function",
        "function": {"name": "propose_plan", "arguments": '{"stance": "pressure"}'},
    }]
    assert response.usage.model_dump() == {"prompt_tokens": 120, "completion_tokens": 44, "total_tokens": 164}
    assert raw["usage"] == {"prompt_tokens": 120, "completion_tokens": 44, "total_tokens": 164}


def test_gemini_legislative_budget_and_text_or_length_normalization(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "gemini")
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
    monkeypatch.setenv("AOE2_AI_LEGISLATION_MAX_TOKENS", "4096")
    req = plan_request()
    req.tools[0].function.name = "legislative_step"
    req.tool_choice = {"type": "function", "function": {"name": "legislative_step"}}
    payload = llm_proxy.build_openai_payload(req)
    assert payload["generationConfig"]["maxOutputTokens"] == 4096

    text_resp = llm_proxy._normalize_gemini_response({
        "candidates": [{
            "finishReason": "STOP",
            "content": {"parts": [{"thought": True, "text": "internal"}, {"text": "AI predicts tokens."}]},
        }],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 4, "totalTokenCount": 9},
    }, "gemini-flash-latest")
    assert text_resp.choices[0].finish_reason == "stop"
    assert text_resp.choices[0].message.content == "AI predicts tokens."
    assert text_resp.choices[0].message.tool_calls is None

    max_tok_resp = llm_proxy._normalize_gemini_response({
        "candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "partial"}]}}],
    }, "gemini-flash-latest")
    assert max_tok_resp.choices[0].finish_reason == "length"


def test_gemini_thinking_budget_follows_llm_think_setting(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "gemini")
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
    req = plan_request()
    assert llm_proxy.build_openai_payload(req)["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    monkeypatch.setenv("AOE2_LLM_THINK", "false")
    assert llm_proxy.build_openai_payload(req)["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    monkeypatch.setenv("AOE2_LLM_THINK", "true")
    assert "thinkingConfig" not in llm_proxy.build_openai_payload(req)["generationConfig"]


def test_config_gemini_toml_uses_native_api_and_disables_thinking(monkeypatch):
    gemini_config = runtime_settings.SERVICE_DIR / "config.gemini.toml"
    gemini_local = runtime_settings.SERVICE_DIR / "config.gemini.local.toml"
    real_is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda self: False if self == gemini_local else real_is_file(self))
    try:
        runtime_settings.load_config(gemini_config)
        assert runtime_settings.backend() == "gemini"
        assert runtime_settings.llm_base_url() == "https://generativelanguage.googleapis.com/v1beta"
        assert runtime_settings.llm_model() == "gemini-flash-latest"
        assert runtime_settings.llm_think() is False
        req = plan_request()
        assert (
            llm_proxy._gemini_generate_url(req)
            == "https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent"
        )
        payload = llm_proxy.build_openai_payload(req)
        assert payload["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}
    finally:
        monkeypatch.undo()
        runtime_settings.load_config()
