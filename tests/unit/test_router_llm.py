import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.app_utils.router_llm import (
    ROUTER_SYSTEM_PROMPT,
    LLMConfig,
    apply_thinking_mode,
    classify_intent,
    parse_decision,
)

DECISION_JSON = '{"tool_name": "plot_pressure_distribution", "run_ids": [12, 14], "target_alpha": 8.0}'


@pytest.mark.parametrize(
    "raw_text",
    [
        DECISION_JSON,
        f"```json\n{DECISION_JSON}\n```",
        f"<think>The user wants Cp vs x/c.</think>\n{DECISION_JSON}",
        f"Here is the routing decision: {DECISION_JSON}",
    ],
)
def test_parse_decision_handles_local_model_wrappers(raw_text):
    decision = parse_decision(raw_text)
    assert decision.tool_name == "plot_pressure_distribution"
    assert decision.run_ids == [12, 14]
    assert decision.target_alpha == 8.0


def test_parse_decision_rejects_unknown_tool():
    with pytest.raises(ValueError):
        parse_decision('{"tool_name": "make_coffee"}')


def test_config_defaults_to_gemini(monkeypatch):
    for var in ("LLM_BACKEND", "LLM_MODEL", "LLM_BASE_URL", "LLM_EXTRA_BODY"):
        monkeypatch.delenv(var, raising=False)
    config = LLMConfig.from_env()
    assert config.backend == "gemini"
    assert config.model == "gemini-flash-latest"


def test_config_reads_local_backend(monkeypatch):
    monkeypatch.setenv("LLM_BACKEND", "openai_compat")
    monkeypatch.setenv("LLM_MODEL", "gemma3n:e2b")
    monkeypatch.setenv("LLM_BASE_URL", "http://gpu-node:8000/v1")
    monkeypatch.setenv(
        "LLM_EXTRA_BODY", '{"chat_template_kwargs": {"enable_thinking": false}}'
    )
    config = LLMConfig.from_env()
    assert config.backend == "openai_compat"
    assert config.model == "gemma3n:e2b"
    assert config.base_url == "http://gpu-node:8000/v1"
    assert config.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}


@pytest.mark.parametrize(
    "env, message",
    [
        ({"LLM_BACKEND": "llamafile"}, "Unknown LLM_BACKEND"),
        (
            {"LLM_BACKEND": "openai_compat", "LLM_EXTRA_BODY": "{not json"},
            "not valid JSON",
        ),
        (
            {"LLM_BACKEND": "openai_compat", "LLM_EXTRA_BODY": "[1, 2]"},
            "must be a JSON object",
        ),
    ],
)
def test_config_rejects_bad_env(monkeypatch, env, message):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(ValueError, match=message):
        LLMConfig.from_env()


@pytest.fixture
def fake_openai_server():
    """A minimal OpenAI-compatible /chat/completions server that records requests."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append({"path": self.path, "body": body})
            payload = {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": DECISION_JSON},
                    }
                ],
                "usage": {
                    "prompt_tokens": 410,
                    "completion_tokens": 25,
                    "total_tokens": 435,
                },
            }
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}/v1", requests
    server.shutdown()


def test_classify_intent_openai_compat(fake_openai_server):
    base_url, requests = fake_openai_server
    config = LLMConfig(
        backend="openai_compat",
        model="qwen3.5:4b",
        base_url=base_url,
        api_key="not-needed",
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    result = classify_intent("Plot Cp vs x/c for runs 12 and 14 at 8 degrees", config)

    assert result.decision.tool_name == "plot_pressure_distribution"
    assert result.decision.run_ids == [12, 14]
    assert result.prompt_tokens == 410
    assert result.completion_tokens == 25
    assert result.latency_s >= 0

    (request,) = requests
    body = request["body"]
    assert request["path"] == "/v1/chat/completions"
    assert body["model"] == "qwen3.5:4b"
    assert body["temperature"] == 0.0
    assert body["seed"] == 42
    assert body["messages"][0] == {"role": "system", "content": ROUTER_SYSTEM_PROMPT}
    assert body["messages"][1]["content"].startswith("Plot Cp vs x/c")
    assert body["response_format"]["type"] == "json_schema"
    assert "tool_name" in body["response_format"]["json_schema"]["schema"]["properties"]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


OLLAMA_OFF = {"reasoning_effort": "none"}
CHAT_TEMPLATE_OFF = {"chat_template_kwargs": {"enable_thinking": False}}


# Each case starts from the other server's option to check it is replaced, not merged
@pytest.mark.parametrize(
    "server, extra_body, expected",
    [
        (
            "Ollama",
            {"num_ctx": 8192, **CHAT_TEMPLATE_OFF},
            {"num_ctx": 8192, **OLLAMA_OFF},
        ),
        (
            "vLLM / llama.cpp",
            {"num_ctx": 8192, **OLLAMA_OFF},
            {"num_ctx": 8192, **CHAT_TEMPLATE_OFF},
        ),
    ],
)
def test_apply_thinking_mode_off_uses_only_the_servers_option(
    server, extra_body, expected
):
    assert apply_thinking_mode(extra_body, False, server) == expected


def test_apply_thinking_mode_on_removes_thinking_options():
    extra_body = {"num_ctx": 8192, "reasoning_effort": "none"}

    assert apply_thinking_mode(extra_body, True, "Ollama") == {"num_ctx": 8192}
    assert extra_body == {"num_ctx": 8192, "reasoning_effort": "none"}


def test_apply_thinking_mode_rejects_unknown_server():
    with pytest.raises(ValueError, match="Unknown server type"):
        apply_thinking_mode({}, False, "LM Studio")
