"""LLM backend for the router node: intent classification + entity extraction.

The backend is selected with environment variables so the same code runs against
Gemini, a local server on a laptop (Ollama, LM Studio, llama.cpp) or a vLLM server
on a GPU cluster:

    LLM_BACKEND     "gemini" (default) or "openai_compat"
    LLM_MODEL       model name, e.g. "gemini-flash-latest" or "qwen3.5:4b"
    LLM_BASE_URL    OpenAI-compatible endpoint (default: local Ollama)
    LLM_API_KEY     API key for the OpenAI-compatible endpoint (local servers ignore it)
    LLM_TIMEOUT     request timeout in seconds (default: 120)
    LLM_EXTRA_BODY  JSON object merged into the request body, for server-specific
                    options such as disabling thinking mode
"""

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.constants import (
    BACKENDS,
    CODE_FENCE_PATTERN,
    DEFAULT_BASE_URL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_TIMEOUT_S,
    GEMINI_BACKEND,
    GEMINI_FALLBACK_API_KEY,
    LOCAL_PLACEHOLDER_API_KEY,
    ROUTER_SYSTEM_PROMPT,
    SEED,
    TEMPERATURE,
    THINK_BLOCK_PATTERN,
    THINKING_OFF_EXTRA_BODY,
)


# Define routing decision schema
class AeroRoutingDecision(BaseModel):
    tool_name: Literal[
        "extract_run_data",
        "get_run_metadata",
        "plot_time_trend",
        "plot_runs_comparison",
        "plot_pressure_distribution",
        "compare_integrated_vs_reported",
        "plot_center_of_pressure",
        "plot_aerodynamic_efficiency",
        "plot_pressure_time_window",
        "unknown",
    ] = Field(
        description="The name of the aerodynamic tool to run based on the user request."
    )
    run_id: int | None = Field(
        default=None,
        description="The RunNo (single integer) extracted from the request if the tool expects a single run_id.",
    )
    run_ids: list[int] | None = Field(
        default=None,
        description="The list of RunNo integers extracted from the request if the tool expects multiple runs.",
    )
    target_alpha: float | None = Field(
        default=None,
        description="The target angle of attack (AOA or Alpha) in degrees, if applicable.",
    )
    target_alphas: list[float] | None = Field(
        default=None,
        description="The list of target angles of attack (AOA or Alpha) in degrees, if applicable.",
    )
    time_start: float | None = Field(
        default=None,
        description="The start time in seconds for time window analysis, if applicable.",
    )
    time_end: float | None = Field(
        default=None,
        description="The end time in seconds for time window analysis, if applicable.",
    )
    output_filename: str | None = Field(
        default=None,
        description="The output file path to save the generated plot to, if applicable.",
    )
    data_files: list[str] | None = Field(
        default=None,
        description="The list of dataset filenames extracted from the request.",
    )


@dataclass
class LLMConfig:
    backend: str
    model: str
    base_url: str = DEFAULT_BASE_URL
    api_key: str | None = None
    timeout: float = DEFAULT_TIMEOUT_S
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> "LLMConfig":
        backend = os.environ.get("LLM_BACKEND", GEMINI_BACKEND).strip().lower()
        if backend not in BACKENDS:
            raise ValueError(
                f"Unknown LLM_BACKEND '{backend}'. Expected one of: {', '.join(BACKENDS)}."
            )

        if backend == GEMINI_BACKEND:
            default_model = DEFAULT_GEMINI_MODEL
            api_key = os.environ.get("GEMINI_API_KEY") or GEMINI_FALLBACK_API_KEY
        else:
            default_model = DEFAULT_LOCAL_MODEL
            api_key = os.environ.get("LLM_API_KEY") or LOCAL_PLACEHOLDER_API_KEY

        extra_body_raw = os.environ.get("LLM_EXTRA_BODY", "").strip()
        try:
            extra_body = json.loads(extra_body_raw) if extra_body_raw else {}
        except json.JSONDecodeError as e:
            raise ValueError(f"LLM_EXTRA_BODY is not valid JSON: {e}") from e
        if not isinstance(extra_body, dict):
            raise ValueError("LLM_EXTRA_BODY must be a JSON object.")

        return cls(
            backend=backend,
            model=os.environ.get("LLM_MODEL") or default_model,
            base_url=os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL,
            api_key=api_key,
            timeout=float(os.environ.get("LLM_TIMEOUT") or DEFAULT_TIMEOUT_S),
            extra_body=extra_body,
        )


@dataclass
class RouterResult:
    decision: AeroRoutingDecision
    raw_text: str
    latency_s: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


def parse_decision(raw_text: str) -> AeroRoutingDecision:
    """Parses a model response into a routing decision.

    Local models sometimes wrap the JSON in reasoning tags or markdown fences even
    with constrained decoding, so those are stripped before parsing.
    """
    text = THINK_BLOCK_PATTERN.sub("", raw_text or "").strip()
    fenced = CODE_FENCE_PATTERN.search(text)
    if fenced:
        text = fenced.group(1).strip()
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    return AeroRoutingDecision.model_validate_json(text)


def apply_thinking_mode(
    extra_body: dict[str, Any], thinking: bool, server: str
) -> dict[str, Any]:
    """Turns thinking on or off in an OpenAI-compatible request body.

    Every known thinking-off option is removed first, so switching server type
    never leaves the other server's option behind.

    Args:
        extra_body: Request options to start from, e.g. parsed from LLM_EXTRA_BODY.
            It is not modified.
        thinking: Whether the model may reason before answering.
        server: Server type, a key of THINKING_OFF_EXTRA_BODY.

    Returns:
        A new request body with the server's thinking-off option set or removed.

    Raises:
        ValueError: If the server type is unknown.
    """
    if server not in THINKING_OFF_EXTRA_BODY:
        raise ValueError(
            f"Unknown server type '{server}'. "
            f"Expected one of: {', '.join(THINKING_OFF_EXTRA_BODY)}."
        )
    body = {
        key: value
        for key, value in extra_body.items()
        if not any(key in options for options in THINKING_OFF_EXTRA_BODY.values())
    }
    if not thinking:
        body.update(THINKING_OFF_EXTRA_BODY[server])
    return body


def _route_gemini(prompt: str, config: LLMConfig) -> tuple[str, int | None, int | None]:
    from google.genai import Client, types

    client = Client(api_key=config.api_key)
    response = client.models.generate_content(
        model=config.model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=AeroRoutingDecision,
            temperature=TEMPERATURE,
            seed=SEED,
            system_instruction=ROUTER_SYSTEM_PROMPT,
        ),
    )
    usage = response.usage_metadata
    return (
        response.text,
        usage.prompt_token_count if usage else None,
        usage.candidates_token_count if usage else None,
    )


def _route_openai_compat(
    prompt: str, config: LLMConfig
) -> tuple[str, int | None, int | None]:
    from openai import OpenAI

    client = OpenAI(
        base_url=config.base_url, api_key=config.api_key, timeout=config.timeout
    )
    response = client.chat.completions.create(
        model=config.model,
        messages=[
            {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=TEMPERATURE,
        seed=SEED,
        # Constrained decoding (supported by Ollama, vLLM, llama.cpp and LM Studio)
        # keeps small models from producing malformed JSON.
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "AeroRoutingDecision",
                "schema": AeroRoutingDecision.model_json_schema(),
            },
        },
        extra_body=config.extra_body or None,
    )
    usage = response.usage
    return (
        response.choices[0].message.content or "",
        usage.prompt_tokens if usage else None,
        usage.completion_tokens if usage else None,
    )


def classify_intent(prompt: str, config: LLMConfig | None = None) -> RouterResult:
    """Classifies a user prompt into a routing decision using the configured backend."""
    config = config or LLMConfig.from_env()
    backend_call = (
        _route_gemini if config.backend == GEMINI_BACKEND else _route_openai_compat
    )

    started = time.perf_counter()
    raw_text, prompt_tokens, completion_tokens = backend_call(prompt, config)
    latency_s = time.perf_counter() - started

    return RouterResult(
        decision=parse_decision(raw_text),
        raw_text=raw_text,
        latency_s=latency_s,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
