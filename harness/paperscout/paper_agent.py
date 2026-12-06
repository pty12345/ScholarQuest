import asyncio
from collections import Counter
import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import uuid
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Optional

import httpx
from openai import APIConnectionError, APITimeoutError, OpenAI

import env_config  # noqa: F401
from utils import (
    Paper,
    PaperPool,
    PaperSearchV2Client,
    httpx_request_with_retry,
    parse_year_month_str,
    paper_overlaps_year_month_range,
)
from runtime_io import atomic_write_json, trust_environment_for_url
from interaction_trace import InteractionTrace, jsonable
from model_compat import (
    parse_tool_message,
    parse_gemini_default_api_message,
    FALLBACK_PARSER_VERSION,
    TOOL_PARSE_RETRIES_ENV,
)
from paper_context import ContextConfig, PaperContext, build_paper_context
from planner_state import (
    PlannerStateSnapshot,
    StateConfig,
    StructuredIntent,
    build_planner_state_snapshot,
)
from workflow_policy import (
    AdaptiveQueryCallQuotaConfig,
    PROVIDER_CONNECTION_RETRY_REASON,
    PROVIDER_GRAMMAR_RETRY_REASON,
    PROVIDER_RETRY_REASONS,
    QueryCallQuotaConfig,
    WorkflowConfig,
)


PAPERSEARCH_V2_SYSTEM_PROMPT = "You are a research agent. Your goal is to find papers relevant to the User Query."
CANDIDATE_FUNNEL_SCHEMA_VERSION = 1
SELECTOR_EVENT_SCHEMA_VERSION = 1


def publication_date_instruction(from_month, to_month):
    if from_month is None and to_month is None:
        return ("**Publication date:** no start/end month filter is applied "
                "(search API and local filtering use the full range returned by the server).")
    parts = []
    if from_month is not None:
        parts.append(f"on or after **{from_month}** (inclusive)")
    if to_month is not None:
        parts.append(f"on or before **{to_month}** (inclusive)")
    joined = " and ".join(parts)
    return f"**Publication date:** retrieved papers should be {joined}, using API month range plus arXiv id / year overlap when refining results."


async def gather_checked(*tasks):
    results = await asyncio.gather(*tasks, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results

PAPERSEARCH_V2_USER_PROMPT = """### User Query
{user_query}

### History Actions
{history_actions}

### Paper List
{paper_list}

### Instructions
Analyze the **Paper List** and **History Actions** to determine the next set of actions. Enclose your analysis of the state and decision logic within `<analysis>...</analysis>` tags.
**You support parallel tool calling.** You should output multiple tool calls in a single step if several independent actions are valuable at the current state.
**Attend to the history actions and avoid repeating the same search query or expanding the same paper.**
{date_range_instruction}

### Output Format
<analysis>
[Your analysis of the current state and decision logic...]
</analysis>
<tool_call>
[Tool call 1]
</tool_call>
<tool_call>
[Tool call 2]
</tool_call>
...
"""

def adapt_system_prompt(prompt, mode="legacy"):
    if mode != "native_strict_v1":
        return prompt
    return prompt + (
        " You have no access to a paper database or search results except through the provided functions."
        " Never invent or state paper titles, citations, abstracts, summaries, search results, or tool results."
        " Every response must call at least one provided function and contain no assistant prose."
    )


def adapt_prompt_format(prompt, mode="legacy"):
    if mode == "legacy":
        return prompt
    if mode == "required_json_v1":
        from planner_guard import json_tool_prompt
        return json_tool_prompt(prompt)
    if mode not in {"native_v1", "native_strict_v1"}:
        raise ValueError("Unsupported planner prompt format")
    body, separator, _ = prompt.partition("### Output Format")
    if not separator:
        raise ValueError("Missing output-format section")
    if mode == "native_strict_v1":
        body = body.replace(
            "Enclose your analysis of the state and decision logic within `<analysis>...</analysis>` tags.\n",
            "Reason internally about the state and decision logic; do not print that analysis.\n",
        )
        return body + """### Required Action
Call one or more of the provided API functions now.
Every response must contain at least one native function tool_call and no assistant prose.
Never claim that a search or expansion happened before its function is executed.
Never provide paper titles, citations, abstracts, summaries, search results, or tool results yourself.
Do not print XML actions, function names, or argument objects in assistant content.
Use search with exactly one nonempty query string, or expand with exactly one nonempty paper_id string.
"""
    return body + """### Output Format
Use the API's native function tool_calls for every search and expand action.
Do not print XML tool actions, function names or argument objects in assistant content.
Call search with a nonempty query string, or expand with a nonempty paper_id string, using the provided schemas.
You may include your state analysis in assistant content within <analysis>...</analysis> tags, but actions must be native tool_calls.
"""


def _optional_year_month_cli(raw: Optional[str]) -> tuple[Optional[str], Optional[tuple[int, int]]]:
    if raw is None:
        return None, None
    s = str(raw).strip()
    if not s or s.lower() == "none":
        return None, None
    y, m = parse_year_month_str(s)
    return s, (y, m)


PAPERSEARCH_V2_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Search for relevant papers with the hybrid retrieval API.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "A single search query in natural language or keywords. "
                            "Must differ from all history queries."
                        ),
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "expand",
            "description": (
                "Expand from an existing paper by merging its citations and references to surface more related works."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "paper_id": {
                        "type": "string",
                        "description": "The paper identifier of a paper already present in the current paper list.",
                    }
                },
                "required": ["paper_id"],
            },
        },
    },
]


def call_openai_chat(
    model_name: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str,
    api_base: str,
    *,
    tools: Optional[list[dict[str, Any]]] = None,
    tool_choice: Optional[Any] = None,
    trace_callback: Optional[Callable[[str, dict[str, Any]], None]] = None,
):
    kwargs: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": float(os.getenv("PAPER_AGENT_V2_TEMPERATURE", "0.1")),
    }
    if not math.isfinite(kwargs["temperature"]) or not 0 <= kwargs["temperature"] <= 2:
        raise ValueError("Planner temperature must be finite and between 0 and 2")
    # Explicit decoding seed for full-run repeats; legacy requests omit it.
    planner_seed = os.getenv("PAPER_AGENT_V2_PLANNER_SEED")
    if planner_seed is not None:
        if not planner_seed.isdecimal() or not 0 <= int(planner_seed) < 2**32:
            raise ValueError("Planner seed must be an integer between 0 and 2**32-1")
        kwargs["seed"] = int(planner_seed)
    if tools is not None:
        kwargs["tools"] = tools
    if tool_choice is not None:
        kwargs["tool_choice"] = tool_choice
    # Opt-in provider compatibility only; omit the field for existing runs.
    enable_thinking = os.getenv("PAPER_AGENT_V2_ENABLE_THINKING")
    if enable_thinking is not None and enable_thinking.strip().lower() != "provider-default":
        normalized = enable_thinking.strip().lower()
        if normalized not in {"true", "false"}:
            raise ValueError("PAPER_AGENT_V2_ENABLE_THINKING must be true, false or provider-default")
        thinking_format = os.getenv("PAPER_AGENT_V2_THINKING_FORMAT", "provider")
        if thinking_format == "provider":
            kwargs["extra_body"] = {"enable_thinking": normalized == "true"}
        elif thinking_format in {"mimo", "deepseek", "thinking_type"}:
            kwargs["extra_body"] = {"thinking": {"type": "enabled" if normalized == "true" else "disabled"}}
        elif thinking_format == "minimax":
            kwargs["extra_body"] = {"thinking": {"type": "adaptive" if normalized == "true" else "disabled"}}
        elif thinking_format == "chat_template_kwargs":
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": normalized == "true"}}
        else:
            raise ValueError("PAPER_AGENT_V2_THINKING_FORMAT must be provider, mimo, deepseek, thinking_type, minimax or chat_template_kwargs")

    from planner_guard import GUARD, GUARD_ENV, MAX_TOKENS_ENV, HTTP_RETRIES_ENV
    guard = os.getenv(GUARD_ENV)
    if guard is not None and guard != GUARD:
        raise ValueError("Unsupported planner guard")
    max_tokens = os.getenv(MAX_TOKENS_ENV, "1024" if guard else None)
    if max_tokens is not None:
        limit = int(max_tokens)
        if not 1 <= limit <= 8192:
            raise ValueError("Planner max_tokens must be between 1 and 8192")
        kwargs["max_tokens"] = limit
    timeout = float(os.getenv("PAPER_AGENT_V2_PLANNER_TIMEOUT", "60"))
    http_retries = int(os.getenv(HTTP_RETRIES_ENV, "0" if guard else "1"))
    if not math.isfinite(timeout) or timeout <= 0 or not 0 <= http_retries <= 2:
        raise ValueError("Invalid planner timeout or HTTP retry limit")
    if trace_callback:
        trace_callback("planner_request", {
            "api_base": api_base, "request": kwargs,
            "client_options": {"timeout_seconds": timeout, "max_retries": http_retries},
        })
    started = time.perf_counter()
    try:
        with OpenAI(
            api_key=api_key, base_url=api_base,
            http_client=httpx.Client(trust_env=trust_environment_for_url(api_base)),
            timeout=timeout, max_retries=http_retries,
        ) as client:
            response = client.chat.completions.create(**kwargs)
    except Exception as exc:
        if trace_callback:
            trace_callback("planner_error", {
                "error_type": type(exc).__name__, "error": str(exc),
                "status_code": getattr(exc, "status_code", None),
                "response_body": getattr(exc, "body", None),
                "duration_seconds": time.perf_counter() - started,
            })
        raise
    if trace_callback:
        trace_callback("planner_response", {
            "response": jsonable(response),
            "duration_seconds": time.perf_counter() - started,
        })
    return response


def _normalize_provider_retry_policy(policy: Optional[dict[str, Any]]) -> dict[str, Any]:
    if policy is None:
        return {
            "retryable_reasons": [],
            "max_retries": 0,
            "backoff_seconds": [],
            "request_unchanged": True,
        }
    if not isinstance(policy, dict):
        raise TypeError("Provider retry policy must be a dictionary")
    expected = {
        "retryable_reasons", "max_retries", "backoff_seconds", "request_unchanged",
    }
    if set(policy) != expected:
        raise ValueError("Provider retry policy has unexpected fields")
    reasons = policy.get("retryable_reasons")
    retries = policy.get("max_retries")
    backoff = policy.get("backoff_seconds")
    if (type(retries) is not int or not 0 <= retries <= 5
            or not isinstance(backoff, list) or len(backoff) != retries
            or any(type(delay) not in (int, float) or not math.isfinite(delay) or delay < 0
                   for delay in backoff)
            or policy.get("request_unchanged") is not True):
        raise ValueError("Provider retry policy is invalid")
    expected_reasons = list(PROVIDER_RETRY_REASONS) if retries else []
    if reasons != expected_reasons:
        raise ValueError("Provider retry policy has invalid retryable reasons")
    return {
        "retryable_reasons": list(reasons),
        "max_retries": retries,
        "backoff_seconds": [float(delay) for delay in backoff],
        "request_unchanged": True,
    }


def _is_retryable_grammar_compile_timeout(exc: Exception) -> bool:
    if getattr(exc, "status_code", None) != 400:
        return False
    body = getattr(exc, "body", None)
    try:
        body_text = json.dumps(body, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        body_text = str(body)
    detail = (str(exc) + "\n" + body_text).lower()
    return (
        "grammar validation or compilation failed" in detail
        and "sandbox grammar compile timed out" in detail
    )


def _provider_retry_reason(exc: Exception) -> Optional[str]:
    """Classify only the two explicitly registered provider failures."""
    if _is_retryable_grammar_compile_timeout(exc):
        return PROVIDER_GRAMMAR_RETRY_REASON
    # APITimeoutError subclasses APIConnectionError in the OpenAI SDK.  It is
    # deliberately excluded: v9 recovers connection-establishment/transport
    # failures only, without changing the registered per-request timeout.
    if isinstance(exc, APIConnectionError) and not isinstance(exc, APITimeoutError):
        return PROVIDER_CONNECTION_RETRY_REASON
    return None


def request_planner_turn(*, model_name, system_prompt, user_prompt, api_key, api_base,
                         tools, tool_parser, tool_parse_retries, logger, trace=None,
                         step_idx=None, planner_semaphore=None, tool_choice="required",
                         provider_retry_policy=None):
    """Shared by the real agent and paid preflight; never execute partial tools."""
    from planner_guard import GUARD, GUARD_ENV, request_bounded_native_turn
    retry_policy = _normalize_provider_retry_policy(provider_retry_policy)
    guard = os.getenv(GUARD_ENV)
    if guard is not None:
        if retry_policy["max_retries"]:
            raise ValueError("Bounded planner guard does not support provider grammar retries")
        if tool_choice != "required":
            raise ValueError("Bounded planner guard does not support named tool_choice")
        if guard != GUARD or tool_parser != "native" or tool_parse_retries != 0:
            raise ValueError("Bounded planner guard requires the native parser and no text-parser retries")
        return request_bounded_native_turn(chat=call_openai_chat, model_name=model_name,
                   system_prompt=system_prompt, user_prompt=user_prompt, api_key=api_key,
                   api_base=api_base, tools=tools, logger=logger, trace=trace,
                   step_idx=step_idx, planner_semaphore=planner_semaphore)
    if not 0 <= tool_parse_retries <= 2:
        raise ValueError("Tool parse retries must be between 0 and 2")
    if tool_parse_retries and tool_parser != FALLBACK_PARSER_VERSION:
        raise ValueError("Tool parse retries require the explicit v2 parser")
    request_prompt = user_prompt
    for planner_attempt in range(tool_parse_retries + 1):
        try:
            with planner_semaphore if planner_semaphore is not None else nullcontext():
                if trace is not None and trace.ended:
                    raise RuntimeError("Attempt ended while waiting for a planner slot; request not sent")
                for provider_attempt in range(retry_policy["max_retries"] + 1):
                    if trace is not None and trace.ended:
                        raise RuntimeError(
                            "Attempt ended before a provider retry; request not sent"
                        )
                    trace_callback = None
                    if trace is not None:
                        def trace_callback(event, payload, semantic_attempt=planner_attempt,
                                           actual_attempt=provider_attempt):
                            if tool_parser == FALLBACK_PARSER_VERSION:
                                payload = {**payload, "planner_attempt": semantic_attempt}
                            if retry_policy["max_retries"]:
                                payload = {
                                    **payload,
                                    "provider_attempt": actual_attempt,
                                    "provider_retry_limit": retry_policy["max_retries"],
                                }
                            trace.write(event, step_idx=step_idx, **payload)
                    try:
                        response = call_openai_chat(
                            model_name=model_name, system_prompt=system_prompt,
                            user_prompt=request_prompt, api_key=api_key, api_base=api_base,
                            tools=tools, tool_choice=tool_choice, trace_callback=trace_callback,
                        )
                        break
                    except Exception as exc:
                        retry_reason = _provider_retry_reason(exc)
                        can_retry = (
                            provider_attempt < retry_policy["max_retries"]
                            and retry_reason in retry_policy["retryable_reasons"]
                            and (trace is None or not trace.ended)
                        )
                        if not can_retry:
                            raise
                        delay = retry_policy["backoff_seconds"][provider_attempt]
                        if trace is not None:
                            retry_payload = {
                                "provider_attempt": provider_attempt,
                                "next_provider_attempt": provider_attempt + 1,
                                "provider_retry_limit": retry_policy["max_retries"],
                                "delay_seconds": delay,
                                "reason": retry_reason,
                                "request_unchanged": True,
                                "error_type": type(exc).__name__,
                                "status_code": getattr(exc, "status_code", None),
                            }
                            if tool_parser == FALLBACK_PARSER_VERSION:
                                retry_payload["planner_attempt"] = planner_attempt
                            trace.write(
                                "planner_provider_retry",
                                step_idx=step_idx,
                                **retry_payload,
                            )
                        logger.warning(
                            "Retryable provider failure (%s); retry %d/%d after %.1fs",
                            retry_reason,
                            provider_attempt + 1,
                            retry_policy["max_retries"],
                            delay,
                        )
                        time.sleep(delay)
        except Exception as exc:
            logger.info("Failed to get next turn message: %s", exc)
            raise RuntimeError(f"Planner request failed: {exc}") from exc
        try:
            if not response.choices:
                raise ValueError("Planner returned no choices")
            msg = response.choices[0].message
            calls, source = parse_tool_message(msg, tool_parser)
            if (not calls and tool_parser == "native"
                    and model_name == "gemini-3.1-pro-preview"):
                calls, source = parse_gemini_default_api_message(msg)
            if tool_parser == FALLBACK_PARSER_VERSION and not calls:
                raise ValueError("Planner returned no tool calls although a tool call was required")
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            if tool_parser != FALLBACK_PARSER_VERSION:
                raise
            retry = planner_attempt < tool_parse_retries
            if trace is not None:
                trace.write("tool_parse_error", step_idx=step_idx, parser=tool_parser,
                            planner_attempt=planner_attempt, error_type=type(exc).__name__,
                            error=str(exc), retry_scheduled=retry)
            if not retry:
                raise ValueError("Tool parsing failed after " + str(planner_attempt + 1)
                                 + " planner attempts: " + str(exc)) from exc
            if trace is not None:
                trace.write("planner_format_retry", step_idx=step_idx,
                            planner_attempt=planner_attempt + 1, reason=str(exc))
            logger.warning("Tool format invalid; retry %d/%d within the same round: %s",
                           planner_attempt + 1, tool_parse_retries, exc)
            request_prompt = user_prompt + (
                "\n\n### Tool Format Correction\n"
                "The previous response could not be executed: " + str(exc) + ".\n"
                "No tools from that response were executed; the paper pool and history are unchanged.\n"
                "Return actions using the API's native function tool_calls and the provided schemas. "
                "Do not print XML tool actions or malformed JSON in assistant content. "
                "Use search with exactly one nonempty query string, or expand with exactly one "
                "nonempty paper_id string. Follow the original query and publication constraints."
            )
            continue
        if calls and source != "native":
            if trace is not None:
                trace.write("tool_parse", step_idx=step_idx, parser=tool_parser,
                            planner_attempt=planner_attempt, source=source,
                            normalized_tool_calls=jsonable(calls))
            logger.info("Parsed %d tool calls using %s; raw SDK response retained", len(calls), source)
        return msg, calls, planner_attempt, source


class PaperSearchV2Agent:
    def __init__(self, logger: logging.Logger, *args, **kwargs):
        self.logger = logger
        self.thought_log_path = kwargs.get("thought_log_path")
        self.interaction_log_path = kwargs.get("interaction_log_path")
        self.interaction_trace: Optional[InteractionTrace] = None
        self.prompt_format = kwargs.get("prompt_format", os.getenv("PAPER_AGENT_V2_PROMPT_FORMAT", "legacy"))
        if self.prompt_format not in {"legacy", "native_v1", "native_strict_v1", "required_json_v1"}:
            raise ValueError("Unsupported planner prompt format")
        self._active_step_idx: Optional[int] = None
        self.context_config = kwargs.get("context_config")
        if self.context_config is not None and not isinstance(self.context_config, ContextConfig):
            raise TypeError("context_config must be a ContextConfig")
        self.state_config = kwargs.get("state_config")
        self.intent_state = kwargs.get("intent_state")
        if self.state_config is not None and not isinstance(self.state_config, StateConfig):
            raise TypeError("state_config must be a StateConfig")
        if self.state_config is not None and not isinstance(self.intent_state, StructuredIntent):
            raise TypeError("State experiments require a validated StructuredIntent for every arm")
        if self.state_config is None and self.intent_state is not None:
            raise ValueError("intent_state requires an explicit state_config")
        self.paper_pool = PaperPool(max_abstract_words=int(os.getenv("PAPER_AGENT_V2_DISPLAY_ABSTRACT_WORDS", "160")))
        self._paper_pool_lock = threading.RLock()
        self.ordered_paper_ids: list[str] = []
        self.history_search_queries: dict[str, int] = {}
        self.history_actions: list[tuple[str, str]] = []
        self.user_query = ""
        self.steps: list[dict[str, Any]] = []

        self.max_steps = int(kwargs.get("max_steps", os.getenv("PAPER_AGENT_V2_MAX_STEPS", "15")))
        self.max_parallel_calls = int(kwargs.get("max_parallel_calls", os.getenv("PAPER_AGENT_V2_MAX_PARALLEL_CALLS", "5")))
        workflow_config = kwargs.get("workflow_config")
        if workflow_config is not None and not isinstance(
            workflow_config,
            (WorkflowConfig, QueryCallQuotaConfig, AdaptiveQueryCallQuotaConfig),
        ):
            raise TypeError(
                "workflow_config must be a WorkflowConfig, QueryCallQuotaConfig, "
                "or AdaptiveQueryCallQuotaConfig"
            )
        self.workflow_config_explicit = workflow_config is not None
        self.workflow_config = (workflow_config or WorkflowConfig("W2")).validate(self.max_steps)
        self.suppressed_termination_checks: list[dict[str, Any]] = []
        self.reward_top_k = kwargs.get("reward_top_k", 3)
        self.search_cost = kwargs.get("search_cost", 0.0)
        self.expand_cost = kwargs.get("expand_cost", 0.0)
        self.min_candidate_score = kwargs.get("min_candidate_score", 0.0)
        self.target_paper = kwargs.get("target_paper", 500)
        self.max_tolerance = int(kwargs.get("max_tolerance", os.getenv("PAPER_AGENT_V2_MAX_TOLERANCE", "5")))
        if min(self.max_steps, self.max_parallel_calls, self.max_tolerance) < 1:
            raise ValueError("Step, parallel-call and tolerance limits must be positive")
        self.search_top_k = kwargs.get("search_top_k", 10)
        self.search_source = kwargs.get("search_source", os.getenv("PAPER_AGENT_V2_SEARCH_SOURCE", "local_db")).strip()
        if self.search_source not in {"local_db", "google"}:
            raise ValueError("PAPER_AGENT_V2_SEARCH_SOURCE must be either 'local_db' or 'google'")
        _fetch_mult = int(os.getenv("PAPER_AGENT_V2_SEARCH_FETCH_MULT", "4"))
        self.search_api_limit = int(
            kwargs.get(
                "search_api_limit",
                min(100, max(40, self.search_top_k * _fetch_mult)),
            )
        )
        self.search_max_to_score = int(kwargs.get("search_max_to_score", self.search_api_limit))
        self.paper_from_month, self._paper_from_ym = _optional_year_month_cli(
            kwargs.get("paper_from_month", os.getenv("PAPER_AGENT_V2_PAPER_FROM"))
        )
        self.paper_to_month, self._paper_to_ym = _optional_year_month_cli(
            kwargs.get("paper_to_month", os.getenv("PAPER_AGENT_V2_PAPER_TO"))
        )
        self.citations_limit = kwargs.get("citations_limit", 30)
        self.references_limit = kwargs.get("references_limit", -1)
        self.tool_schemas = PAPERSEARCH_V2_TOOL_SCHEMAS

        _ps_api_key = kwargs.get("paper_search_api_key", os.getenv("PAPER_SEARCH_V2_API_KEY"))
        _ps_base = kwargs.get("paper_search_base_url", os.getenv("PAPER_SEARCH_V2_BASE_URL"))
        self.client = PaperSearchV2Client(
            base_url=_ps_base,
            timeout=30.0,
            api_key=_ps_api_key,
            request_semaphore=kwargs.get("search_semaphore"),
            detail_semaphore=kwargs.get("detail_semaphore"),
        )
        self.selector_client = httpx.AsyncClient(
            timeout=float(os.getenv("PAPER_AGENT_V2_SELECTOR_TIMEOUT", "60")),
            trust_env=trust_environment_for_url(kwargs.get("selector_url", os.getenv("PAPER_AGENT_V2_SELECTOR_URL", "http://localhost:8993/classify"))),
        )
        self._selector_semaphore = kwargs.get("selector_semaphore")
        if self._selector_semaphore is None:
            self._selector_semaphore = asyncio.Semaphore(max(1, int(os.getenv("PAPER_AGENT_V2_SELECTOR_CONCURRENCY", "8"))))
        # Keep timed-out, still-running SDK threads within the global cap too.
        self._planner_semaphore = kwargs.get("planner_semaphore")
        self.selector_abstract_words = int(os.getenv("PAPER_AGENT_V2_SELECTOR_ABSTRACT_WORDS", "400"))

        self.model_name = kwargs.get("model_name", os.getenv("PAPER_AGENT_V2_MODEL_NAME", "Qwen3-4b-instruct"))
        self.tool_parser = kwargs.get("tool_parser", os.getenv("PAPER_AGENT_V2_TOOL_PARSER", "native"))
        self.planner_guard = os.getenv("PAPER_AGENT_V2_PLANNER_GUARD")
        if self.tool_parser not in {"native", "native_or_text_v1", FALLBACK_PARSER_VERSION}:
            raise ValueError("Unsupported planner tool parser")
        self.tool_parse_retries = int(kwargs.get("tool_parse_retries", os.getenv(
            TOOL_PARSE_RETRIES_ENV, "2" if self.tool_parser == FALLBACK_PARSER_VERSION else "0")))
        if not 0 <= self.tool_parse_retries <= 2:
            raise ValueError("Tool parse retries must be between 0 and 2")
        if self.tool_parse_retries and self.tool_parser != FALLBACK_PARSER_VERSION:
            raise ValueError("Tool parse retries require the explicit v2 parser")
        self.api_key = kwargs.get("api_key", os.getenv("PAPER_AGENT_V2_API_KEY", self.model_name))
        self.api_base = kwargs.get("api_base", os.getenv("PAPER_AGENT_V2_API_BASE", "http://localhost:8998/v1"))
        self.selector_url = kwargs.get("selector_url", os.getenv("PAPER_AGENT_V2_SELECTOR_URL", "http://localhost:8993/classify"))
        self.selector_model_name = kwargs.get(
            "selector_model_name", os.getenv("PAPER_AGENT_V2_SELECTOR_MODEL", "selector")
        )

        prompt_path = Path(__file__).resolve().parent / "agent_prompt.json"
        with open(prompt_path, "r", encoding="utf-8") as f:
            self.prompts = json.load(f)

    async def close(self) -> None:
        await self.selector_client.aclose()
        await self.client.close()

    def _format_history_actions(self) -> str:
        if not self.history_actions:
            return "None"

        lines: list[str] = []
        for action, value in self.history_actions:
            if action == "search":
                lines.append(f"[Search] {value}")
            elif action == "expand":
                lines.append(f"[Expand] {value}")
            else:
                raise ValueError(f"Invalid action: {action}")
        return "\n".join(lines)

    def _date_range_instruction(self) -> str:
        return publication_date_instruction(self.paper_from_month, self.paper_to_month)

    @staticmethod
    def _clean_user_prompt(user_prompt: str) -> str:
        return re.sub(r"[\u200b\u200c\u200d\uFEFF\u00A0]", " ", user_prompt)

    def _build_paper_context(self, query_id=None) -> PaperContext:
        with self._paper_pool_lock:
            view = build_paper_context(
                self.paper_pool.select_display_entries(), has_papers=bool(self.paper_pool.papers),
                max_abstract_words=self.paper_pool.max_abstract_words, config=self.context_config,
                query_id=query_id, round_index=self._active_step_idx or 0,
            )
        # Match the exact text sent after the existing prompt whitespace cleanup.
        return replace(view, text=self._clean_user_prompt(view.text))

    def _build_planner_state(self, user_query: str,
                             paper_context: PaperContext) -> PlannerStateSnapshot:
        if self.state_config is None or self.intent_state is None:
            raise RuntimeError("Planner state snapshots require an explicit State configuration")
        snapshot = build_planner_state_snapshot(
            config=self.state_config,
            user_query=user_query,
            paper_context=paper_context.text,
            history_actions=self._format_history_actions(),
            runtime_history_action_count=len(self.history_actions),
            intent=self.intent_state,
            date_range_instruction=self._date_range_instruction(),
        )
        return replace(snapshot, prompt=self._clean_user_prompt(snapshot.prompt))

    def _get_next_turn_message(self, user_query: str, *, paper_context: Optional[PaperContext] = None,
                               planner_state: Optional[PlannerStateSnapshot] = None,
                               tool_schemas: Optional[list[dict[str, Any]]] = None,
                               tool_choice: Any = "required", required_tool_name: Optional[str] = None,
                               no_tool_contract_retries: int = 0,
                               provider_retry_policy: Optional[dict[str, Any]] = None):
        system_prompt = adapt_system_prompt(PAPERSEARCH_V2_SYSTEM_PROMPT, self.prompt_format)
        if self.state_config is not None:
            if planner_state is None:
                if paper_context is None:
                    paper_context = self._build_paper_context()
                planner_state = self._build_planner_state(user_query, paper_context)
            user_prompt = planner_state.prompt
        else:
            if planner_state is not None:
                raise ValueError("planner_state is valid only for an explicit State experiment")
            user_prompt = PAPERSEARCH_V2_USER_PROMPT.format(
                user_query=user_query,
                paper_list=paper_context.text if paper_context is not None else self._build_paper_context().text,
                history_actions=self._format_history_actions(),
                date_range_instruction=self._date_range_instruction(),
            )
        user_prompt = self._clean_user_prompt(user_prompt)

        user_prompt = adapt_prompt_format(user_prompt, self.prompt_format)

        if type(no_tool_contract_retries) is not int or not 0 <= no_tool_contract_retries <= 4:
            raise ValueError("No-tool contract retries must be an integer between 0 and 4")
        if no_tool_contract_retries and required_tool_name not in {"search", "expand"}:
            raise ValueError("No-tool contract retries require one registered tool name")

        request_prompt = user_prompt
        for contract_attempt in range(no_tool_contract_retries + 1):
            msg, calls, attempt, _ = request_planner_turn(
                model_name=self.model_name, system_prompt=system_prompt, user_prompt=request_prompt,
                api_key=self.api_key, api_base=self.api_base,
                tools=self.tool_schemas if tool_schemas is None else tool_schemas,
                tool_parser=self.tool_parser, tool_parse_retries=self.tool_parse_retries,
                logger=self.logger, trace=self.interaction_trace, step_idx=self._active_step_idx,
                planner_semaphore=self._planner_semaphore,
                tool_choice=tool_choice,
                provider_retry_policy=provider_retry_policy,
            )
            self._selected_planner_attempt = attempt
            if calls:
                if contract_attempt:
                    self._trace_event(
                        "workflow_contract_recovered",
                        contract_attempt=contract_attempt + 1,
                        required_tool_name=required_tool_name,
                        tool_call_count=len(calls),
                    )
                return msg, calls

            retry_scheduled = contract_attempt < no_tool_contract_retries
            self._trace_event(
                "workflow_contract_violation",
                contract_attempt=contract_attempt + 1,
                required_tool_name=required_tool_name,
                violation="no_tool_calls",
                retry_scheduled=retry_scheduled,
                retry_limit=no_tool_contract_retries,
            )
            if not retry_scheduled:
                return msg, calls
            unchanged_state = ("visible task state" if self.state_config is not None
                               else "paper pool and action history")
            request_prompt = user_prompt + (
                "\n\n### Harness Action Contract Correction\n"
                "The preceding response for this unchanged round returned no executable "
                "native function tool_calls. No tool was executed; the " + unchanged_state
                + " is unchanged. This registered round is " + str(required_tool_name)
                + "-only. Return between 1 and 5 native " + str(required_tool_name)
                + " function tool_calls now. Do not answer with prose and do not request "
                "another tool.\n"
            )
        raise AssertionError("Unreachable workflow contract retry state")

    def _executed_workflow_call_counts(self) -> tuple[int, int]:
        calls = [call for step in self.steps for call in step.get("tool_calls", [])]
        return (
            sum(call.get("name") == "search" for call in calls),
            sum(call.get("name") == "expand" for call in calls),
        )

    def _workflow_round_state(self, step_idx: int) -> dict[str, Any]:
        if isinstance(
            self.workflow_config,
            (QueryCallQuotaConfig, AdaptiveQueryCallQuotaConfig),
        ):
            search_calls, expand_calls = self._executed_workflow_call_counts()
            return self.workflow_config.round_state(
                step_idx,
                self.max_steps,
                executed_search_calls=search_calls,
                executed_expand_calls=expand_calls,
            )
        return self.workflow_config.round_state(step_idx, self.max_steps)

    def _workflow_settings(self) -> dict[str, Any]:
        return self.workflow_config.to_dict(self.max_steps)

    def _workflow_quota_state(self) -> Optional[dict[str, Any]]:
        if not isinstance(
            self.workflow_config,
            (QueryCallQuotaConfig, AdaptiveQueryCallQuotaConfig),
        ):
            return None
        search_calls, expand_calls = self._executed_workflow_call_counts()
        return self.workflow_config.quota_state(search_calls, expand_calls)

    def _workflow_tool_schemas(self, round_state: dict[str, Any]) -> list[dict[str, Any]]:
        allowed = set(round_state["allowed_tools"])
        schemas = [schema for schema in self.tool_schemas
                   if schema.get("function", {}).get("name") in allowed]
        if len(schemas) != len(allowed):
            raise RuntimeError("Workflow references a tool without a registered schema")
        return schemas

    @staticmethod
    def _tool_call_names(tool_calls: list) -> list[str]:
        return [str(getattr(getattr(call, "function", None), "name", "")) for call in tool_calls]

    def _validate_workflow_tool_calls(self, tool_calls: list, round_state: dict[str, Any]) -> None:
        allowed = set(round_state["allowed_tools"])
        disallowed = [name for name in self._tool_call_names(tool_calls) if name not in allowed]
        if disallowed:
            self._trace_event(
                "workflow_violation",
                workflow=round_state,
                disallowed_tools=disallowed,
                proposed_tool_calls=jsonable(tool_calls),
            )
            raise ValueError(
                f"Planner returned tools outside the {round_state['condition']} round policy: {disallowed}"
            )

    def _workflow_summary(self) -> dict[str, Any]:
        calls = [call for step in self.steps for call in step.get("tool_calls", [])]
        summary = {
            **self._workflow_settings(),
            "completed_rounds": len(self.steps),
            "executed_search_calls": sum(call.get("name") == "search" for call in calls),
            "executed_expand_calls": sum(call.get("name") == "expand" for call in calls),
            "suppressed_termination_checks": list(self.suppressed_termination_checks),
        }
        quota_state = self._workflow_quota_state()
        if quota_state is not None:
            summary["call_quota_final"] = quota_state
            summary["call_quota_satisfied"] = quota_state["exhausted"]
        return summary

    def _ordered_ranked_entries(self):
        return list(reversed(self.paper_pool.ranked_papers))

    def _build_save_items(self) -> dict[str, Any]:
        ranked_entries = self._ordered_ranked_entries()
        save_items: dict[str, Any] = {
            "ordered_ids": list(self.ordered_paper_ids),
            "sorted_ids": [entry.paper.paper_id for entry in ranked_entries],
            "details": {},
        }

        for entry in ranked_entries:
            paper = entry.paper
            save_items["details"][paper.paper_id] = {
                "paper_id": paper.paper_id,
                "raw_paper_id": paper.raw_paper_id,
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "abstract": paper.abstract,
                "authors": paper.authors,
                "year": paper.year,
                "score": entry.score,
                "source": entry.source,
                "origin": entry.origin,
                "expand": entry.expand,
            }
        return save_items

    @staticmethod
    def _normalize_tool_argument(value: Any) -> str:
        return str(value).strip() if value is not None else ""

    @staticmethod
    def _normalize_thought_text(content: Optional[str]) -> str:
        if not content:
            return "None"
        return content.strip() or "None"

    def _summarize_tool_calls(self, tool_calls: Optional[list]) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        for tool_call in tool_calls or []:
            raw_arguments = getattr(tool_call.function, "arguments", "")
            try:
                arguments = json.loads(raw_arguments) if raw_arguments else {}
            except Exception:
                arguments = {"raw_arguments": raw_arguments}
            summaries.append(
                {
                    "name": tool_call.function.name,
                    "arguments": arguments,
                }
            )
        return summaries

    def _write_thought_log(
        self,
        step_idx: int,
        thought_text,
        tool_call_summaries: list[dict[str, Any]],
    ) -> None:
        if not self.thought_log_path:
            return

        # print(thought_text)
        # exit(0)

        lines = [
            f"==================== Step {step_idx + 1} ====================",
            "[Assistant Reply]",
            thought_text,
            "",
            "[Tool Calls]",
        ]
        if tool_call_summaries:
            for idx, tool_call in enumerate(tool_call_summaries, start=1):
                lines.append(f"{idx}. {tool_call['name']}: {json.dumps(tool_call['arguments'], ensure_ascii=False)}")
        else:
            lines.append("None")
        lines.extend(["", ""])

        with open(self.thought_log_path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines))

    async def _execute_tool_calls(self, tool_calls: list, **kwargs) -> tuple[float, list[dict[str, Any]]]:
        tasks = []
        summaries: list[dict[str, Any]] = []
        seen_search_queries: set[str] = set()
        seen_expand_ids: set[str] = set()
        parsed_calls = []
        # Validate the entire batch before creating coroutines, so a malformed
        # later call cannot leak unawaited work from an earlier valid call.
        for call_index, tool_call in enumerate(tool_calls):
            try:
                tool_args = json.loads(tool_call.function.arguments)
            except Exception as exc:
                raise ValueError("Planner returned invalid JSON tool arguments") from exc
            if not isinstance(tool_args, dict):
                raise ValueError("Planner tool arguments must be a JSON object")
            if tool_call.function.name not in {"search", "expand"}:
                raise ValueError(f"Unknown planner tool: {tool_call.function.name}")
            argument_name = "query" if tool_call.function.name == "search" else "paper_id"
            value = self._normalize_tool_argument(tool_args.get(argument_name))
            if not value:
                raise ValueError(f"{tool_call.function.name} tool requires a nonempty {argument_name}")
            parsed_calls.append((call_index, getattr(tool_call, "id", None), tool_call.function.name, value))

        for call_index, call_id, tool_name, value in parsed_calls:
            if tool_name == "search":
                query = value
                if query:
                    if query in seen_search_queries:
                        self.logger.info("Skip duplicated search tool call in the same step: %s", query)
                        self._trace_event("tool_skipped", call_index=call_index, tool_call_id=call_id,
                                          name=tool_name, arguments={"query": query}, reason="duplicate_within_round")
                        continue
                    seen_search_queries.add(query)
                    tasks.append((tool_name, query, call_index, call_id))
                    summaries.append({"name": "search", "arguments": {"query": query}})
                    self.history_actions.append(("search", query))
            elif tool_name == "expand":
                paper_id = value
                if paper_id:
                    if paper_id in seen_expand_ids:
                        self.logger.info("Skip duplicated expand tool call in the same step: %s", paper_id)
                        self._trace_event("tool_skipped", call_index=call_index, tool_call_id=call_id,
                                          name=tool_name, arguments={"paper_id": paper_id}, reason="duplicate_within_round")
                        continue
                    seen_expand_ids.add(paper_id)
                    tasks.append((tool_name, paper_id, call_index, call_id))
                    summaries.append({"name": "expand", "arguments": {"paper_id": paper_id}})
                    self.history_actions.append(("expand", paper_id))

        if not tasks:
            return 0.0, summaries

        # Await all siblings before propagating failures; do not leave in-flight
        # mutations running while the query is being marked failed or closed.
        scores = await asyncio.gather(*(self._execute_logged_tool(*call, **kwargs) for call in tasks),
                                      return_exceptions=True)
        failures = [score for score in scores if isinstance(score, BaseException)]
        if failures:
            raise RuntimeError(f"Tool execution failed: {failures[0]}") from failures[0]
        return float(sum(scores)), summaries

    def _trace_event(self, event: str, **payload) -> None:
        if self.interaction_trace is not None:
            self.interaction_trace.write(event, step_idx=self._active_step_idx, **payload)

    @staticmethod
    def _candidate_trace_record(
        paper: Paper,
        *,
        raw_index: int,
        relation: str,
        relation_rank: int,
    ) -> dict[str, Any]:
        """Compact immutable identity plus mutable funnel disposition.

        Full abstracts are deliberately not duplicated into the trace.  Kept
        papers retain them in ``paper_pool_delta``/``details``; for every raw
        candidate we keep a digest and size so the exact source text can be
        audited without multiplying trace size.
        """
        abstract = paper.abstract or ""
        return {
            "raw_index": raw_index,
            "relation": relation,
            "relation_rank": relation_rank,
            "paper_id": paper.paper_id,
            "effective_paper_id": paper.paper_id,
            "raw_paper_id": paper.raw_paper_id,
            "effective_raw_paper_id": paper.raw_paper_id,
            "arxiv_id": paper.arxiv_id,
            "effective_arxiv_id": paper.arxiv_id,
            "title": paper.title,
            "authors": paper.authors,
            "year": paper.year,
            "retrieval_score": paper.score,
            "has_abstract": bool(abstract),
            "abstract_chars": len(abstract),
            "abstract_words": len(abstract.split()),
            "abstract_sha256": hashlib.sha256(abstract.encode("utf-8")).hexdigest(),
            "stages": {},
            "selector_event_id": None,
            "selector_score": None,
            "selector_duration_seconds": None,
            "filter_reasons": [],
            "disposition": "raw",
            "added_to_pool": False,
        }

    @staticmethod
    def _funnel_counts(candidates: list[dict[str, Any]]) -> dict[str, Any]:
        dispositions = Counter(str(row.get("disposition")) for row in candidates)
        return {
            "raw_returned": len(candidates),
            "valid_id": sum(bool(row.get("paper_id")) for row in candidates),
            "date_eligible": sum(row.get("stages", {}).get("date_range") == "passed" for row in candidates),
            "within_scoring_cap": sum(row.get("stages", {}).get("scoring_cap") == "passed" for row in candidates),
            "detail_hydration_required": sum(bool(row.get("detail_fetch_required")) for row in candidates),
            "detail_hydration_completed": sum(row.get("stages", {}).get("detail_hydration") == "completed" for row in candidates),
            "selector_scheduled": sum(bool(row.get("selector_event_id")) for row in candidates),
            "selector_completed": sum(row.get("stages", {}).get("selector") == "completed" for row in candidates),
            "below_threshold": dispositions.get("filtered_below_score_threshold", 0),
            "post_hydration_duplicate": dispositions.get(
                "filtered_already_in_pool_after_hydration", 0
            ),
            "race_duplicate": dispositions.get("filtered_concurrent_pool_duplicate", 0),
            "added": dispositions.get("added_to_pool", 0),
            "by_disposition": dict(sorted(dispositions.items())),
        }

    def _emit_candidate_funnel(
        self,
        tool_context: Optional[dict[str, Any]],
        *,
        status: str,
        candidates: list[dict[str, Any]],
        component_durations_seconds: dict[str, float],
        short_circuit_reason: Optional[str] = None,
        error: Optional[BaseException] = None,
    ) -> None:
        context = dict(tool_context or {})
        payload: dict[str, Any] = {
            **context,
            "funnel_schema_version": CANDIDATE_FUNNEL_SCHEMA_VERSION,
            "status": status,
            "short_circuit_reason": short_circuit_reason,
            "limits": {
                "search_api_limit": self.search_api_limit,
                "search_max_to_score": self.search_max_to_score,
                "citations_limit": self.citations_limit,
                "references_limit": self.references_limit,
                "min_candidate_score": self.min_candidate_score,
                "selector_abstract_words": self.selector_abstract_words,
                "reward_top_k": self.reward_top_k,
                "search_cost": self.search_cost,
                "expand_cost": self.expand_cost,
            },
            "component_durations_seconds": component_durations_seconds,
            "counts": self._funnel_counts(candidates),
            "candidates": candidates,
        }
        if error is not None:
            payload.update(error_type=type(error).__name__, error=str(error))
        self._trace_event("candidate_funnel", **payload)

    async def _score_candidate_for_funnel(
        self,
        paper: Paper,
        candidate: dict[str, Any],
        tool_context: Optional[dict[str, Any]],
        **kwargs,
    ) -> float:
        selector_event_id = uuid.uuid4().hex
        candidate["selector_event_id"] = selector_event_id
        candidate["stages"]["selector"] = "scheduled"
        selector_context = {
            "selector_event_id": selector_event_id,
            **dict(tool_context or {}),
            "candidate_raw_index": candidate.get("raw_index"),
            "candidate_relation": candidate.get("relation"),
            "candidate_relation_rank": candidate.get("relation_rank"),
        }
        started = time.perf_counter()
        try:
            score = await self.get_relevance_score(
                self.user_query, paper, selector_context=selector_context, **kwargs,
            )
        except (Exception, asyncio.CancelledError) as exc:
            candidate["selector_duration_seconds"] = time.perf_counter() - started
            cancelled = isinstance(exc, asyncio.CancelledError)
            candidate["stages"]["selector"] = "cancelled" if cancelled else "failed"
            candidate["disposition"] = "selector_cancelled" if cancelled else "selector_failed"
            candidate["filter_reasons"].append(
                "selector_cancelled" if cancelled else "selector_failed"
            )
            candidate["selector_error"] = {
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            raise
        candidate["selector_score"] = score
        candidate["selector_duration_seconds"] = selector_context.get(
            "total_duration_seconds", time.perf_counter() - started,
        )
        candidate["stages"]["selector"] = "completed"
        return score

    async def _execute_logged_tool(self, name: str, value: str, call_index: int, call_id, **kwargs):
        argument_name = "query" if name == "search" else "paper_id"
        short_circuit_reason = None
        if name == "search" and value in self.history_search_queries:
            short_circuit_reason = "repeated_search"
        elif name == "expand":
            with self._paper_pool_lock:
                entry = self.paper_pool.get_paper(value)
                if entry is None:
                    short_circuit_reason = "paper_not_in_pool"
                elif entry.expand:
                    short_circuit_reason = "already_expanded"
        context = {"call_index": call_index, "tool_call_id": call_id,
                   "name": name, "arguments": {argument_name: value}}
        self._trace_event("tool_started", **context)
        started = time.perf_counter()
        try:
            result = await (
                self.search(value, tool_context=context, **kwargs)
                if name == "search" else self.expand(value, tool_context=context, **kwargs)
            )
        except (Exception, asyncio.CancelledError) as exc:
            self._trace_event("tool_error", **context, error_type=type(exc).__name__, error=str(exc),
                              duration_seconds=time.perf_counter() - started)
            raise
        self._trace_event("tool_result", **context, output=result,
                          short_circuit_reason=short_circuit_reason,
                          duration_seconds=time.perf_counter() - started)
        return result

    def _trace_pool_delta(self, before: dict) -> dict:
        after = self._build_save_items()
        return {
            "changed_papers": {pid: paper for pid, paper in after["details"].items() if before.get(pid) != paper},
            "removed_paper_ids": [pid for pid in before if pid not in after["details"]],
            "sorted_ids": after["sorted_ids"],
            "ordered_ids": after["ordered_ids"],
            "paper_count": len(after["details"]),
        }

    async def run(self, user_query: str, save_path: str, **kwargs):
        self.user_query = user_query
        self.suppressed_termination_checks = []
        if os.path.exists(save_path):
            raise FileExistsError(f"Runner must validate or archive an existing result before execution: {save_path}")
        workflow_settings = self._workflow_settings()
        metadata = {
            "schema_version": 2, "query_id": kwargs.get("query_id"), "question": user_query,
            "dataset_index": kwargs.get("dataset_index"), "run_fingerprint": kwargs.get("run_fingerprint"),
        }
        state_settings = None
        if self.state_config is not None:
            state_settings = {**self.state_config.to_dict(),
                              "intent_sha256": self.intent_state.sha256}
            metadata["state"] = state_settings
        if self.workflow_config_explicit:
            metadata["workflow"] = workflow_settings
        if self.context_config is not None:
            metadata["context"] = self.context_config.to_dict()
        result_path = Path(save_path)
        trace_root = result_path.parent.parent if result_path.parent.name == "details" else result_path.parent
        trace_path = self.interaction_log_path or trace_root / "interactions" / (result_path.stem + ".jsonl")
        # Local dummy model-name keys need not redact the model label itself.
        secrets = [key for key in (self.api_key, os.getenv("PAPER_SEARCH_V2_API_KEY"))
                   if key and key != self.model_name]
        self.interaction_log_path = str(trace_path)
        self.interaction_trace = InteractionTrace(trace_path, metadata={
            "query_id": metadata["query_id"], "dataset_index": metadata["dataset_index"],
            "run_fingerprint": metadata["run_fingerprint"], "model": self.model_name,
        }, secrets=secrets)
        stop_reason = "max_steps"
        tolerance = 0
        last_paper_count = self.paper_pool._len_relevant_papers()
        pool_before = self._build_save_items()["details"]
        try:
            self.interaction_trace.write("attempt_started", question=user_query,
                                         initial_paper_pool=self._build_save_items(),
                                         settings={"max_steps": self.max_steps, "max_parallel_calls": self.max_parallel_calls,
                                                   "max_tolerance": self.max_tolerance, "target_paper": self.target_paper,
                                                   "paper_from": self.paper_from_month, "paper_to": self.paper_to_month,
                                                   "search_source": self.search_source,
                                                   **({"state": state_settings}
                                                      if state_settings is not None else {}),
                                                   **({"workflow": workflow_settings}
                                                      if self.workflow_config_explicit else {}),
                                                   **({"tool_parser": self.tool_parser,
                                                       "tool_parse_retries": self.tool_parse_retries}
                                                      if self.tool_parser == FALLBACK_PARSER_VERSION else {})})
            for step_idx in range(self.max_steps):
                self._active_step_idx = step_idx
                self.logger.info("-------- Action %d --------", step_idx + 1)
                workflow_round = self._workflow_round_state(step_idx)
                active_tool_schemas = self._workflow_tool_schemas(workflow_round)
                active_tool_choice = workflow_round["tool_choice"]
                paper_context = self._build_paper_context(metadata["query_id"])
                planner_state = (self._build_planner_state(user_query, paper_context)
                                 if self.state_config is not None else None)
                paper_list_before = paper_context.text
                pool_before = self._build_save_items()["details"]
                round_state = {
                    "paper_list_before": paper_list_before,
                    "workflow": workflow_round,
                    **({"paper_context": paper_context.metadata()}
                       if self.context_config is not None else {}),
                }
                if planner_state is None:
                    round_state["history_actions"] = self._format_history_actions()
                else:
                    round_state["runtime_history_actions"] = self._format_history_actions()
                    round_state["planner_state"] = planner_state.metadata()
                self._trace_event("round_started", **round_state)
                if planner_state is not None:
                    self._trace_event("planner_state_snapshot", **planner_state.metadata())
                self._trace_event("workflow_control", workflow=workflow_round,
                                  exposed_tool_schemas=[schema["function"]["name"]
                                                        for schema in active_tool_schemas],
                                  tool_choice=active_tool_choice,
                                  no_tool_contract_retries=workflow_round[
                                      "no_tool_contract_retries"
                                  ],
                                  provider_retry_policy=workflow_round[
                                      "provider_retry_policy"
                                  ])
                # A blocking SDK call must not prevent the query-level timeout.
                msg, tool_calls = await asyncio.to_thread(self._get_next_turn_message, user_query,
                                                         paper_context=paper_context,
                                                         planner_state=planner_state,
                                                         tool_schemas=active_tool_schemas,
                                                         tool_choice=active_tool_choice,
                                                         required_tool_name=(
                                                             workflow_round["phase"]
                                                             if len(workflow_round["allowed_tools"]) == 1
                                                             else None
                                                         ),
                                                         no_tool_contract_retries=workflow_round[
                                                             "no_tool_contract_retries"
                                                         ],
                                                         provider_retry_policy=workflow_round[
                                                             "provider_retry_policy"
                                                         ])
                if msg is None:
                    raise RuntimeError("Planner returned no message")
                proposed_tool_calls = tool_calls or []
                self._validate_workflow_tool_calls(proposed_tool_calls, workflow_round)
                parallel_limited_calls = proposed_tool_calls[:self.max_parallel_calls]
                discarded_due_to_parallel_limit = max(
                    0, len(proposed_tool_calls) - len(parallel_limited_calls)
                )
                quota_before = self._workflow_quota_state()
                if quota_before is None:
                    tool_calls = parallel_limited_calls
                    discarded_due_to_call_quota = 0
                    selected_limit = self.max_parallel_calls
                else:
                    phase = workflow_round["phase"]
                    remaining_key = (
                        "total_remaining"
                        if phase == "adaptive"
                        else f"{phase}_remaining"
                    )
                    selected_limit = min(
                        self.max_parallel_calls, int(quota_before[remaining_key])
                    )
                    tool_calls = parallel_limited_calls[:selected_limit]
                    discarded_due_to_call_quota = max(
                        0, len(parallel_limited_calls) - len(tool_calls)
                    )
                self._trace_event("tool_selection", assistant_message=jsonable(msg),
                                  proposed_tool_calls=jsonable(proposed_tool_calls),
                                  selected_tool_calls=jsonable(tool_calls),
                                  discarded_due_to_limit=max(0, len(proposed_tool_calls) - len(tool_calls)),
                                  discarded_due_to_parallel_limit=discarded_due_to_parallel_limit,
                                  discarded_due_to_call_quota=discarded_due_to_call_quota,
                                  selected_limit=selected_limit,
                                  **({"call_quota_before": quota_before}
                                     if quota_before is not None else {}),
                                  workflow=workflow_round,
                                  **({"planner_attempt": self._selected_planner_attempt}
                                     if self.tool_parser == FALLBACK_PARSER_VERSION or self.planner_guard else {}),
                                  **({"planner_guard": self.planner_guard} if self.planner_guard else {}))
                if not tool_calls:
                    raise ValueError("Planner returned no tool calls although a tool call was required")
                thought_analysis = self._normalize_thought_text(getattr(msg, "content", None))
                self._write_thought_log(step_idx, thought_analysis, self._summarize_tool_calls(tool_calls))
                if tool_calls:
                    reward, summaries = await self._execute_tool_calls(tool_calls, **kwargs)
                else:
                    reward, summaries = 0.0, []
                self.steps.append({
                    "step_idx": step_idx, "tool_calls": summaries,
                    "paper_list_before": paper_list_before, "paper_list_after": self.paper_pool.paper_list,
                    "reward_score": reward, "workflow": workflow_round,
                })
                new_paper_count = self.paper_pool._len_relevant_papers()
                tolerance = 0 if new_paper_count > last_paper_count else tolerance + 1
                self.logger.info("Step %d: new=%d, relevant_total=%d, tolerance=%d", step_idx + 1, new_paper_count - last_paper_count, new_paper_count, tolerance)
                last_paper_count = new_paper_count
                target_reached = new_paper_count >= self.target_paper
                tolerance_reached = tolerance >= self.max_tolerance
                would_stop_reason = ("target_paper" if target_reached else
                                     "no_new_papers" if tolerance_reached else None)
                early_stop_suppressed = bool(
                    would_stop_reason and self.workflow_config.suppresses_legacy_early_stop
                )
                if early_stop_suppressed:
                    self.suppressed_termination_checks.append({
                        "round": step_idx + 1,
                        "reason": would_stop_reason,
                        "relevant_paper_count": new_paper_count,
                        "tolerance": tolerance,
                    })
                quota_after = self._workflow_quota_state()
                quota_exhausted = bool(quota_after and quota_after["exhausted"])
                self._trace_event("round_completed", executed_tool_calls=summaries, reward_score=reward,
                                  paper_list_after=self.paper_pool.paper_list,
                                  paper_pool_delta=self._trace_pool_delta(pool_before),
                                  relevant_paper_count=new_paper_count, tolerance=tolerance,
                                  target_reached=target_reached, tolerance_reached=tolerance_reached,
                                  would_stop_reason=would_stop_reason,
                                  early_stop_suppressed=early_stop_suppressed,
                                  termination_policy=self.workflow_config.termination_policy,
                                  workflow=workflow_round,
                                  **({"call_quota_after": quota_after,
                                      "call_quota_exhausted": quota_exhausted}
                                     if quota_after is not None else {}))
                if quota_exhausted:
                    stop_reason = "call_quota"
                    break
                if would_stop_reason and not early_stop_suppressed:
                    stop_reason = would_stop_reason
                    break
            if isinstance(
                self.workflow_config,
                (QueryCallQuotaConfig, AdaptiveQueryCallQuotaConfig),
            ):
                final_quota = self._workflow_quota_state()
                if not final_quota or not final_quota["exhausted"]:
                    raise RuntimeError(
                        "Query-matched run reached max_steps before exhausting its exact call quota"
                    )
            workflow_summary = self._workflow_summary()
            save_items = {**self._build_save_items(), **metadata, "status": "completed", "stop_reason": stop_reason,
                          "steps": self.steps, "paper_count": len(self.paper_pool.papers),
                          "workflow_summary": workflow_summary}
            atomic_write_json(save_path, save_items)
            self.interaction_trace.finish("completed", stop_reason=stop_reason, completed_rounds=len(self.steps),
                                          paper_count=save_items["paper_count"],
                                          workflow_summary=workflow_summary)
        except (Exception, asyncio.CancelledError) as exc:
            failed = {**self._build_save_items(), **metadata, "status": "failed", "steps": self.steps,
                      "workflow_summary": self._workflow_summary(),
                      "error_type": type(exc).__name__,
                      "error": self.interaction_trace.redact(str(exc) or "Query cancelled or timed out")}
            atomic_write_json(save_path, failed)
            try:
                self._trace_event("round_error", error_type=type(exc).__name__, error=str(exc),
                                  paper_pool_delta=self._trace_pool_delta(pool_before))
                self.interaction_trace.finish("failed", error_type=type(exc).__name__, error=str(exc),
                                              completed_rounds=len(self.steps),
                                              workflow_summary=self._workflow_summary())
            except Exception as trace_exc:
                self.logger.error("Failed to write interaction trace: %s", type(trace_exc).__name__)
            self.logger.error("Query failed: %s: %s", type(exc).__name__, exc)
            raise
        return save_items["ordered_ids"]

    async def search(
        self, query: str, *, tool_context: Optional[dict[str, Any]] = None, **kwargs,
    ) -> float:
        self.logger.info("[Search]: %s", query)
        total_started = time.perf_counter()
        candidates: list[dict[str, Any]] = []
        durations = {
            "retrieval_seconds": 0.0,
            "detail_hydration_wall_seconds": 0.0,
            "detail_hydration_sum_seconds": 0.0,
            "selector_wall_seconds": 0.0,
            "selector_sum_seconds": 0.0,
            "pool_merge_seconds": 0.0,
            "total_seconds": 0.0,
        }
        if query in self.history_search_queries:
            durations["total_seconds"] = time.perf_counter() - total_started
            self._emit_candidate_funnel(
                tool_context, status="short_circuited", candidates=candidates,
                component_durations_seconds=durations,
                short_circuit_reason="repeated_search",
            )
            return -0.5

        retrieval_started = time.perf_counter()
        try:
            papers = await self.client.search(
                query=query,
                limit=self.search_api_limit,
                source=self.search_source,
                from_month=self.paper_from_month,
                to_month=self.paper_to_month,
            )
        except (Exception, asyncio.CancelledError) as exc:
            durations["retrieval_seconds"] = time.perf_counter() - retrieval_started
            durations["total_seconds"] = time.perf_counter() - total_started
            self._emit_candidate_funnel(
                tool_context,
                status="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                candidates=candidates, component_durations_seconds=durations, error=exc,
            )
            if isinstance(exc, asyncio.CancelledError):
                raise
            self.logger.info("Error in search %s: %r", query, exc)
            raise RuntimeError(f"Search request failed: {exc}") from exc
        durations["retrieval_seconds"] = time.perf_counter() - retrieval_started

        eligible: list[tuple[Paper, dict[str, Any]]] = []
        seen_paper_ids: set[str] = set()
        date_eligible_index = 0
        for raw_index, paper in enumerate(papers, start=1):
            candidate = self._candidate_trace_record(
                paper, raw_index=raw_index, relation="search", relation_rank=raw_index,
            )
            candidates.append(candidate)
            stages = candidate["stages"]
            if not paper_overlaps_year_month_range(paper, self._paper_from_ym, self._paper_to_ym):
                stages["date_range"] = "filtered"
                candidate["filter_reasons"].append("out_of_date_range")
                candidate["disposition"] = "filtered_out_of_date_range"
                continue
            stages["date_range"] = "passed"
            date_eligible_index += 1
            if date_eligible_index > self.search_max_to_score:
                stages["scoring_cap"] = "filtered"
                candidate["filter_reasons"].append("beyond_scoring_cap")
                candidate["disposition"] = "filtered_beyond_scoring_cap"
                continue
            stages["scoring_cap"] = "passed"
            if not paper.paper_id:
                stages["identity"] = "filtered"
                candidate["filter_reasons"].append("missing_paper_id")
                candidate["disposition"] = "filtered_missing_paper_id"
                continue
            if paper.paper_id in seen_paper_ids:
                stages["identity"] = "filtered"
                candidate["filter_reasons"].append("duplicate_in_response")
                candidate["disposition"] = "filtered_duplicate_in_response"
                continue
            seen_paper_ids.add(paper.paper_id)
            stages["identity"] = "passed"
            with self._paper_pool_lock:
                already_in_pool = self.paper_pool.has_paper(paper.paper_id)
            if already_in_pool:
                stages["pool_dedup"] = "filtered"
                candidate["filter_reasons"].append("already_in_pool")
                candidate["disposition"] = "filtered_already_in_pool"
                continue
            stages["pool_dedup"] = "passed"
            stages["detail_hydration"] = "not_needed"
            eligible.append((paper, candidate))

        date_filtered = sum(row["disposition"] == "filtered_out_of_date_range" for row in candidates)
        if date_filtered:
            self.logger.info(
                "[Search] month range filter %s..%s: %d -> %d papers (api_limit=%d)",
                self.paper_from_month or "-", self.paper_to_month or "-",
                len(papers), len(papers) - date_filtered, self.search_api_limit,
            )
        cap_filtered = sum(row["disposition"] == "filtered_beyond_scoring_cap" for row in candidates)
        if cap_filtered:
            self.logger.info(
                "[Search] scoring first %d of %d after month filtering (search_max_to_score)",
                self.search_max_to_score, date_eligible_index,
            )

        selector_started = time.perf_counter()
        try:
            results = await asyncio.gather(*(
                self._score_candidate_for_funnel(paper, candidate, tool_context, **kwargs)
                for paper, candidate in eligible
            ), return_exceptions=True) if eligible else []
        except asyncio.CancelledError as exc:
            durations["selector_wall_seconds"] = time.perf_counter() - selector_started
            durations["selector_sum_seconds"] = sum(
                float(candidate.get("selector_duration_seconds") or 0.0)
                for _, candidate in eligible
            )
            durations["total_seconds"] = time.perf_counter() - total_started
            self._emit_candidate_funnel(
                tool_context, status="cancelled", candidates=candidates,
                component_durations_seconds=durations, error=exc,
            )
            raise
        durations["selector_wall_seconds"] = time.perf_counter() - selector_started if eligible else 0.0
        durations["selector_sum_seconds"] = sum(
            float(candidate.get("selector_duration_seconds") or 0.0) for _, candidate in eligible
        )
        failures = [result for result in results if isinstance(result, BaseException)]
        if failures:
            failure = failures[0]
            durations["total_seconds"] = time.perf_counter() - total_started
            self._emit_candidate_funnel(
                tool_context,
                status="cancelled" if isinstance(failure, asyncio.CancelledError) else "failed",
                candidates=candidates, component_durations_seconds=durations, error=failure,
            )
            raise failure

        merge_started = time.perf_counter()
        kept_scores: list[float] = []
        for (paper, candidate), score in zip(eligible, results):
            candidate["stages"]["threshold"] = (
                "passed" if score >= self.min_candidate_score else "filtered"
            )
            if score < self.min_candidate_score:
                candidate["filter_reasons"].append("below_min_score")
                candidate["disposition"] = "filtered_below_score_threshold"
                continue
            with self._paper_pool_lock:
                if self.paper_pool.has_paper(paper.paper_id):
                    candidate["stages"]["pool_insert"] = "filtered"
                    candidate["filter_reasons"].append("already_in_pool_after_scoring")
                    candidate["disposition"] = "filtered_concurrent_pool_duplicate"
                    continue
                self.paper_pool.add_paper(paper, "search", query, score)
                self.ordered_paper_ids.append(paper.paper_id)
            candidate["stages"]["pool_insert"] = "completed"
            candidate["disposition"] = "added_to_pool"
            candidate["added_to_pool"] = True
            kept_scores.append(score)
            self.logger.info("[%.3f] %s", score, paper.title)
        durations["pool_merge_seconds"] = time.perf_counter() - merge_started
        durations["total_seconds"] = time.perf_counter() - total_started
        self._emit_candidate_funnel(
            tool_context, status="completed", candidates=candidates,
            component_durations_seconds=durations,
        )

        self.history_search_queries[query] = len(kept_scores)
        if not kept_scores:
            return 0.0
        return sum(sorted(kept_scores, reverse=True)[: self.reward_top_k]) - self.search_cost

    async def expand(
        self, paper_id: str, *, tool_context: Optional[dict[str, Any]] = None, **kwargs,
    ) -> float:
        self.logger.info("[Expand]: %s", paper_id)
        total_started = time.perf_counter()
        candidates: list[dict[str, Any]] = []
        durations = {
            "retrieval_seconds": 0.0,
            "citations_seconds": 0.0,
            "references_seconds": 0.0,
            "detail_hydration_wall_seconds": 0.0,
            "detail_hydration_sum_seconds": 0.0,
            "selector_wall_seconds": 0.0,
            "selector_sum_seconds": 0.0,
            "pool_merge_seconds": 0.0,
            "total_seconds": 0.0,
        }
        with self._paper_pool_lock:
            paper_pool_entry = self.paper_pool.get_paper(paper_id)
            if not paper_pool_entry:
                durations["total_seconds"] = time.perf_counter() - total_started
                self._emit_candidate_funnel(
                    tool_context, status="short_circuited", candidates=candidates,
                    component_durations_seconds=durations,
                    short_circuit_reason="paper_not_in_pool",
                )
                return -0.5
            if paper_pool_entry.expand:
                durations["total_seconds"] = time.perf_counter() - total_started
                self._emit_candidate_funnel(
                    tool_context, status="short_circuited", candidates=candidates,
                    component_durations_seconds=durations,
                    short_circuit_reason="already_expanded",
                )
                return -0.5
            paper_pool_entry.expand = True

        relation_durations: dict[str, float] = {}

        async def _timed_relation(name: str, awaitable):
            started = time.perf_counter()
            try:
                return await awaitable
            finally:
                relation_durations[name] = time.perf_counter() - started

        retrieval_started = time.perf_counter()
        try:
            request_id = paper_pool_entry.paper.api_request_id
            if request_id != paper_id:
                self.logger.info("[Expand] API ID mapping: %s -> %s", paper_id, request_id)
            citations, references = await gather_checked(
                _timed_relation("citations", self.client.get_citations(request_id, limit=self.citations_limit)),
                _timed_relation("references", self.client.get_references(request_id, limit=self.references_limit)),
            )
        except (Exception, asyncio.CancelledError) as exc:
            durations["retrieval_seconds"] = time.perf_counter() - retrieval_started
            durations["citations_seconds"] = relation_durations.get("citations", 0.0)
            durations["references_seconds"] = relation_durations.get("references", 0.0)
            durations["total_seconds"] = time.perf_counter() - total_started
            paper_pool_entry.expand = False
            self._emit_candidate_funnel(
                tool_context,
                status="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                candidates=candidates, component_durations_seconds=durations, error=exc,
            )
            if isinstance(exc, asyncio.CancelledError):
                raise
            self.logger.info("Error in expand %s: %r", paper_id, exc)
            raise RuntimeError(f"Expansion request failed: {exc}") from exc
        durations["retrieval_seconds"] = time.perf_counter() - retrieval_started
        durations["citations_seconds"] = relation_durations.get("citations", 0.0)
        durations["references_seconds"] = relation_durations.get("references", 0.0)

        merged_candidates: list[tuple[Paper, dict[str, Any]]] = []
        seen_paper_ids: set[str] = set()
        raw_index = 0
        for relation, papers in (("citation", citations), ("reference", references)):
            for relation_rank, paper in enumerate(papers, start=1):
                raw_index += 1
                candidate = self._candidate_trace_record(
                    paper, raw_index=raw_index, relation=relation, relation_rank=relation_rank,
                )
                candidates.append(candidate)
                stages = candidate["stages"]
                if not paper.paper_id:
                    stages["identity"] = "filtered"
                    candidate["filter_reasons"].append("missing_paper_id")
                    candidate["disposition"] = "filtered_missing_paper_id"
                    continue
                if paper.paper_id == paper_id:
                    stages["identity"] = "filtered"
                    candidate["filter_reasons"].append("same_as_seed")
                    candidate["disposition"] = "filtered_same_as_seed"
                    continue
                if paper.paper_id in seen_paper_ids:
                    stages["identity"] = "filtered"
                    candidate["filter_reasons"].append("duplicate_in_response")
                    candidate["disposition"] = "filtered_duplicate_in_response"
                    continue
                seen_paper_ids.add(paper.paper_id)
                stages["identity"] = "passed"
                with self._paper_pool_lock:
                    already_in_pool = self.paper_pool.has_paper(paper.paper_id)
                if already_in_pool:
                    stages["pool_dedup"] = "filtered"
                    candidate["filter_reasons"].append("already_in_pool")
                    candidate["disposition"] = "filtered_already_in_pool"
                    continue
                stages["pool_dedup"] = "passed"
                merged_candidates.append((paper, candidate))

        async def _hydrate_candidate(candidate_paper: Paper, record: dict[str, Any]) -> Optional[Paper]:
            if candidate_paper.abstract:
                record["detail_fetch_required"] = False
                record["stages"]["detail_hydration"] = "not_needed"
                return candidate_paper
            record["detail_fetch_required"] = True
            record["stages"]["detail_hydration"] = "required"
            started = time.perf_counter()
            try:
                detail = await self.client.get_paper(candidate_paper.api_request_id)
            except (Exception, asyncio.CancelledError) as exc:
                record["detail_fetch_duration_seconds"] = time.perf_counter() - started
                cancelled = isinstance(exc, asyncio.CancelledError)
                record["stages"]["detail_hydration"] = (
                    "cancelled" if cancelled else "failed"
                )
                record["filter_reasons"].append(
                    "detail_fetch_cancelled" if cancelled else "detail_fetch_failed"
                )
                record["disposition"] = (
                    "detail_fetch_cancelled" if cancelled else "detail_fetch_failed"
                )
                self.logger.info("Error fetching detail for %s: %r", candidate_paper.paper_id, exc)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise RuntimeError(f"Paper detail request failed: {exc}") from exc
            record["detail_fetch_duration_seconds"] = time.perf_counter() - started
            hydrated = detail or candidate_paper
            if detail is not None and candidate_paper.arxiv_id and not detail.arxiv_id:
                hydrated = detail.model_copy(update={
                    "paper_id": candidate_paper.paper_id,
                    "arxiv_id": candidate_paper.arxiv_id,
                    "raw_paper_id": detail.raw_paper_id or candidate_paper.raw_paper_id,
                })
            if not hydrated.abstract:
                record["stages"]["detail_hydration"] = "filtered"
                record["filter_reasons"].append("missing_abstract_after_hydration")
                record["disposition"] = "filtered_missing_abstract_after_hydration"
                return None
            record["effective_paper_id"] = hydrated.paper_id
            record["effective_raw_paper_id"] = hydrated.raw_paper_id
            record["effective_arxiv_id"] = hydrated.arxiv_id
            record["stages"]["detail_hydration"] = "completed"
            record["hydrated_abstract_chars"] = len(hydrated.abstract)
            record["hydrated_abstract_words"] = len(hydrated.abstract.split())
            record["hydrated_abstract_sha256"] = hashlib.sha256(
                hydrated.abstract.encode("utf-8")
            ).hexdigest()
            return hydrated

        missing_detail_count = sum(1 for paper, _ in merged_candidates if not paper.abstract)
        self.logger.info(
            "Expand %s: merged_candidates=%d, missing_detail_candidates=%d",
            paper_id, len(merged_candidates), missing_detail_count,
        )
        hydration_started = time.perf_counter()
        try:
            hydrated_results = await asyncio.gather(*(
                _hydrate_candidate(paper, candidate) for paper, candidate in merged_candidates
            ), return_exceptions=True) if merged_candidates else []
        except asyncio.CancelledError as exc:
            durations["detail_hydration_wall_seconds"] = time.perf_counter() - hydration_started
            durations["detail_hydration_sum_seconds"] = sum(
                float(candidate.get("detail_fetch_duration_seconds") or 0.0)
                for _, candidate in merged_candidates
            )
            durations["total_seconds"] = time.perf_counter() - total_started
            self._emit_candidate_funnel(
                tool_context, status="cancelled", candidates=candidates,
                component_durations_seconds=durations, error=exc,
            )
            raise
        durations["detail_hydration_wall_seconds"] = (
            time.perf_counter() - hydration_started if merged_candidates else 0.0
        )
        durations["detail_hydration_sum_seconds"] = sum(
            float(candidate.get("detail_fetch_duration_seconds") or 0.0)
            for _, candidate in merged_candidates
        )
        hydration_failures = [result for result in hydrated_results if isinstance(result, BaseException)]
        if hydration_failures:
            failure = hydration_failures[0]
            durations["total_seconds"] = time.perf_counter() - total_started
            self._emit_candidate_funnel(
                tool_context,
                status="cancelled" if isinstance(failure, asyncio.CancelledError) else "failed",
                candidates=candidates, component_durations_seconds=durations, error=failure,
            )
            raise failure

        selector_candidates: list[tuple[Paper, dict[str, Any]]] = []
        for (_, candidate), hydrated in zip(merged_candidates, hydrated_results):
            if hydrated is None:
                continue
            if not paper_overlaps_year_month_range(hydrated, self._paper_from_ym, self._paper_to_ym):
                candidate["stages"]["date_range"] = "filtered"
                candidate["filter_reasons"].append("out_of_date_range")
                candidate["disposition"] = "filtered_out_of_date_range"
                continue
            candidate["stages"]["date_range"] = "passed"
            candidate["stages"]["scoring_cap"] = "not_applicable"
            with self._paper_pool_lock:
                already_in_pool = self.paper_pool.has_paper(hydrated.paper_id)
            if already_in_pool:
                candidate["stages"]["pool_dedup_after_hydration"] = "filtered"
                candidate["filter_reasons"].append("already_in_pool_before_scoring")
                candidate["disposition"] = "filtered_already_in_pool_after_hydration"
                continue
            candidate["stages"]["pool_dedup_after_hydration"] = "passed"
            selector_candidates.append((hydrated, candidate))

        selector_started = time.perf_counter()
        try:
            selector_results = await asyncio.gather(*(
                self._score_candidate_for_funnel(paper, candidate, tool_context, **kwargs)
                for paper, candidate in selector_candidates
            ), return_exceptions=True) if selector_candidates else []
        except asyncio.CancelledError as exc:
            durations["selector_wall_seconds"] = time.perf_counter() - selector_started
            durations["selector_sum_seconds"] = sum(
                float(candidate.get("selector_duration_seconds") or 0.0)
                for _, candidate in selector_candidates
            )
            durations["total_seconds"] = time.perf_counter() - total_started
            self._emit_candidate_funnel(
                tool_context, status="cancelled", candidates=candidates,
                component_durations_seconds=durations, error=exc,
            )
            raise
        durations["selector_wall_seconds"] = (
            time.perf_counter() - selector_started if selector_candidates else 0.0
        )
        durations["selector_sum_seconds"] = sum(
            float(candidate.get("selector_duration_seconds") or 0.0)
            for _, candidate in selector_candidates
        )
        selector_failures = [result for result in selector_results if isinstance(result, BaseException)]
        if selector_failures:
            failure = selector_failures[0]
            durations["total_seconds"] = time.perf_counter() - total_started
            self._emit_candidate_funnel(
                tool_context,
                status="cancelled" if isinstance(failure, asyncio.CancelledError) else "failed",
                candidates=candidates, component_durations_seconds=durations, error=failure,
            )
            raise failure

        merge_started = time.perf_counter()
        kept_scores: list[float] = []
        for (paper, candidate), score in zip(selector_candidates, selector_results):
            candidate["stages"]["threshold"] = (
                "passed" if score >= self.min_candidate_score else "filtered"
            )
            if score < self.min_candidate_score:
                candidate["filter_reasons"].append("below_min_score")
                candidate["disposition"] = "filtered_below_score_threshold"
                continue
            with self._paper_pool_lock:
                if self.paper_pool.has_paper(paper.paper_id):
                    candidate["stages"]["pool_insert"] = "filtered"
                    candidate["filter_reasons"].append("already_in_pool_after_scoring")
                    candidate["disposition"] = "filtered_concurrent_pool_duplicate"
                    continue
                origin = f"[{paper_pool_entry.paper.paper_id}] {paper_pool_entry.paper.title}"
                self.paper_pool.add_paper(paper, "expand", origin, score)
                self.ordered_paper_ids.append(paper.paper_id)
            candidate["stages"]["pool_insert"] = "completed"
            candidate["disposition"] = "added_to_pool"
            candidate["added_to_pool"] = True
            kept_scores.append(score)
            self.logger.info("[%.3f] %s", score, paper.title)
        durations["pool_merge_seconds"] = time.perf_counter() - merge_started
        durations["total_seconds"] = time.perf_counter() - total_started
        self._emit_candidate_funnel(
            tool_context, status="completed", candidates=candidates,
            component_durations_seconds=durations,
        )

        if not kept_scores:
            return 0.0
        return sum(sorted(kept_scores, reverse=True)[: self.reward_top_k]) - self.expand_cost

    async def get_relevance_score(
        self,
        query: str,
        paper: Paper,
        *,
        selector_context: Optional[dict[str, Any]] = None,
        **kwargs,
    ) -> float:
        context = selector_context if selector_context is not None else {}
        selector_event_id = str(context.get("selector_event_id") or uuid.uuid4().hex)
        context["selector_event_id"] = selector_event_id
        total_started = time.perf_counter()
        original_abstract_words = paper.abstract.split()
        abstract_words = original_abstract_words[:self.selector_abstract_words]
        request_records: list[dict[str, Any]] = []
        http_attempts: list[dict[str, Any]] = []
        context_repairs: list[dict[str, Any]] = []
        response: Any = None
        resp: Optional[httpx.Response] = None
        score: Optional[float] = None

        try:
            while True:
                prompt = self.prompts["get_selected"].format(
                    title=paper.title, abstract=" ".join(abstract_words), user_query=query,
                )
                recorded_prompt = (
                    self.interaction_trace.redact(prompt)
                    if self.interaction_trace is not None else prompt
                )
                payload = {"model": self.selector_model_name, "input": [prompt]}
                outer_request_index = len(request_records) + 1
                request_attempts: list[dict[str, Any]] = []

                def _record_http_attempt(attempt: dict[str, Any]) -> None:
                    record = {"outer_request_index": outer_request_index, **attempt}
                    request_attempts.append(record)
                    http_attempts.append(record)

                request_started = time.perf_counter()
                try:
                    resp = await httpx_request_with_retry(
                        self.selector_client, "POST", self.selector_url,
                        json=payload, max_retries=3, semaphore=self._selector_semaphore,
                        attempt_callback=_record_http_attempt,
                    )
                except (Exception, asyncio.CancelledError) as exc:
                    request_records.append({
                        "outer_request_index": outer_request_index,
                        "model": self.selector_model_name,
                        "request": payload,
                        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                        "recorded_prompt_sha256": hashlib.sha256(
                            recorded_prompt.encode("utf-8")
                        ).hexdigest(),
                        "prompt_redaction_applied": recorded_prompt != prompt,
                        "prompt_chars": len(prompt),
                        "abstract_words_sent": len(abstract_words),
                        "duration_seconds": time.perf_counter() - request_started,
                        "status": "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                        "http_attempts": request_attempts,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    })
                    raise

                try:
                    response = resp.json()
                except ValueError:
                    response = None
                request_records.append({
                    "outer_request_index": outer_request_index,
                    "model": self.selector_model_name,
                    "request": payload,
                    "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    "recorded_prompt_sha256": hashlib.sha256(
                        recorded_prompt.encode("utf-8")
                    ).hexdigest(),
                    "prompt_redaction_applied": recorded_prompt != prompt,
                    "prompt_chars": len(prompt),
                    "abstract_words_sent": len(abstract_words),
                    "duration_seconds": time.perf_counter() - request_started,
                    "status": "response",
                    "status_code": resp.status_code,
                    "http_attempts": request_attempts,
                    "response": response,
                })

                if resp.status_code != 400 or not abstract_words or len(context_repairs) >= 6:
                    break
                error = response.get("error", {}) if isinstance(response, dict) else {}
                message = error.get("message", "") if isinstance(error, dict) else ""
                overflow = re.search(
                    r"maximum context length is (\d+) tokens.*?request has (\d+) input tokens",
                    str(message), flags=re.IGNORECASE | re.DOTALL,
                )
                if not overflow:
                    break
                context_limit, input_tokens = map(int, overflow.groups())
                if not 0 < context_limit < input_tokens:
                    break
                old_words = len(abstract_words)
                new_words = min(old_words - 1, int(old_words * context_limit / input_tokens * 0.85))
                repair = {
                    "context_limit_tokens": context_limit,
                    "input_tokens": input_tokens,
                    "old_abstract_words": old_words,
                    "new_abstract_words": new_words,
                }
                context_repairs.append(repair)
                self.logger.warning(
                    "Selector context overflow for %s: %d > %d tokens; abstract %d -> %d words; query/title unchanged",
                    paper.paper_id, input_tokens, context_limit, old_words, new_words,
                )
                abstract_words = abstract_words[:new_words]

            assert resp is not None
            resp.raise_for_status()
            if response is None:
                response = resp.json()
            try:
                classification = response["data"][0]
                probs = classification["probs"]
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise ValueError("Selector returned a malformed classification response") from exc
            if (not isinstance(probs, list) or len(probs) != 2
                    or any(type(prob) not in (int, float) or not math.isfinite(prob)
                           or not 0 <= prob <= 1 for prob in probs)
                    or not math.isclose(sum(probs), 1.0, rel_tol=0.0, abs_tol=0.002)):
                raise ValueError("Selector returned a malformed classification response")
            score = float(probs[0])
        except (Exception, asyncio.CancelledError) as exc:
            total_duration = time.perf_counter() - total_started
            context.update(total_duration_seconds=total_duration)
            self._trace_event(
                "selector_event",
                selector_schema_version=SELECTOR_EVENT_SCHEMA_VERSION,
                **context,
                status="cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
                paper={
                    "paper_id": paper.paper_id,
                    "raw_paper_id": paper.raw_paper_id,
                    "arxiv_id": paper.arxiv_id,
                    "title": paper.title,
                    "year": paper.year,
                },
                request_summary={
                    "model": self.selector_model_name,
                    "relevance_class_index": 0,
                    "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
                    "query_chars": len(query),
                    "title_chars": len(paper.title),
                    "abstract_original_words": len(original_abstract_words),
                    "abstract_initial_words": min(len(original_abstract_words), self.selector_abstract_words),
                    "abstract_final_words": len(abstract_words),
                },
                requests=request_records,
                context_repairs=context_repairs,
                http_attempts=http_attempts,
                component_durations_seconds={
                    "total_seconds": total_duration,
                    "semaphore_wait_sum_seconds": sum(float(row.get("semaphore_wait_seconds") or 0.0) for row in http_attempts),
                    "http_request_sum_seconds": sum(float(row.get("request_duration_seconds") or 0.0) for row in http_attempts),
                    "retry_delay_scheduled_sum_seconds": sum(float(row.get("retry_delay_scheduled_seconds") or 0.0) for row in http_attempts),
                    "retry_sleep_sum_seconds": sum(float(row.get("retry_sleep_seconds") or 0.0) for row in http_attempts),
                },
                error_type=type(exc).__name__, error=str(exc),
            )
            raise

        total_duration = time.perf_counter() - total_started
        context.update(total_duration_seconds=total_duration)
        self._trace_event(
            "selector_event",
            selector_schema_version=SELECTOR_EVENT_SCHEMA_VERSION,
            **context,
            status="completed",
            paper={
                "paper_id": paper.paper_id,
                "raw_paper_id": paper.raw_paper_id,
                "arxiv_id": paper.arxiv_id,
                "title": paper.title,
                "year": paper.year,
            },
            request_summary={
                "model": self.selector_model_name,
                "relevance_class_index": 0,
                "query_sha256": hashlib.sha256(query.encode("utf-8")).hexdigest(),
                "query_chars": len(query),
                "title_chars": len(paper.title),
                "abstract_original_words": len(original_abstract_words),
                "abstract_initial_words": min(len(original_abstract_words), self.selector_abstract_words),
                "abstract_final_words": len(abstract_words),
            },
            requests=request_records,
            context_repairs=context_repairs,
            http_attempts=http_attempts,
            response=response,
            probs=probs,
            relevance_class_index=0,
            score=score,
            component_durations_seconds={
                "total_seconds": total_duration,
                "semaphore_wait_sum_seconds": sum(float(row.get("semaphore_wait_seconds") or 0.0) for row in http_attempts),
                "http_request_sum_seconds": sum(float(row.get("request_duration_seconds") or 0.0) for row in http_attempts),
                "retry_delay_scheduled_sum_seconds": sum(float(row.get("retry_delay_scheduled_seconds") or 0.0) for row in http_attempts),
                "retry_sleep_sum_seconds": sum(float(row.get("retry_sleep_seconds") or 0.0) for row in http_attempts),
            },
        )
        return score


PaperSearchAgent = PaperSearchV2Agent
