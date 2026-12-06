"""Opt-in bounded native tool generation; never execute incomplete proposals."""
import json
import os

from openai import APIConnectionError, APIStatusError, APITimeoutError


GUARD = "bounded_native_v1"
GUARD_ENV = "PAPER_AGENT_V2_PLANNER_GUARD"
RETRIES_ENV = "PAPER_AGENT_V2_PLANNER_GUARD_RETRIES"
MAX_TOKENS_ENV = "PAPER_AGENT_V2_PLANNER_MAX_TOKENS"
HTTP_RETRIES_ENV = "PAPER_AGENT_V2_PLANNER_HTTP_RETRIES"

JSON_FORMAT = '''### Output Format
Return only a compact JSON array of function calls. Each item must be exactly {"name":"search","parameters":{"query":"nonempty search terms"}} or {"name":"expand","parameters":{"paper_id":"existing paper id"}}.
Return at least one and at most five calls. Do not emit XML, markdown, prose, analysis tags, or formatting whitespace. Use only the provided functions and argument schemas.
If the paper pool is empty, try different shorter search terms, retain the user query's key topic, and do not expand nonexistent papers. Avoid repeating history actions. Preserve the publication date constraints.
'''


def json_tool_prompt(prompt):
    body, separator, _ = prompt.partition("### Output Format")
    if not separator:
        raise ValueError("Missing output-format section")
    body = body.replace(
        "Analyze the **Paper List** and **History Actions** to determine the next set of actions. "
        "Enclose your analysis of the state and decision logic within `<analysis>...</analysis>` tags.",
        "Determine the next actions from the **Paper List** and **History Actions**.")
    return body + JSON_FORMAT


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate tool argument key")
        result[key] = value
    return result


def validate_native_response(response):
    if not response.choices:
        raise ValueError("Planner returned no choices")
    choice = response.choices[0]
    if choice.finish_reason not in {"tool_calls", "stop"}:
        raise ValueError(f"Incomplete planner response: finish_reason={choice.finish_reason}")
    message = choice.message
    calls = message.tool_calls
    if not calls:
        raise ValueError("Planner returned no native tool calls")
    for call in calls:
        name = call.function.name
        if name not in {"search", "expand"}:
            raise ValueError("Unknown planner tool name")
        args = json.loads(call.function.arguments, object_pairs_hook=_unique_object)
        key = "query" if name == "search" else "paper_id"
        if not isinstance(args, dict) or set(args) != {key}:
            raise ValueError("Tool must contain exactly its required argument")
        if not isinstance(args[key], str) or not args[key].strip():
            raise ValueError("Tool argument must be a nonempty string")
    return message, calls


def guarded_round_complete(turn):
    """Check every request/outcome/retry, including a recoverable HTTP failure."""
    requests = turn.get("planner_request", [])
    responses = turn.get("planner_response", [])
    errors = turn.get("planner_error", [])
    if not 1 <= len(requests) <= 3 or len(responses) + len(errors) != len(requests):
        return False
    expected = list(range(len(requests)))
    if [e.get("planner_attempt") for e in requests] != expected:
        return False
    if any(e.get("planner_guard") != GUARD for e in requests + responses + errors):
        return False
    outcomes = {}
    for event in responses + errors:
        index = event.get("planner_attempt")
        if index in outcomes:
            return False
        outcomes[index] = event
    if set(outcomes) != set(expected):
        return False
    rejections = turn.get("planner_guard_rejection", [])
    retries = turn.get("planner_guard_retry", [])
    if ([e.get("planner_attempt") for e in rejections] != expected[:-1]
            or [e.get("planner_attempt") for e in retries] != expected[:-1]):
        return False
    for i, request in enumerate(requests):
        wire = request["request"]
        if (len(wire["messages"]) != 2 or not wire.get("tools")
                or not isinstance(wire.get("max_tokens"), int) or wire["max_tokens"] <= 0
                or wire.get("tool_choice") not in {"required", "auto"}):
            return False
        outcome = outcomes[i]
        if request["sequence"] >= outcome["sequence"]:
            return False
        if i < len(requests) - 1:
            rejection, retry = rejections[i], retries[i]
            if (rejection.get("planner_guard") != GUARD or retry.get("planner_guard") != GUARD
                    or rejection.get("retry_scheduled") is not True
                    or retry.get("next_planner_attempt") != i + 1
                    or retry.get("next_tool_choice") != requests[i + 1]["request"]["tool_choice"]
                    or not outcome["sequence"] < rejection["sequence"] < retry["sequence"] < requests[i + 1]["sequence"]):
                return False
    final = outcomes[expected[-1]]
    if final["event"] != "planner_response" or not final["response"].get("choices"):
        return False
    choice = final["response"]["choices"][0]
    if choice.get("finish_reason") not in {"tool_calls", "stop"} or not choice["message"].get("tool_calls"):
        return False
    selection = turn["tool_selection"][0]
    return (selection.get("planner_guard") == GUARD
            and selection.get("planner_attempt") == expected[-1]
            and final["sequence"] < selection["sequence"]
            and selection.get("assistant_message") == final["response"]["choices"][0]["message"])


def request_bounded_native_turn(*, chat, model_name, system_prompt, user_prompt,
                                api_key, api_base, tools, logger, trace=None,
                                step_idx=None, planner_semaphore=None):
    from contextlib import nullcontext
    retries = int(os.getenv(RETRIES_ENV, "2"))
    if not 0 <= retries <= 2:
        raise ValueError("Planner guard retries must be between 0 and 2")
    prompt = user_prompt
    for attempt in range(retries + 1):
        # Try one format correction before leaving constrained JSON generation.
        tool_choice = "auto" if attempt == 2 else "required"

        def record(event, payload):
            if trace is not None:
                trace.write(event, step_idx=step_idx, planner_guard=GUARD,
                            planner_attempt=attempt, **payload)

        kind = "format"
        try:
            with planner_semaphore if planner_semaphore is not None else nullcontext():
                if trace is not None and trace.ended:
                    raise RuntimeError("Attempt ended while waiting for a planner slot; request not sent")
                try:
                    response = chat(model_name=model_name, system_prompt=system_prompt,
                                    user_prompt=prompt, api_key=api_key, api_base=api_base,
                                    tools=tools, tool_choice=tool_choice, trace_callback=record)
                except (APITimeoutError, APIConnectionError):
                    kind = "transport"
                    raise
                except APIStatusError as exc:
                    if exc.status_code != 429 and exc.status_code < 500:
                        raise RuntimeError(f"Non-retryable planner HTTP {exc.status_code}") from exc
                    kind = "transport"
                    raise
            message, calls = validate_native_response(response)
            return message, calls, attempt, "native"
        except (APITimeoutError, APIConnectionError, APIStatusError, ValueError,
                TypeError, KeyError, AttributeError) as exc:
            retry = attempt < retries
            record("planner_guard_rejection", {"kind": kind, "error_type": type(exc).__name__,
                                                "error": str(exc), "retry_scheduled": retry})
            if not retry:
                raise RuntimeError(f"Planner guard exhausted {attempt + 1} attempts: {exc}") from exc
            next_choice = "auto" if attempt + 1 == 2 else "required"
            record("planner_guard_retry", {"next_planner_attempt": attempt + 1,
                                           "next_tool_choice": next_choice, "reason": str(exc)})
            logger.warning("Planner response rejected; bounded retry %d/%d (%s)", attempt + 1, retries, kind)
            correction = (
                "\n### Retry Constraints\nThe previous proposal was rejected. No tools from it "
                "were executed; the paper pool and history are unchanged. "
                "Choose at least one valid action, at most five; prefer a short, different search "
                "when there are no papers. Do not repeat history actions. "
                "Keep the original research question and publication constraints.\n")
            if next_choice == "auto":
                body = json_tool_prompt(user_prompt).partition("### Output Format")[0]
                prompt = body + correction + (
                    "### Output Format\nUse the API's native function tool_calls with the provided schemas. "
                    "Do not emit prose, analysis tags, XML, or JSON action objects in assistant content. "
                    "Call search with one nonempty query string or expand with one nonempty paper_id string.\n")
            else:
                prompt = json_tool_prompt(user_prompt) + correction
    raise AssertionError("Unreachable")
