"""Opt-in GPT-only prompt adapter. Shared agent handlers and defaults are untouched."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

from paper_agent import PaperSearchV2Agent, PAPERSEARCH_V2_TOOL_SCHEMAS, request_planner_turn

PROMPTS = Path(__file__).resolve().parent / "prompts"


def load_prompt(version):
    if not isinstance(version, str) or not version.startswith("gpt_keyword_v") or not version.removeprefix("gpt_keyword_v").isdigit():
        raise ValueError("Expected a versioned GPT keyword prompt")
    path = PROMPTS / f"{version}.json"
    raw = path.read_bytes()
    prompt = json.loads(raw)
    if prompt["version"] != version or any(not prompt.get(k) for k in
            ("system", "search_description", "query_description", "expand_description")):
        raise ValueError("Invalid GPT prompt definition")
    return prompt, hashlib.sha256(raw).hexdigest()


def prompt_identity(version):
    return version + ":" + load_prompt(version)[1]


def tool_schemas(prompt):
    tools = deepcopy(PAPERSEARCH_V2_TOOL_SCHEMAS)
    tools[0]["function"]["description"] = prompt["search_description"]
    tools[0]["function"]["parameters"]["properties"]["query"]["description"] = prompt["query_description"]
    tools[1]["function"]["description"] = prompt["expand_description"]
    return tools


class GPTPromptAgent(PaperSearchV2Agent):
    def __init__(self, logger, *args, **kwargs):
        model = kwargs.get("model_name", os.getenv("PAPER_AGENT_V2_MODEL_NAME"))
        if model != "gpt-5.6-sol":
            raise ValueError("The GPT prompt adapter is restricted to gpt-5.6-sol")
        identity = os.getenv("PAPER_AGENT_V2_PROMPT_FORMAT", "")
        version = identity.partition(":")[0]
        prompt, digest = load_prompt(version)
        if identity != version + ":" + digest:
            raise ValueError("GPT prompt content changed or its identity is not pinned")
        # The inherited constructor retains all retrieval/Selector/runtime logic.
        # Only this subclass renders prompts, so the generic legacy format is not used.
        kwargs["prompt_format"] = "legacy"
        super().__init__(logger, *args, **kwargs)
        self.prompt_format = identity
        self.gpt_prompt = prompt
        self.tool_schemas = tool_schemas(prompt)

    def _format_history_actions(self):
        lines = []
        for action, value in self.history_actions:
            if action == "search":
                count = self.history_search_queries.get(value)
                lines.append(f"[Search] {value} -> new_candidates={count if count is not None else 'unknown'}")
            else:
                lines.append(f"[Expand] {value}")
        return "\n".join(lines) or "None"

    def _get_next_turn_message(self, user_query, *, paper_context=None,
                               planner_state=None, tool_schemas=None,
                               tool_choice="required", required_tool_name=None,
                               no_tool_contract_retries=0, provider_retry_policy=None):
        if planner_state is not None:
            raise ValueError("The GPT keyword prompt does not support a separate Planner state")
        if type(no_tool_contract_retries) is not int or not 0 <= no_tool_contract_retries <= 4:
            raise ValueError("No-tool contract retries must be an integer between 0 and 4")
        if no_tool_contract_retries and required_tool_name not in {"search", "expand"}:
            raise ValueError("No-tool contract retries require one registered tool name")
        step = self._active_step_idx or 0
        paper_context = paper_context if paper_context is not None else self._build_paper_context()
        user_prompt = (
            f"### Original User Query\n{user_query}\n\n"
            f"### Executed Actions\n{self._format_history_actions()}\n\n"
            f"### Paper Pool\n{paper_context.text}\n\n"
            f"### Budget\nRound {step + 1}/{self.max_steps}; at most {self.max_parallel_calls} calls now.\n"
            f"Harness publication bounds: {self.paper_from_month or 'unbounded'} to {self.paper_to_month or 'unbounded'}. "
            "Do not copy these bounds into search terms.\nChoose the next complementary search/expand calls."
        )
        user_prompt = self._clean_user_prompt(user_prompt)
        request_prompt = user_prompt
        for contract_attempt in range(no_tool_contract_retries + 1):
            msg, calls, attempt, _ = request_planner_turn(
                model_name=self.model_name, system_prompt=self.gpt_prompt["system"],
                user_prompt=request_prompt, api_key=self.api_key, api_base=self.api_base,
                tools=self.tool_schemas if tool_schemas is None else tool_schemas,
                tool_parser=self.tool_parser, tool_parse_retries=self.tool_parse_retries,
                logger=self.logger, trace=self.interaction_trace, step_idx=self._active_step_idx,
                planner_semaphore=self._planner_semaphore, tool_choice=tool_choice,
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
            request_prompt = user_prompt + (
                "\n\n### Harness Action Contract Correction\n"
                "The preceding response for this unchanged round returned no executable "
                "native function tool_calls. No tool was executed; the paper pool and action "
                "history are unchanged. This registered round is " + str(required_tool_name)
                + "-only. Return between 1 and 5 native " + str(required_tool_name)
                + " function tool_calls now. Do not answer with prose and do not request "
                "another tool.\n"
            )
