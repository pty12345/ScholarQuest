"""Deterministic workflow controls for the P0-1 harness ablation.

The legacy/default path is W2: the Planner receives both Search and Expand and
the original Harness termination checks remain active.  W0 and W1 are explicit
opt-in policies used only by the workflow experiment.
"""
from __future__ import annotations

from dataclasses import dataclass


WORKFLOW_CONDITIONS = ("W0", "W1", "W2")
QUERY_MATCHED_CONDITIONS = ("W0-QM", "W1-QM", "W2-QM")
SEARCH_TOOL = "search"
EXPAND_TOOL = "expand"
NO_TOOL_CONTRACT_RETRIES = 2
PROVIDER_RETRIES = 5
PROVIDER_BACKOFF_SECONDS = (2, 4, 8, 30, 60)
PROVIDER_GRAMMAR_RETRY_REASON = "sandbox_grammar_compile_timeout"
PROVIDER_CONNECTION_RETRY_REASON = "api_connection_error"
PROVIDER_RETRY_REASONS = (
    PROVIDER_GRAMMAR_RETRY_REASON,
    PROVIDER_CONNECTION_RETRY_REASON,
)


@dataclass(frozen=True)
class WorkflowConfig:
    """A validated, serializable workflow policy.

    ``search_rounds`` is required only for W1 and is expressed as a count of
    one-based Harness rounds.  W0 and W1 deliberately use ``max_steps_only``
    termination so their complete pre-registered schedules are executed.
    """

    condition: str
    search_rounds: int | None = None
    protocol_version: str = "p0_1_v9"

    def __post_init__(self) -> None:
        normalized = str(self.condition).upper()
        object.__setattr__(self, "condition", normalized)
        if normalized not in WORKFLOW_CONDITIONS:
            raise ValueError(f"workflow condition must be one of {WORKFLOW_CONDITIONS}")
        if normalized == "W1":
            if type(self.search_rounds) is not int:
                raise ValueError("W1 requires an integer search_rounds")
        elif self.search_rounds is not None:
            raise ValueError(f"{normalized} does not accept search_rounds")

    @property
    def policy(self) -> str:
        return {"W0": "search_only", "W1": "search_then_expand", "W2": "adaptive"}[self.condition]

    @property
    def termination_policy(self) -> str:
        return "legacy_thresholds" if self.condition == "W2" else "max_steps_only"

    @property
    def suppresses_legacy_early_stop(self) -> bool:
        return self.condition in {"W0", "W1"}

    def validate(self, max_steps: int) -> "WorkflowConfig":
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")
        if self.condition == "W1" and not 1 <= self.search_rounds < max_steps:
            raise ValueError("W1 search_rounds must satisfy 1 <= search_rounds < max_steps")
        return self

    def round_state(self, step_idx: int, max_steps: int) -> dict:
        self.validate(max_steps)
        if type(step_idx) is not int or not 0 <= step_idx < max_steps:
            raise ValueError("step_idx must identify a round within max_steps")

        if self.condition == "W0":
            phase = SEARCH_TOOL
            phase_start = 0
            phase_count = max_steps
            allowed_tools = [SEARCH_TOOL]
        elif self.condition == "W1":
            if step_idx < self.search_rounds:
                phase = SEARCH_TOOL
                phase_start = 0
                phase_count = self.search_rounds
                allowed_tools = [SEARCH_TOOL]
            else:
                phase = EXPAND_TOOL
                phase_start = self.search_rounds
                phase_count = max_steps - self.search_rounds
                allowed_tools = [EXPAND_TOOL]
        else:
            phase = "adaptive"
            phase_start = 0
            phase_count = max_steps
            allowed_tools = [SEARCH_TOOL, EXPAND_TOOL]

        phase_round_index = step_idx - phase_start + 1
        phase_transition = self.condition == "W1" and step_idx == self.search_rounds
        provider_retry_enabled = self.condition in {"W0", "W1"}
        provider_retry_policy = {
            "retryable_reasons": (
                list(PROVIDER_RETRY_REASONS) if provider_retry_enabled else []
            ),
            "max_retries": (
                PROVIDER_RETRIES if provider_retry_enabled else 0
            ),
            "backoff_seconds": (
                list(PROVIDER_BACKOFF_SECONDS) if provider_retry_enabled else []
            ),
            "request_unchanged": True,
        }
        return {
            "condition": self.condition,
            "policy": self.policy,
            "phase": phase,
            "allowed_tools": allowed_tools,
            # W0/W1 expose exactly one schema per round.  Generic ``required``
            # therefore forces at least one call to that sole allowed tool,
            # while avoiding provider-specific named-function grammar paths.
            # The post-response policy validator remains the final guard
            # against a provider returning an unexposed tool.
            "tool_choice": "required",
            "no_tool_contract_retries": (
                NO_TOOL_CONTRACT_RETRIES if self.condition in {"W0", "W1"} else 0
            ),
            "provider_retry_policy": provider_retry_policy,
            "round": step_idx + 1,
            "phase_round_index": phase_round_index,
            "phase_round_count": phase_count,
            "phase_rounds_remaining_after_this": phase_count - phase_round_index,
            "phase_start": phase_round_index == 1,
            "phase_transition": phase_transition,
            "transitioned_from": SEARCH_TOOL if phase_transition else None,
            "transitioned_to": EXPAND_TOOL if phase_transition else None,
            "termination_policy": self.termination_policy,
        }

    def to_dict(self, max_steps: int) -> dict:
        self.validate(max_steps)
        if self.condition == "W0":
            planned_search_rounds, planned_expand_rounds = max_steps, 0
        elif self.condition == "W1":
            planned_search_rounds = self.search_rounds
            planned_expand_rounds = max_steps - self.search_rounds
        else:
            planned_search_rounds = planned_expand_rounds = None
        return {
            "protocol_version": self.protocol_version,
            "condition": self.condition,
            "policy": self.policy,
            "termination_policy": self.termination_policy,
            "max_steps": max_steps,
            "planned_search_rounds": planned_search_rounds,
            "planned_expand_rounds": planned_expand_rounds,
            "transition_after_round": self.search_rounds if self.condition == "W1" else None,
            "tool_choice_policy": (
                "singleton_schema_generic_required"
                if self.condition in {"W0", "W1"}
                else "generic_required"
            ),
            "no_tool_contract_retries": (
                NO_TOOL_CONTRACT_RETRIES if self.condition in {"W0", "W1"} else 0
            ),
            "provider_retry_policy": self.round_state(0, max_steps)["provider_retry_policy"],
            "round_plan": [self.round_state(i, max_steps)["phase"] for i in range(max_steps)],
        }

    def cli_args(self) -> list[str]:
        args = ["--workflow-condition", self.condition]
        if self.condition == "W1":
            args.extend(("--workflow-search-rounds", str(self.search_rounds)))
        return args


@dataclass(frozen=True)
class QueryCallQuotaConfig:
    """Exact per-query tool-call quotas derived from an observed W2 trace.

    This is deliberately separate from :class:`WorkflowConfig`: the existing
    P0-1 v9 arms are round-budget experiments, whereas this protocol treats
    each individual Search/Expand invocation as one budget unit.
    """

    condition: str
    query_id: str
    search_call_quota: int
    expand_call_quota: int
    source_search_calls: int
    source_expand_calls: int
    source_run_fingerprint: str
    protocol_version: str = "p0_1_query_matched_v1"

    def __post_init__(self) -> None:
        normalized = str(self.condition).upper()
        object.__setattr__(self, "condition", normalized)
        if normalized not in QUERY_MATCHED_CONDITIONS:
            raise ValueError(
                f"query-matched condition must be one of {QUERY_MATCHED_CONDITIONS}"
            )
        if not isinstance(self.query_id, str) or not self.query_id:
            raise ValueError("query-matched quota requires a query_id")
        for name in (
            "search_call_quota", "expand_call_quota",
            "source_search_calls", "source_expand_calls",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.total_call_quota < 1:
            raise ValueError("query-matched total call quota must be positive")
        if normalized == "W0-QM":
            if self.expand_call_quota != 0:
                raise ValueError("W0-QM must assign all matched calls to Search")
            if self.search_call_quota != self.source_total_calls:
                raise ValueError("W0-QM Search quota must equal the W2 total call count")
        else:
            if self.search_call_quota != self.source_search_calls:
                raise ValueError("W1-QM Search quota must equal the W2 Search count")
            if self.expand_call_quota != self.source_expand_calls:
                raise ValueError("W1-QM Expand quota must equal the W2 Expand count")
        if not isinstance(self.source_run_fingerprint, str) or not self.source_run_fingerprint:
            raise ValueError("query-matched quota requires the source W2 run fingerprint")

    @property
    def source_total_calls(self) -> int:
        return self.source_search_calls + self.source_expand_calls

    @property
    def total_call_quota(self) -> int:
        return self.search_call_quota + self.expand_call_quota

    @property
    def policy(self) -> str:
        return (
            "query_matched_search_only"
            if self.condition == "W0-QM"
            else "query_matched_search_then_expand"
        )

    @property
    def termination_policy(self) -> str:
        return "exact_query_call_quota"

    @property
    def suppresses_legacy_early_stop(self) -> bool:
        return True

    def validate(self, max_steps: int) -> "QueryCallQuotaConfig":
        if type(max_steps) is not int or max_steps < self.total_call_quota:
            raise ValueError(
                "query-matched max_steps must be at least the total call quota "
                "so a one-call-per-round Planner can finish"
            )
        return self

    def quota_state(self, executed_search_calls: int,
                    executed_expand_calls: int) -> dict:
        for name, value in (
            ("executed_search_calls", executed_search_calls),
            ("executed_expand_calls", executed_expand_calls),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if executed_search_calls > self.search_call_quota:
            raise ValueError("executed Search calls exceed the query quota")
        if executed_expand_calls > self.expand_call_quota:
            raise ValueError("executed Expand calls exceed the query quota")
        search_remaining = self.search_call_quota - executed_search_calls
        expand_remaining = self.expand_call_quota - executed_expand_calls
        return {
            "search_target": self.search_call_quota,
            "search_executed": executed_search_calls,
            "search_remaining": search_remaining,
            "expand_target": self.expand_call_quota,
            "expand_executed": executed_expand_calls,
            "expand_remaining": expand_remaining,
            "total_target": self.total_call_quota,
            "total_executed": executed_search_calls + executed_expand_calls,
            "total_remaining": search_remaining + expand_remaining,
            "exhausted": search_remaining == 0 and expand_remaining == 0,
        }

    def is_complete(self, executed_search_calls: int,
                    executed_expand_calls: int) -> bool:
        return self.quota_state(executed_search_calls, executed_expand_calls)["exhausted"]

    def round_state(self, step_idx: int, max_steps: int, *,
                    executed_search_calls: int = 0,
                    executed_expand_calls: int = 0) -> dict:
        self.validate(max_steps)
        if type(step_idx) is not int or not 0 <= step_idx < max_steps:
            raise ValueError("step_idx must identify a round within max_steps")
        quota = self.quota_state(executed_search_calls, executed_expand_calls)
        if quota["exhausted"]:
            raise ValueError("query call quota is already exhausted")

        if quota["search_remaining"]:
            phase = SEARCH_TOOL
            phase_executed = executed_search_calls
            phase_target = self.search_call_quota
            phase_transition = False
        else:
            phase = EXPAND_TOOL
            phase_executed = executed_expand_calls
            phase_target = self.expand_call_quota
            phase_transition = executed_expand_calls == 0

        return {
            "condition": self.condition,
            "policy": self.policy,
            "phase": phase,
            "allowed_tools": [phase],
            "tool_choice": "required",
            "no_tool_contract_retries": NO_TOOL_CONTRACT_RETRIES,
            "provider_retry_policy": {
                "retryable_reasons": list(PROVIDER_RETRY_REASONS),
                "max_retries": PROVIDER_RETRIES,
                "backoff_seconds": list(PROVIDER_BACKOFF_SECONDS),
                "request_unchanged": True,
            },
            "round": step_idx + 1,
            "phase_call_index": phase_executed + 1,
            "phase_call_target": phase_target,
            "phase_calls_remaining_before_this": phase_target - phase_executed,
            "phase_start": phase_executed == 0,
            "phase_transition": phase_transition,
            "transitioned_from": SEARCH_TOOL if phase_transition else None,
            "transitioned_to": EXPAND_TOOL if phase_transition else None,
            "termination_policy": self.termination_policy,
            "call_quota_before": quota,
        }

    def to_dict(self, max_steps: int) -> dict:
        self.validate(max_steps)
        return {
            "protocol_version": self.protocol_version,
            "condition": self.condition,
            "policy": self.policy,
            "termination_policy": self.termination_policy,
            "budget_unit": "individual_tool_call",
            "max_steps_safety_cap": max_steps,
            "phase_order": [SEARCH_TOOL, EXPAND_TOOL],
            "target_search_calls": self.search_call_quota,
            "target_expand_calls": self.expand_call_quota,
            "target_total_calls": self.total_call_quota,
            "source": {
                "condition": "W2",
                "query_id": self.query_id,
                "run_fingerprint": self.source_run_fingerprint,
                "observed_search_calls": self.source_search_calls,
                "observed_expand_calls": self.source_expand_calls,
                "observed_total_calls": self.source_total_calls,
            },
            "tool_choice_policy": "singleton_schema_generic_required",
            "selection_policy": "parallel_limit_then_remaining_call_quota_prefix",
            "no_tool_contract_retries": NO_TOOL_CONTRACT_RETRIES,
            "provider_retry_policy": self.round_state(
                0, max_steps
            )["provider_retry_policy"],
        }


@dataclass(frozen=True)
class AdaptiveQueryCallQuotaConfig:
    """Adaptive Search/Expand policy with an exact per-query total-call budget.

    Unlike :class:`QueryCallQuotaConfig`, this condition deliberately leaves
    the Search/Expand mix and ordering to the Planner.  Only the total number
    of attempted tool calls is inherited from the frozen W2 trajectory.
    """

    condition: str
    query_id: str
    total_call_quota: int
    source_search_calls: int
    source_expand_calls: int
    source_run_fingerprint: str
    protocol_version: str = "p0_1_query_matched_v1"

    def __post_init__(self) -> None:
        normalized = str(self.condition).upper()
        object.__setattr__(self, "condition", normalized)
        if normalized != "W2-QM":
            raise ValueError("adaptive query-matched condition must be W2-QM")
        if not isinstance(self.query_id, str) or not self.query_id:
            raise ValueError("adaptive query-matched quota requires a query_id")
        for name in ("total_call_quota", "source_search_calls", "source_expand_calls"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.total_call_quota < 1:
            raise ValueError("adaptive total-call quota must be positive")
        if self.total_call_quota != self.source_total_calls:
            raise ValueError("adaptive total-call quota must match the frozen W2 total")
        if not isinstance(self.source_run_fingerprint, str) or not self.source_run_fingerprint:
            raise ValueError("adaptive query-matched quota requires the source W2 fingerprint")

    @property
    def source_total_calls(self) -> int:
        return self.source_search_calls + self.source_expand_calls

    @property
    def policy(self) -> str:
        return "query_matched_adaptive"

    @property
    def termination_policy(self) -> str:
        return "exact_query_call_quota"

    @property
    def suppresses_legacy_early_stop(self) -> bool:
        return True

    def validate(self, max_steps: int) -> "AdaptiveQueryCallQuotaConfig":
        if type(max_steps) is not int or max_steps < self.total_call_quota:
            raise ValueError(
                "adaptive query-matched max_steps must be at least the total call quota "
                "so a one-call-per-round Planner can finish"
            )
        return self

    def quota_state(self, executed_search_calls: int,
                    executed_expand_calls: int) -> dict:
        for name, value in (
            ("executed_search_calls", executed_search_calls),
            ("executed_expand_calls", executed_expand_calls),
        ):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        total_executed = executed_search_calls + executed_expand_calls
        if total_executed > self.total_call_quota:
            raise ValueError("executed calls exceed the adaptive total-call quota")
        total_remaining = self.total_call_quota - total_executed
        return {
            "search_target": None,
            "search_executed": executed_search_calls,
            "search_remaining": None,
            "expand_target": None,
            "expand_executed": executed_expand_calls,
            "expand_remaining": None,
            "total_target": self.total_call_quota,
            "total_executed": total_executed,
            "total_remaining": total_remaining,
            "exhausted": total_remaining == 0,
        }

    def is_complete(self, executed_search_calls: int,
                    executed_expand_calls: int) -> bool:
        return self.quota_state(executed_search_calls, executed_expand_calls)["exhausted"]

    def round_state(self, step_idx: int, max_steps: int, *,
                    executed_search_calls: int = 0,
                    executed_expand_calls: int = 0) -> dict:
        self.validate(max_steps)
        if type(step_idx) is not int or not 0 <= step_idx < max_steps:
            raise ValueError("step_idx must identify a round within max_steps")
        quota = self.quota_state(executed_search_calls, executed_expand_calls)
        if quota["exhausted"]:
            raise ValueError("adaptive query call quota is already exhausted")
        return {
            "condition": self.condition,
            "policy": self.policy,
            "phase": "adaptive",
            "allowed_tools": [SEARCH_TOOL, EXPAND_TOOL],
            "tool_choice": "required",
            # The existing same-round correction text is tool-specific.  Keep
            # it disabled for the dual-schema adaptive condition.
            "no_tool_contract_retries": 0,
            "provider_retry_policy": {
                "retryable_reasons": list(PROVIDER_RETRY_REASONS),
                "max_retries": PROVIDER_RETRIES,
                "backoff_seconds": list(PROVIDER_BACKOFF_SECONDS),
                "request_unchanged": True,
            },
            "round": step_idx + 1,
            "total_call_index": quota["total_executed"] + 1,
            "total_call_target": self.total_call_quota,
            "total_calls_remaining_before_this": quota["total_remaining"],
            "phase_start": quota["total_executed"] == 0,
            "phase_transition": False,
            "transitioned_from": None,
            "transitioned_to": None,
            "termination_policy": self.termination_policy,
            "call_quota_before": quota,
        }

    def to_dict(self, max_steps: int) -> dict:
        self.validate(max_steps)
        return {
            "protocol_version": self.protocol_version,
            "condition": self.condition,
            "policy": self.policy,
            "termination_policy": self.termination_policy,
            "budget_unit": "individual_tool_call",
            "max_steps_safety_cap": max_steps,
            "phase_order": ["adaptive"],
            "target_search_calls": None,
            "target_expand_calls": None,
            "target_total_calls": self.total_call_quota,
            "source": {
                "condition": "W2",
                "query_id": self.query_id,
                "run_fingerprint": self.source_run_fingerprint,
                "observed_search_calls": self.source_search_calls,
                "observed_expand_calls": self.source_expand_calls,
                "observed_total_calls": self.source_total_calls,
            },
            "tool_choice_policy": "dual_schema_generic_required",
            "selection_policy": "parallel_limit_then_remaining_total_call_quota_prefix",
            "no_tool_contract_retries": 0,
            "provider_retry_policy": self.round_state(
                0, max_steps
            )["provider_retry_policy"],
        }
