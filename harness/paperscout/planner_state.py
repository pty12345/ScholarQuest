"""Strict, auditable Planner-visible state for the S0--S3 2x2 ablation."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence


STATE_PROTOCOL = "planner_visible_state_2x2_v1"
INTENT_SCHEMA_VERSION = "structured_intent_v1"
STATE_MATRIX = {
    "S0": {"history_visible": False, "intent_visible": False},
    "S1": {"history_visible": True, "intent_visible": False},
    "S2": {"history_visible": False, "intent_visible": True},
    "S3": {"history_visible": True, "intent_visible": True},
}

_INTENT_KEYS = {
    "objective", "constraints", "comparison", "eligibility_logic", "ambiguities",
}
_CONSTRAINT_KEYS = {"id", "facet", "operator", "value", "source_span"}
_COMPARISON_KEYS = {"subject", "relation", "baseline", "metrics"}
_OPERATORS = {"include", "exclude", "compare"}
_FACETS = {"method", "task", "domain", "setting", "population", "dataset",
           "comparison", "scope", "metric", "evidence_type", "temporal", "other"}
_PLACEHOLDER_TEXT = {"...", "short literal objective", "literal constraint value"}


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StateConfig:
    condition: str
    protocol: str = STATE_PROTOCOL

    def __post_init__(self) -> None:
        condition = str(self.condition).upper()
        object.__setattr__(self, "condition", condition)
        if self.protocol != STATE_PROTOCOL or condition not in STATE_MATRIX:
            raise ValueError("Unsupported Planner-visible state protocol or condition")

    @property
    def history_visible(self) -> bool:
        return STATE_MATRIX[self.condition]["history_visible"]

    @property
    def intent_visible(self) -> bool:
        return STATE_MATRIX[self.condition]["intent_visible"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "protocol": self.protocol,
            **STATE_MATRIX[self.condition],
        }

    def cli_args(self, intent_state_file: str | Path) -> list[str]:
        return ["--state-condition", self.condition,
                "--intent-state-file", str(intent_state_file)]


@dataclass(frozen=True)
class StructuredIntent:
    objective: str
    constraints: tuple[dict[str, Any], ...]
    comparison: dict[str, Any]
    eligibility_logic: str
    ambiguities: tuple[str, ...]

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "StructuredIntent":
        if not isinstance(value, Mapping) or set(value) != _INTENT_KEYS:
            raise ValueError("Intent must contain exactly the structured_intent_v1 fields")
        objective = value["objective"]
        logic = value["eligibility_logic"]
        if (not isinstance(objective, str) or not objective.strip()
                or objective.strip().casefold() in _PLACEHOLDER_TEXT):
            raise ValueError("Intent objective must be a nonempty string")
        if not isinstance(logic, str):
            raise ValueError("Intent eligibility_logic must be a string")

        raw_constraints = value["constraints"]
        if not isinstance(raw_constraints, list):
            raise ValueError("Intent constraints must be a list")
        constraints: list[dict[str, Any]] = []
        identifiers: set[str] = set()
        for item in raw_constraints:
            if not isinstance(item, dict) or set(item) != _CONSTRAINT_KEYS:
                raise ValueError("Each intent constraint must contain exactly id/facet/operator/value/source_span")
            if any(not isinstance(item[key], str) or not item[key].strip()
                   for key in _CONSTRAINT_KEYS):
                raise ValueError("Intent constraint fields must be nonempty strings")
            if item["operator"] not in _OPERATORS:
                raise ValueError("Intent constraint operator must be include, exclude, or compare")
            if item["facet"] not in _FACETS:
                raise ValueError("Intent constraint facet is unsupported")
            if item["value"].strip().casefold() in _PLACEHOLDER_TEXT:
                raise ValueError("Intent constraint value must not be a template placeholder")
            if (item["operator"] == "compare") != (item["facet"] == "comparison"):
                raise ValueError("Intent comparison constraints require facet=comparison/operator=compare")
            if item["id"] in identifiers:
                raise ValueError("Intent constraint IDs must be unique")
            identifiers.add(item["id"])
            constraints.append(dict(item))

        comparison = value["comparison"]
        if not isinstance(comparison, dict) or set(comparison) != _COMPARISON_KEYS:
            raise ValueError("Intent comparison must contain exactly subject/relation/baseline/metrics")
        for key in ("subject", "relation", "baseline"):
            if comparison[key] is not None and (not isinstance(comparison[key], str)
                                                 or not comparison[key].strip()):
                raise ValueError(f"Intent comparison {key} must be null or a nonempty string")
            if isinstance(comparison[key], str) and comparison[key].strip().casefold() in _PLACEHOLDER_TEXT:
                raise ValueError("Intent comparison fields must not be template placeholders")
        if (not isinstance(comparison["metrics"], list)
                or any(not isinstance(item, str) or not item.strip()
                       for item in comparison["metrics"])):
            raise ValueError("Intent comparison metrics must be a list of nonempty strings")
        comparison_values = [comparison[key] for key in ("subject", "relation", "baseline")]
        if not (all(item is None for item in comparison_values)
                or all(isinstance(item, str) and item.strip() for item in comparison_values)):
            raise ValueError("Intent comparison fields must be all null or all nonempty strings")
        has_comparison = comparison["subject"] is not None
        has_compare_constraint = any(item["operator"] == "compare" for item in constraints)
        if has_comparison != has_compare_constraint:
            raise ValueError("Intent comparison object and comparison constraint must agree")

        ambiguities = value["ambiguities"]
        if (not isinstance(ambiguities, list)
                or any(not isinstance(item, str) or not item.strip() for item in ambiguities)):
            raise ValueError("Intent ambiguities must be a list of nonempty strings")
        logic = logic.strip()
        logic_ids = set(re.findall(r"\bc\d+\b", logic))
        if identifiers:
            if logic_ids != identifiers:
                raise ValueError("Intent eligibility_logic must reference every and only constraint ID")
            residue = re.sub(r"\bc\d+\b", " ", logic)
            residue = re.sub(r"\b(?:AND|OR)\b|[()\s]", "", residue)
            if residue:
                raise ValueError("Intent eligibility_logic has unsupported syntax")
        elif logic != "TRUE":
            raise ValueError("Intent eligibility_logic must be TRUE when there are no constraints")
        return cls(
            objective=objective.strip(),
            constraints=tuple(constraints),
            comparison={
                "subject": comparison["subject"],
                "relation": comparison["relation"],
                "baseline": comparison["baseline"],
                "metrics": list(comparison["metrics"]),
            },
            eligibility_logic=logic,
            ambiguities=tuple(ambiguities),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "objective": self.objective,
            "constraints": [dict(item) for item in self.constraints],
            "comparison": {
                **self.comparison, "metrics": list(self.comparison["metrics"]),
            },
            "eligibility_logic": self.eligibility_logic,
            "ambiguities": list(self.ambiguities),
        }

    def render(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True, indent=2)

    @property
    def sha256(self) -> str:
        return text_sha256(json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True,
                                      separators=(",", ":")))


@dataclass(frozen=True)
class IntentSidecar:
    records: Mapping[str, StructuredIntent]
    identity: Mapping[str, Any]


def load_intent_sidecar(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> IntentSidecar:
    """Load a frozen JSONL sidecar and bind every experiment row to its query hash."""
    sidecar_path = Path(path)
    raw = sidecar_path.read_bytes()
    records: dict[str, StructuredIntent] = {}
    question_hashes: dict[str, str] = {}
    schema_versions: set[str] = set()
    with sidecar_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Intent sidecar line {line_number} is not valid JSON") from exc
            expected = {"query_id", "question_sha256", "schema_version", "intent"}
            if not isinstance(item, dict) or set(item) != expected:
                raise ValueError(f"Intent sidecar line {line_number} has invalid fields")
            query_id = item["query_id"]
            question_hash = item["question_sha256"]
            schema_version = item["schema_version"]
            if (not isinstance(query_id, str) or not query_id
                    or query_id in records):
                raise ValueError("Intent sidecar query IDs must be nonempty and unique")
            if (not isinstance(question_hash, str) or len(question_hash) != 64
                    or any(char not in "0123456789abcdef" for char in question_hash)):
                raise ValueError("Intent sidecar question_sha256 must be lowercase SHA-256")
            if schema_version != INTENT_SCHEMA_VERSION:
                raise ValueError("Unsupported intent sidecar schema version")
            records[query_id] = StructuredIntent.from_mapping(item["intent"])
            question_hashes[query_id] = question_hash
            schema_versions.add(schema_version)

    if not records:
        raise ValueError("Intent sidecar is empty")
    for row in rows:
        query_id = row.get("query_id")
        question = row.get("question")
        if query_id not in records:
            raise ValueError(f"Intent sidecar is missing query {query_id}")
        if not isinstance(question, str) or question_hashes[query_id] != text_sha256(question):
            raise ValueError(f"Intent sidecar question hash does not match query {query_id}")
    identity = {
        "protocol": STATE_PROTOCOL,
        "schema_version": next(iter(schema_versions)),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "record_count": len(records),
    }
    return IntentSidecar(records=records, identity=identity)


@dataclass(frozen=True)
class PlannerStateSnapshot:
    condition: str
    prompt: str
    query_sha256: str
    paper_context_sha256: str
    history_visible: bool
    runtime_history_action_count: int
    visible_history_sha256: str | None
    intent_visible: bool
    intent_sha256: str

    def metadata(self) -> dict[str, Any]:
        return {
            "protocol": STATE_PROTOCOL,
            "condition": self.condition,
            "query_sha256": self.query_sha256,
            "paper_context_sha256": self.paper_context_sha256,
            "history_visible": self.history_visible,
            "runtime_history_action_count": self.runtime_history_action_count,
            "visible_history_sha256": self.visible_history_sha256,
            "intent_visible": self.intent_visible,
            "intent_sha256": self.intent_sha256,
            "rendered_prompt_sha256": text_sha256(self.prompt),
        }


def build_planner_state_snapshot(*, config: StateConfig, user_query: str,
                                 paper_context: str, history_actions: str,
                                 runtime_history_action_count: int,
                                 intent: StructuredIntent,
                                 date_range_instruction: str) -> PlannerStateSnapshot:
    if not isinstance(runtime_history_action_count, int) or runtime_history_action_count < 0:
        raise ValueError("runtime_history_action_count must be a nonnegative integer")
    sections = ["### User Query", user_query]
    if config.intent_visible:
        sections.extend(["### Structured Intent State", intent.render()])
    visible_history = None
    # Omit the empty first-round History section so S0=S1 and S2=S3 at round one.
    if config.history_visible and runtime_history_action_count:
        visible_history = history_actions
        sections.extend(["### Executed Actions", visible_history])
    sections.extend([
        "### Paper List", paper_context,
        "### Instructions",
        "Treat the User Query as the authoritative task definition. Analyze the visible task state "
        "and Paper List to choose complementary Search or Expand actions. Enclose your analysis of "
        "the state and decision logic within `<analysis>...</analysis>` tags.\n"
        "**You support parallel tool calling.** Output multiple tool calls in one step when several "
        "independent actions are valuable. Avoid redundant actions using only the information visible "
        "above. Do not relax or reverse explicit inclusion, exclusion, or comparison requirements.\n"
        + date_range_instruction,
        "### Output Format",
        "<analysis>\n[Your analysis of the current state and decision logic...]\n</analysis>\n"
        "<tool_call>\n[Tool call 1]\n</tool_call>\n"
        "<tool_call>\n[Tool call 2]\n</tool_call>\n...",
    ])
    prompt = "\n".join(sections) + "\n"
    return PlannerStateSnapshot(
        condition=config.condition,
        prompt=prompt,
        query_sha256=text_sha256(user_query),
        paper_context_sha256=text_sha256(paper_context),
        history_visible=config.history_visible,
        runtime_history_action_count=runtime_history_action_count,
        visible_history_sha256=(text_sha256(visible_history)
                                if visible_history is not None else None),
        intent_visible=config.intent_visible,
        intent_sha256=intent.sha256,
    )
