import argparse
import asyncio
import hashlib
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Optional

import env_config  # noqa: F401
from paper_agent import PaperSearchAgent
from utils import parse_year_month_str
from runtime_io import atomic_write_json, fingerprint, load_dataset, project_path, validate_result
from workflow_policy import (
    AdaptiveQueryCallQuotaConfig,
    QUERY_MATCHED_CONDITIONS,
    WORKFLOW_CONDITIONS,
    QueryCallQuotaConfig,
    WorkflowConfig,
)
from paper_context import ContextConfig, MODES
from planner_state import STATE_MATRIX, StateConfig, load_intent_sidecar


def get_logger(save_dir: str, idx: int) -> logging.Logger:
    log_save_dir = os.path.join(save_dir, "logs")
    os.makedirs(log_save_dir, exist_ok=True)

    log_path = os.path.join(log_save_dir, f"Falcon_{idx}.log")

    logger = logging.getLogger(f"Falcon_v2_{idx}")
    logger.setLevel(logging.INFO)
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()
    logger.propagate = False
    # Exceptions from third-party APIs must not put credentials in text logs.
    from run_eval_100 import PrivateLogFilter
    logger.filters.clear()
    logger.addFilter(PrivateLogFilter(tuple(os.getenv(name) for name in
                     ("PAPER_AGENT_V2_API_KEY", "PAPER_SEARCH_V2_API_KEY")
                     if os.getenv(name) != os.getenv("PAPER_AGENT_V2_MODEL_NAME"))))

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s - %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def get_thought_log_path(save_dir: str, idx: int) -> str:
    thought_log_save_dir = os.path.join(save_dir, "th_logs")
    os.makedirs(thought_log_save_dir, exist_ok=True)

    thought_log_path = os.path.join(thought_log_save_dir, f"Falcon_{idx}.log")
    return thought_log_path


def _cli_year_month(value: str) -> str:
    parse_year_month_str(value)
    return value.strip()


def _normalize_optional_year_month(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    normalized = str(value).strip()
    if normalized.lower() == "none" or not normalized:
        return None
    return _cli_year_month(normalized)


async def run_single_query(
    logger: logging.Logger,
    query: str,
    save_path: str,
    *,
    thought_log_path: Optional[str] = None,
    paper_from_month: Optional[str] = None,
    paper_to_month: Optional[str] = None,
    query_id: Optional[str] = None,
    dataset_index: Optional[int] = None,
    run_fingerprint: Optional[str] = None,
    max_steps: int = 15,
    max_parallel_calls: int = 5,
    query_timeout: float = 300,
    shared_limits=None,
    context_config=None,
    workflow_config=None,
    state_config=None,
    intent_state=None,
) -> None:
    extra = shared_limits.agent_kwargs() if shared_limits is not None else {}
    if context_config is not None:
        extra["context_config"] = context_config
    if workflow_config is not None:
        extra["workflow_config"] = workflow_config
    if state_config is not None:
        extra["state_config"] = state_config
        extra["intent_state"] = intent_state
    agent = PaperSearchAgent(
        logger,
        thought_log_path=thought_log_path,
        paper_from_month=paper_from_month,
        paper_to_month=paper_to_month,
        max_steps=max_steps,
        max_parallel_calls=max_parallel_calls,
        **extra,
    )
    try:
        await asyncio.wait_for(agent.run(query, save_path, query_id=query_id,
                                        dataset_index=dataset_index, run_fingerprint=run_fingerprint), timeout=query_timeout)
    finally:
        await agent.close()


class SharedLimits:
    """One event loop/run; not four independent copies of backend limits."""
    def __init__(self, query_concurrency, selector_concurrency, search_concurrency, detail_concurrency):
        self.planner = threading.BoundedSemaphore(query_concurrency)
        self.selector = asyncio.Semaphore(selector_concurrency)
        self.search = asyncio.Semaphore(search_concurrency)
        self.detail = asyncio.Semaphore(detail_concurrency)

    def agent_kwargs(self):
        return {"planner_semaphore": self.planner, "selector_semaphore": self.selector,
                "search_semaphore": self.search, "detail_semaphore": self.detail}


def build_run_settings(*, max_steps, max_parallel_calls, query_timeout, paper_from, paper_to,
                       context_config=None, workflow_config=None, workflow_plan=None,
                       state_config=None,
                       intent_sidecar_identity=None):
    # Scheduling does not change the semantic identity: allow concurrency tuning
    # on resume, and preserve all previous 4b/Qwen result fingerprints.
    settings = {
        "max_steps": max_steps, "max_parallel_calls": max_parallel_calls,
        "query_timeout": query_timeout, "paper_from": paper_from, "paper_to": paper_to,
        **{name: os.getenv(name) for name in [
            "PAPER_SEARCH_V2_BASE_URL", "PAPER_AGENT_V2_API_BASE", "PAPER_AGENT_V2_MODEL_NAME",
            "PAPER_AGENT_V2_SELECTOR_URL", "PAPER_AGENT_V2_SELECTOR_MODEL", "PAPER_AGENT_V2_SEARCH_SOURCE",
            "PAPER_AGENT_V2_DISPLAY_ABSTRACT_WORDS", "PAPER_AGENT_V2_SELECTOR_ABSTRACT_WORDS",
            "PAPER_AGENT_V2_SELECTOR_CONCURRENCY", "PAPER_AGENT_V2_SEARCH_FETCH_MULT", "PAPER_AGENT_V2_MAX_TOLERANCE",
            "PAPER_AGENT_V2_PLANNER_TIMEOUT", "PAPER_AGENT_V2_SELECTOR_TIMEOUT",
        ]},
    }
    if os.getenv("PAPER_AGENT_V2_ENABLE_THINKING") is not None:
        settings["PAPER_AGENT_V2_ENABLE_THINKING"] = os.environ["PAPER_AGENT_V2_ENABLE_THINKING"]
    # Opt-in only: previous 4b/Qwen fingerprints remain exactly unchanged.
    for name in ("PAPER_AGENT_V2_TEMPERATURE", "PAPER_AGENT_V2_TOOL_PARSER", "PAPER_AGENT_V2_PROMPT_FORMAT",
                 "PAPER_AGENT_V2_TOOL_PARSE_RETRIES", "PAPER_AGENT_V2_THINKING_FORMAT",
                 "PAPER_AGENT_V2_PLANNER_GUARD", "PAPER_AGENT_V2_PLANNER_GUARD_RETRIES",
                 "PAPER_AGENT_V2_PLANNER_MAX_TOKENS", "PAPER_AGENT_V2_PLANNER_HTTP_RETRIES",
                 "PAPER_AGENT_V2_PLANNER_SEED"):
        if os.getenv(name) is not None:
            settings[name] = os.environ[name]
    if context_config is not None:
        settings["context"] = context_config.to_dict()
    if workflow_config is not None and workflow_plan is not None:
        raise ValueError("workflow_config and workflow_plan are mutually exclusive")
    if workflow_config is not None:
        settings["workflow"] = workflow_config.to_dict(max_steps)
    elif workflow_plan is not None:
        settings["workflow"] = dict(workflow_plan)
    if state_config is not None:
        if intent_sidecar_identity is None:
            raise ValueError("State experiments require the frozen intent sidecar identity")
        settings["state"] = state_config.to_dict()
        settings["intent_state_dataset"] = dict(intent_sidecar_identity)
    elif intent_sidecar_identity is not None:
        raise ValueError("intent_sidecar_identity requires state_config")
    return settings


async def run_query_batch(rows, statuses, details_dir, save_dir, run_id, persist_manifest,
                          args, paper_from, paper_to):
    shared = SharedLimits(args.query_concurrency, args.selector_global_concurrency,
                          args.search_global_concurrency, args.detail_global_concurrency)
    for round_index in range(args.retry_rounds):
        queue = asyncio.Queue()
        for idx, row in enumerate(rows):
            save_path = details_dir / f"Falcon_{idx}.json"
            if save_path.exists():
                try:
                    validate_result(json.loads(save_path.read_text(encoding="utf-8")), row, run_fingerprint=run_id)
                    statuses[idx].update(status="completed", error=None)
                    continue
                except (OSError, ValueError, TypeError, KeyError):
                    archive_dir = details_dir / "archive"
                    archive_dir.mkdir(exist_ok=True)
                    save_path.replace(archive_dir / f"Falcon_{idx}.{time.time_ns()}.json")
            statuses[idx]["status"] = "pending"
            queue.put_nowait(idx)
        persist_manifest()
        if queue.empty():
            break

        async def worker():
            while True:
                try:
                    idx = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                row = rows[idx]
                save_path = details_dir / f"Falcon_{idx}.json"
                logger = get_logger(str(save_dir), idx)
                started = time.monotonic()
                statuses[idx].update(status="running", attempts=statuses[idx]["attempts"] + 1, error=None,
                                     last_started_at=datetime.now(timezone.utc).isoformat())
                persist_manifest()
                logger.info("Attempt %d for %s", statuses[idx]["attempts"], row["query_id"])
                print(f"{row['query_id']}: started (attempt {statuses[idx]['attempts']})", flush=True)
                try:
                    await run_single_query(
                        logger, row["question"], str(save_path),
                        thought_log_path=get_thought_log_path(str(save_dir), idx),
                        paper_from_month=paper_from, paper_to_month=paper_to,
                        query_id=row["query_id"], dataset_index=idx, run_fingerprint=run_id,
                        max_steps=args.max_steps, max_parallel_calls=args.max_parallel_calls,
                        query_timeout=args.query_timeout, shared_limits=shared,
                        context_config=getattr(args, "context_config", None),
                        workflow_config=(
                            (getattr(args, "workflow_configs", None) or {}).get(row["query_id"])
                            or getattr(args, "workflow_config", None)
                        ),
                        state_config=getattr(args, "state_config", None),
                        intent_state=(getattr(args, "intent_states", {}) or {}).get(row["query_id"]),
                    )
                    validate_result(json.loads(save_path.read_text(encoding="utf-8")), row, run_fingerprint=run_id)
                    statuses[idx].update(status="completed", error=None)
                    print(f"{row['query_id']}: completed", flush=True)
                except asyncio.CancelledError:
                    statuses[idx].update(status="interrupted", error="Query cancelled; safe to resume")
                    raise
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                    for name in ("PAPER_AGENT_V2_API_KEY", "PAPER_SEARCH_V2_API_KEY"):
                        secret = os.getenv(name)
                        if secret:
                            error = error.replace(secret, "[REDACTED]")
                    statuses[idx].update(status="failed", error=error)
                    print(f"{row['query_id']}: failed: {error}", flush=True)
                finally:
                    statuses[idx].update(last_finished_at=datetime.now(timezone.utc).isoformat(),
                                         last_elapsed_seconds=round(time.monotonic() - started, 3))
                    for handler in logger.handlers:
                        handler.close()
                    logger.handlers.clear()
                    queue.task_done()
                    persist_manifest()

        workers = [asyncio.create_task(worker()) for _ in range(min(args.query_concurrency, queue.qsize()))]
        try:
            await asyncio.gather(*workers)
        finally:
            for task in workers:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*workers, return_exceptions=True)


def load_existing_ids(details_dir: str) -> set[int]:
    existing_ids: set[int] = set()
    if not os.path.exists(details_dir):
        return existing_ids

    for fname in os.listdir(details_dir):
        if not (fname.startswith("Falcon_") and fname.endswith(".json")):
            continue
        try:
            existing_ids.add(int(fname[:-5].split("_")[1]))
        except Exception:
            continue
    return existing_ids


def load_query_matched_workflow(path, rows, condition, max_steps):
    """Load and bind frozen W2 call counts to this exact dataset cohort."""
    sidecar_path = project_path(path).resolve()
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Query-matched quota sidecar must use schema_version=1")
    source = payload.get("source")
    records = payload.get("queries")
    if not isinstance(source, dict) or not isinstance(records, list):
        raise ValueError("Query-matched quota sidecar lacks source/queries")
    source_fingerprint = source.get("run_fingerprint")
    if not isinstance(source_fingerprint, str) or not source_fingerprint:
        raise ValueError("Query-matched quota sidecar lacks the W2 run fingerprint")
    by_id = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Every query-matched quota record must be an object")
        query_id = record.get("query_id")
        if not isinstance(query_id, str) or not query_id or query_id in by_id:
            raise ValueError("Query-matched quota query_id is invalid or duplicated")
        search_calls = record.get("w2_search_calls")
        expand_calls = record.get("w2_expand_calls")
        if type(search_calls) is not int or search_calls < 0:
            raise ValueError(f"Invalid W2 Search count for {query_id}")
        if type(expand_calls) is not int or expand_calls < 0:
            raise ValueError(f"Invalid W2 Expand count for {query_id}")
        if record.get("w2_total_calls") != search_calls + expand_calls:
            raise ValueError(f"W2 total count mismatch for {query_id}")
        by_id[query_id] = record

    expected_ids = [row["query_id"] for row in rows]
    if set(by_id) != set(expected_ids) or len(by_id) != len(expected_ids):
        raise ValueError("Query-matched quota IDs must exactly match the selected dataset")

    configs = {}
    for query_id in expected_ids:
        record = by_id[query_id]
        source_search = record["w2_search_calls"]
        source_expand = record["w2_expand_calls"]
        if condition == "W0-QM":
            target_search, target_expand = source_search + source_expand, 0
        elif condition == "W1-QM":
            target_search, target_expand = source_search, source_expand
        elif condition == "W2-QM":
            configs[query_id] = AdaptiveQueryCallQuotaConfig(
                condition=condition,
                query_id=query_id,
                total_call_quota=source_search + source_expand,
                source_search_calls=source_search,
                source_expand_calls=source_expand,
                source_run_fingerprint=source_fingerprint,
            ).validate(max_steps)
            continue
        else:
            raise ValueError(f"Unsupported query-matched condition: {condition}")
        configs[query_id] = QueryCallQuotaConfig(
            condition=condition,
            query_id=query_id,
            search_call_quota=target_search,
            expand_call_quota=target_expand,
            source_search_calls=source_search,
            source_expand_calls=source_expand,
            source_run_fingerprint=source_fingerprint,
        ).validate(max_steps)

    sidecar_sha256 = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
    plan = {
        "protocol_version": "p0_1_query_matched_v1",
        "condition": condition,
        "policy": (
            "query_matched_search_only"
            if condition == "W0-QM"
            else "query_matched_search_then_expand"
            if condition == "W1-QM"
            else "query_matched_adaptive"
        ),
        "termination_policy": "exact_query_call_quota",
        "budget_unit": "individual_tool_call",
        "max_steps_safety_cap": max_steps,
        "quota_sidecar": {
            "name": sidecar_path.name,
            "sha256": sidecar_sha256,
        },
        "source": dict(source),
        "queries": [configs[query_id].to_dict(max_steps) for query_id in expected_ids],
    }
    return configs, plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run paper search agent over a JSONL query file.")
    parser.add_argument(
        "--paper-from",
        dest="paper_from",
        default=None,
        metavar="YYYY-MM",
        help="Inclusive start month for search (YYYY-MM). Omit or use 'none' for no lower bound. "
        "Overrides env PAPER_AGENT_V2_PAPER_FROM when set.",
    )
    parser.add_argument(
        "--paper-to",
        dest="paper_to",
        default=None,
        metavar="YYYY-MM",
        help="Inclusive end month for search (YYYY-MM). Omit or use 'none' for no upper bound. "
        "Overrides env PAPER_AGENT_V2_PAPER_TO when set.",
    )
    parser.add_argument("--dataset", default=os.getenv("PAPER_AGENT_V2_DATASET", ""))
    parser.add_argument("--save-dir", default=os.getenv("PAPER_AGENT_V2_SAVE_DIR", ""))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--context-mode", choices=MODES, default=None,
                        help="Opt-in context experiment; omission preserves the legacy fingerprint")
    parser.add_argument("--context-seed", type=int, default=None)
    parser.add_argument("--workflow-condition",
                        choices=WORKFLOW_CONDITIONS + QUERY_MATCHED_CONDITIONS, default=None,
                        help="Opt-in P0-1 workflow condition; omission preserves the legacy W2 fingerprint")
    parser.add_argument("--workflow-search-rounds", type=int, default=None,
                        help="Number of initial Search rounds; required only for W1")
    parser.add_argument("--workflow-call-budget-file", default=None,
                        help="Frozen per-query W2 call counts; required for query-matched workflows")
    parser.add_argument("--state-condition", choices=tuple(STATE_MATRIX), default=None,
                        help="Opt-in S0--S3 Planner-visible State experiment")
    parser.add_argument("--intent-state-file", default=None,
                        help="Frozen structured-intent JSONL; required for every State arm")
    parser.add_argument("--max-steps", type=int, default=int(os.getenv("PAPER_AGENT_V2_MAX_STEPS", "15")))
    parser.add_argument("--max-parallel-calls", type=int, default=int(os.getenv("PAPER_AGENT_V2_MAX_PARALLEL_CALLS", "5")))
    parser.add_argument("--retry-rounds", type=int, default=int(os.getenv("PAPER_AGENT_V2_RETRY_ROUNDS", "10")))
    parser.add_argument("--query-timeout", type=float, default=float(os.getenv("PAPER_AGENT_V2_QUERY_TIMEOUT", "300")))
    parser.add_argument("--query-concurrency", type=int, default=1, help="同时执行多少题；与每轮工具并发是两回事")
    parser.add_argument("--selector-global-concurrency", type=int,
                        default=int(os.getenv("PAPER_AGENT_V2_SELECTOR_CONCURRENCY", "8")))
    parser.add_argument("--search-global-concurrency", type=int, default=16)
    parser.add_argument("--detail-global-concurrency", type=int, default=16)
    args = parser.parse_args()

    paper_from = _normalize_optional_year_month(
        args.paper_from if args.paper_from is not None else os.getenv("PAPER_AGENT_V2_PAPER_FROM")
    )
    paper_to = _normalize_optional_year_month(
        args.paper_to if args.paper_to is not None else os.getenv("PAPER_AGENT_V2_PAPER_TO")
    )
    if paper_from is not None and paper_to is not None:
        if parse_year_month_str(paper_from) > parse_year_month_str(paper_to):
            raise ValueError(f"--paper-from {paper_from} must be earlier than or equal to --paper-to {paper_to}")

    if not args.dataset or not args.save_dir:
        parser.error("Set --dataset and --save-dir, or their environment variables")
    if min(args.max_steps, args.max_parallel_calls, args.retry_rounds, args.query_timeout) <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("All run limits must be positive")
    if min(args.query_concurrency, args.selector_global_concurrency,
           args.search_global_concurrency, args.detail_global_concurrency) < 1 or args.query_concurrency > 32:
        parser.error("Backend concurrency limits must be positive; query concurrency must be 1..32")
    if args.context_mode is None and args.context_seed is not None:
        parser.error("--context-seed requires a shuffled --context-mode")
    args.context_config = (ContextConfig(args.context_mode, args.context_seed)
                           if args.context_mode is not None else None)
    if args.workflow_condition in QUERY_MATCHED_CONDITIONS:
        if args.workflow_search_rounds is not None:
            parser.error("Query-matched workflows do not accept --workflow-search-rounds")
        if args.workflow_call_budget_file is None:
            parser.error("Query-matched workflows require --workflow-call-budget-file")
        args.workflow_config = None
    elif args.workflow_condition is None:
        if args.workflow_search_rounds is not None:
            parser.error("--workflow-search-rounds requires --workflow-condition W1")
        if args.workflow_call_budget_file is not None:
            parser.error("--workflow-call-budget-file requires a query-matched workflow")
        args.workflow_config = None
    else:
        if args.workflow_call_budget_file is not None:
            parser.error("--workflow-call-budget-file requires a query-matched workflow")
        try:
            args.workflow_config = WorkflowConfig(
                args.workflow_condition, args.workflow_search_rounds
            ).validate(args.max_steps)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
    dataset_path = project_path(args.dataset)
    save_dir = project_path(args.save_dir)
    rows = load_dataset(dataset_path)
    if args.limit is not None:
        rows = rows[:args.limit]
    if args.workflow_condition in QUERY_MATCHED_CONDITIONS:
        try:
            args.workflow_configs, args.workflow_plan = load_query_matched_workflow(
                args.workflow_call_budget_file, rows, args.workflow_condition, args.max_steps
            )
        except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
            parser.error(str(exc))
    else:
        args.workflow_configs = None
        args.workflow_plan = None
    if (args.state_condition is None) != (args.intent_state_file is None):
        parser.error("--state-condition and --intent-state-file must be provided together")
    if args.state_condition is None:
        args.state_config = None
        args.intent_states = None
        intent_sidecar_identity = None
    else:
        args.state_config = StateConfig(args.state_condition)
        try:
            sidecar = load_intent_sidecar(project_path(args.intent_state_file), rows)
        except (OSError, TypeError, ValueError) as exc:
            parser.error(str(exc))
        args.intent_states = sidecar.records
        intent_sidecar_identity = sidecar.identity
    settings = build_run_settings(max_steps=args.max_steps, max_parallel_calls=args.max_parallel_calls,
                                  query_timeout=args.query_timeout, paper_from=paper_from, paper_to=paper_to,
                                  context_config=args.context_config,
                                  workflow_config=args.workflow_config,
                                  workflow_plan=args.workflow_plan,
                                  state_config=args.state_config,
                                  intent_sidecar_identity=intent_sidecar_identity)
    run_id = fingerprint({"dataset": rows, "settings": settings})
    dataset_id = fingerprint({"dataset": rows})
    manifest_path = save_dir / "run_manifest.json"
    previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if previous_manifest and previous_manifest.get("run_fingerprint") != run_id:
        raise ValueError("Output directory belongs to another dataset/configuration; choose a new --save-dir")
    details_dir = save_dir / "details"
    details_dir.mkdir(parents=True, exist_ok=True)
    statuses = [{"query_id": row["query_id"], "dataset_index": i, "status": "pending", "attempts": 0} for i, row in enumerate(rows)]
    previous_statuses = {row["query_id"]: row for row in previous_manifest.get("queries", [])}
    for status in statuses:
        previous = previous_statuses.get(status["query_id"], {})
        status["attempts"] = previous.get("attempts", 0)
        status["error"] = previous.get("error")
        for key in ("last_started_at", "last_finished_at", "last_elapsed_seconds"):
            if key in previous:
                status[key] = previous[key]
    execution = {"query_concurrency": args.query_concurrency, "planner_global_concurrency": args.query_concurrency,
                 "selector_global_concurrency": args.selector_global_concurrency,
                 "search_global_concurrency": args.search_global_concurrency,
                 "detail_global_concurrency": args.detail_global_concurrency, "retry_rounds": args.retry_rounds}
    execution_history = list(previous_manifest.get("execution_history", []))
    execution_history.append({"started_at": datetime.now(timezone.utc).isoformat(), **execution})
    def persist_manifest():
        atomic_write_json(manifest_path, {
            "run_fingerprint": run_id, "dataset": str(dataset_path), "settings": settings,
            "dataset_fingerprint": dataset_id,
            "execution": execution, "execution_history": execution_history,
            "expected_queries": len(rows), "completed_queries": sum(row["status"] == "completed" for row in statuses),
            "running_queries": sum(row["status"] == "running" for row in statuses),
            "pending_queries": sum(row["status"] == "pending" for row in statuses),
            "failed_queries": sum(row["status"] == "failed" for row in statuses), "queries": statuses,
        })
    persist_manifest()
    asyncio.run(run_query_batch(rows, statuses, details_dir, save_dir, run_id, persist_manifest,
                                args, paper_from, paper_to))
    completed = sum(row["status"] == "completed" for row in statuses)
    print(f"Completed queries: {completed}/{len(rows)}", flush=True)
    raise SystemExit(0 if completed == len(rows) else 1)
