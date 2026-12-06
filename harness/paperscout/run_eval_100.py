"""One-command full-configuration evaluation of exactly 100 ScholarQuest queries."""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Optional

from runtime_io import PROJECT_ROOT, atomic_write_json, fingerprint, load_dataset, project_path
from service_routing import uses_replica_gateway


FULL_LIMITS = {"max_steps": 15, "max_parallel_calls": 5, "query_timeout": 900, "retry_rounds": 2}
TUNNEL_SCRIPT = PROJECT_ROOT / "scripts/local_eval_tunnel.sh"
REPLICA_TUNNEL_SCRIPT = PROJECT_ROOT / "services/replica_tunnel.sh"
TUNNEL_LOG = PROJECT_ROOT / ".runtime/ssh_tunnel.log"


def build_commands(dataset: Path, output: Path, python: str = sys.executable, *,
                   query_concurrency=1, selector_global_concurrency=8,
                   search_global_concurrency=16, detail_global_concurrency=16,
                   planner_tool_probe=False, context_config=None, workflow_config=None,
                   state_config=None, intent_state_path: Optional[Path] = None) -> dict[str, list[str]]:
    if (state_config is None) != (intent_state_path is None):
        raise ValueError("state_config and intent_state_path must be provided together")
    commands = {
        "preflight": [python, str(PROJECT_ROOT / "check_services.py"), "--dataset", str(dataset),
                      "--output", str(output / "service_preflight.json")],
        "agent": [python, str(PROJECT_ROOT / "run_paper_agent.py"), "--dataset", str(dataset), "--save-dir", str(output),
                  "--max-steps", "15", "--max-parallel-calls", "5", "--query-timeout", "900", "--retry-rounds", "2"],
        "evaluation": [python, str(PROJECT_ROOT / "evaluation.py"), "--dataset", str(dataset),
                       "--save-dir", str(output / "details"), "--output", str(output / "metrics.json")],
    }
    commands["agent"].extend(["--query-concurrency", str(query_concurrency),
                              "--selector-global-concurrency", str(selector_global_concurrency),
                              "--search-global-concurrency", str(search_global_concurrency),
                              "--detail-global-concurrency", str(detail_global_concurrency)])
    if planner_tool_probe:
        commands["preflight"].append("--planner-tool-probe")
    if context_config is not None:
        commands["agent"].extend(context_config.cli_args())
    if workflow_config is not None:
        commands["agent"].extend(workflow_config.cli_args())
    if state_config is not None:
        commands["agent"].extend(state_config.cli_args(intent_state_path))
    return commands


def validate_input(dataset: Path, output: Path) -> list[dict]:
    rows = load_dataset(dataset)
    if len(rows) != 100:
        raise ValueError(f"必须恰好评测 100 条，当前输入有 {len(rows)} 条；拒绝启动")
    if output.resolve() in {PROJECT_ROOT.resolve(), dataset.parent.resolve()} or output.is_file():
        raise ValueError("输出应使用独立结果目录，不能使用项目根目录、数据目录或数据文件")
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("dataset_fingerprint") != fingerprint({"dataset": rows}):
            raise ValueError("已有输出属于其他数据；请用 --output 指定新目录")
        for key in ("max_steps", "max_parallel_calls", "query_timeout"):
            if manifest.get("settings", {}).get(key) != FULL_LIMITS[key]:
                raise ValueError("已有输出不是相同完整配置；请用 --output 指定新目录")
    return rows


@contextmanager
def output_lock(output: Path):
    """macOS/Linux advisory lock; released automatically even after interruption."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".eval_100.lock").open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("同一输出目录已有评测在运行；拒绝重复启动") from exc
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(str(os.getpid()) + "\n")
            handle.flush()
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class PrivateLogFilter(logging.Filter):
    def __init__(self, secrets):
        super().__init__()
        self.secrets = tuple(secret for secret in secrets if secret)

    def filter(self, record):
        message = record.getMessage()
        for secret in self.secrets:
            message = message.replace(secret, "[REDACTED]")
        record.msg, record.args = message, ()
        return True


def get_logger(output: Path, *, secrets=()) -> logging.Logger:
    logger = logging.getLogger("paperscout.full100")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()
    for log_filter in list(logger.filters):
        if isinstance(log_filter, PrivateLogFilter):
            logger.removeFilter(log_filter)
    if secrets:
        logger.addFilter(PrivateLogFilter(secrets))
    formatter = logging.Formatter("%(asctime)s - %(message)s")
    for handler in [logging.StreamHandler(sys.stdout), logging.FileHandler(output / "launcher.log", encoding="utf-8")]:
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def stream_command(command: list[str], logger: logging.Logger) -> int:
    # argv lists preserve Chinese/spaces; no shell interpolation or secret logging.
    with subprocess.Popen(command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
        try:
            for line in process.stdout:
                logger.info(line.rstrip())
            return process.wait()
        except BaseException:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            raise


def required_tunnel_scripts():
    # The original tunnel also carries the shared search service on port 4000.
    return [TUNNEL_SCRIPT] + ([REPLICA_TUNNEL_SCRIPT] if uses_replica_gateway() else [])


def start_tunnel(logger: logging.Logger, *, scripts=None) -> None:
    # ssh -fN (including its ProxyJump child) keeps inherited output descriptors
    # open after the launcher exits. PIPE/communicate would wait for the entire
    # tunnel lifetime, incorrectly timing out even after a successful start.
    # A regular file preserves diagnostics without waiting for pipe EOF.
    TUNNEL_LOG.parent.mkdir(parents=True, exist_ok=True)
    scripts = required_tunnel_scripts() if scripts is None else scripts
    deadline = time.monotonic() + 35
    with TUNNEL_LOG.open("a+", encoding="utf-8") as tunnel_log:
        for script in scripts:
            tunnel_log.seek(0, os.SEEK_END)
            start_offset = tunnel_log.tell()
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired([str(script)], 35)
                result = subprocess.run(["bash", str(script), "start"], cwd=PROJECT_ROOT,
                                        stdin=subprocess.DEVNULL, stdout=tunnel_log,
                                        stderr=subprocess.STDOUT, text=True, timeout=remaining)
            except subprocess.TimeoutExpired as exc:
                tunnel_log.seek(start_offset)
                detail = tunnel_log.read()[-4000:].strip()
                raise RuntimeError(f"SSH 转发启动超过 35 秒：{detail or '未收到 SSH 输出'}；日志：{TUNNEL_LOG}") from exc
            if result.returncode:
                tunnel_log.seek(start_offset)
                detail = tunnel_log.read()[-4000:].strip()
                raise RuntimeError(f"SSH 转发启动失败（退出码 {result.returncode}）："
                                   f"{detail or '未收到 SSH 输出'}；日志：{TUNNEL_LOG}")
    logger.info("所需 SSH 转发已就绪：%s", ", ".join(script.name for script in scripts))


class RunMonitor:
    def __init__(self, output: Path, logger: logging.Logger, manage_tunnel: bool, *, expected_queries=100):
        self.output, self.logger, self.manage_tunnel = output, logger, manage_tunnel
        self.expected_queries = expected_queries
        self.tunnel_scripts = required_tunnel_scripts()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="paperscout-monitor", daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.stop_event.set()
        if self.thread.ident is not None:
            # A reconnect may be in flight; wait for its bounded subprocess
            # before closing the log handlers. Also safe if SSH startup failed.
            self.thread.join(timeout=50)

    def check_tunnels(self):
        for script in self.tunnel_scripts:
            status = subprocess.run(["bash", str(script), "status"], cwd=PROJECT_ROOT,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
            if status.returncode:
                self.logger.warning("SSH 转发断开（%s），正在重连", script.name)
                start_tunnel(self.logger, scripts=self.tunnel_scripts)
                break

    def _run(self):
        ticks = 0
        while not self.stop_event.wait(10):
            ticks += 1
            if self.manage_tunnel:
                try:
                    self.check_tunnels()
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    self.logger.warning("重连未成功，下一次检查将继续尝试：%s", exc)
            if ticks % 3 == 0:
                try:
                    manifest = json.loads((self.output / "run_manifest.json").read_text(encoding="utf-8"))
                    self.logger.info("进度：完成 %s/%s，运行中 %s，待跑 %s，失败 %s；逐题轨迹见 interactions/",
                                     manifest["completed_queries"], self.expected_queries, manifest.get("running_queries", 0),
                                     manifest.get("pending_queries", 0), manifest["failed_queries"])
                except (OSError, ValueError, KeyError):
                    pass


def execute_pipeline(commands: dict, runner, logger: logging.Logger, *, query_count=100) -> dict:
    logger.info("[1/3] 检查三个服务的实际 API 与模型配置")
    preflight = runner(commands["preflight"], logger)
    if preflight:
        return {"preflight": preflight, "agent": None, "evaluation": None}
    logger.info("[2/3] 完整配置逐题评测 %s 题，已完成且配置匹配的题自动复用", query_count)
    agent = runner(commands["agent"], logger)
    # Evaluate partial results even when agent exits nonzero; failures count as
    # zero in the 100-query denominator and the overall run still fails.
    logger.info("[3/3] 计算 %s 题全分母指标（失败或缺失题按零分计入）", query_count)
    evaluation = runner(commands["evaluation"], logger)
    return {"preflight": preflight, "agent": agent, "evaluation": evaluation}


def main(argv=None, *, public_extra: Optional[dict] = None, log_secrets=(),
         input_validator: Optional[Callable] = None, before_run: Optional[Callable] = None,
         after_run: Optional[Callable] = None,
         dataset_override: Optional[Path] = None, context_config=None, workflow_config=None,
         state_config=None, intent_state_path: Optional[Path] = None) -> int:
    parser = argparse.ArgumentParser(description="完整配置逐题评测100题：服务预检、断线重连、断点续跑及全分母评分。")
    parser.add_argument("--output", default="results/scholarquest_100", help="相对 paperscout 的输出目录或绝对路径；同目录自动续跑")
    parser.add_argument("--no-tunnel", action="store_true", help="使用已连接服务，不管理或重连 SSH 隧道")
    parser.add_argument("--dry-run", action="store_true", help="只验证100题输入和显示配置，不联网、不推理、不写结果")
    parser.add_argument("--query-concurrency", type=int, default=1)
    parser.add_argument("--selector-global-concurrency", type=int, default=8)
    parser.add_argument("--search-global-concurrency", type=int, default=16)
    parser.add_argument("--detail-global-concurrency", type=int, default=16)
    parser.add_argument("--planner-tool-probe", action="store_true", help="预检增加一次真实工具调用；会产生API消耗")
    args = parser.parse_args(argv)
    if (state_config is None) != (intent_state_path is None):
        raise ValueError("state_config and intent_state_path must be provided together")
    if min(args.query_concurrency, args.selector_global_concurrency,
           args.search_global_concurrency, args.detail_global_concurrency) < 1 or args.query_concurrency > 32:
        parser.error("并发限制必须为正数，题目并发为1..32")
    config_file = os.environ.setdefault("PAPER_AGENT_V2_ENV_FILE", "configs/local_eval.env")
    import env_config  # noqa: F401; explicit config; credentials can come from the environment
    # A scoped continuation may supply a verified subset and its own validator.
    # The normal public entry still requires exactly 100 rows via validate_input.
    dataset = dataset_override if dataset_override is not None else PROJECT_ROOT / "datasets/scholarquest_100.jsonl"
    output = project_path(args.output).resolve()
    validator = input_validator or validate_input
    rows = validator(dataset, output)
    public_plan = {
        "config": config_file, "dataset": str(dataset), "query_count": len(rows),
        "gold_pairs": sum(len(row["answer_arxiv_id"]) for row in rows), "output": str(output),
        **FULL_LIMITS, "manage_and_reconnect_tunnel": not args.no_tunnel,
        "query_concurrency": args.query_concurrency, "selector_global_concurrency": args.selector_global_concurrency,
        "search_global_concurrency": args.search_global_concurrency,
        "detail_global_concurrency": args.detail_global_concurrency,
        "planner_tool_probe": args.planner_tool_probe,
        "selector_relevance_class_index": 0,
    }
    if workflow_config is not None:
        public_plan["workflow"] = workflow_config.to_dict(FULL_LIMITS["max_steps"])
    if state_config is not None:
        public_plan["state"] = state_config.to_dict()
        public_plan["intent_state_file"] = str(intent_state_path)
    public_plan.update(public_extra or {})
    if args.dry_run:
        print(json.dumps(public_plan, ensure_ascii=False, indent=2))
        print("Dry run 通过：未建立隧道，未调用模型，未创建结果目录。")
        return 0
    def interrupt_on_termination(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt_on_termination)
    # Fail clearly before network/GPU use if this environment lacks dependencies.
    try:
        import httpx, openai, pydantic, sortedcontainers  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("缺少依赖；请执行 .venv/bin/python -m pip install -r requirements.txt") from exc
    with output_lock(output):
        # Recheck after acquiring the lock to eliminate a competing start race.
        validator(dataset, output)
        logger = get_logger(output, secrets=log_secrets)
        logger.info("运行配置：%s", json.dumps(public_plan, ensure_ascii=False))
        monitor = RunMonitor(output, logger, manage_tunnel=not args.no_tunnel, expected_queries=len(rows))
        try:
            # Experiment wrappers can atomically pre-register immutable source
            # and protocol identity while holding the output lock, before any
            # tunnel or service/model request is attempted.
            if before_run is not None:
                before_run(output, logger)
            if not args.no_tunnel:
                start_tunnel(logger)
            monitor.start()
            codes = execute_pipeline(build_commands(dataset, output, query_concurrency=args.query_concurrency,
                                     selector_global_concurrency=args.selector_global_concurrency,
                                     search_global_concurrency=args.search_global_concurrency,
                                     detail_global_concurrency=args.detail_global_concurrency,
                                     planner_tool_probe=args.planner_tool_probe,
                                     context_config=context_config, workflow_config=workflow_config,
                                     state_config=state_config, intent_state_path=intent_state_path),
                                     stream_command, logger,
                                     query_count=len(rows))
            successful = all(code == 0 for code in codes.values())
            summary = {**public_plan, "stage_exit_codes": codes, "complete": successful}
            metrics_path = output / "metrics.json"
            if codes["evaluation"] is not None and metrics_path.exists():
                metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                summary.update(completed_queries=metrics["completed_queries"], top_k=metrics["top_k"])
                successful = successful and metrics["complete"] and metrics["metric_denominator"] == len(rows)
                summary["complete"] = successful
            atomic_write_json(output / "run_summary.json", summary)
            logger.info("%s；汇总见 %s", f"{len(rows)} 题评测全部完成" if successful else "评测未全部完成，请查看错误后用同一命令续跑", output)
            return 0 if successful else 1
        except KeyboardInterrupt:
            logger.warning("评测已中断，已完成结果保留；重新执行同一命令即可继续")
            return 130
        except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
            logger.error("评测停止：%s", exc)
            return 1
        finally:
            monitor.close()
            try:
                if after_run is not None:
                    after_run(output, logger)
            finally:
                for handler in logger.handlers:
                    handler.close()
                logger.handlers.clear()
                for log_filter in list(logger.filters):
                    if isinstance(log_filter, PrivateLogFilter):
                        logger.removeFilter(log_filter)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
