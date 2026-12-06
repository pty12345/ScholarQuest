"""Check actual PaperScout API contracts, not merely open TCP ports."""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os

import httpx
import env_config  # noqa: F401
from runtime_io import atomic_write_json, load_dataset, project_path, trust_environment_for_url
from utils import PaperSearchV2Client
from interaction_trace import InteractionTrace


def probe_planner_tools(question: str, output: str) -> dict:
    """One paid probe using the agent's real prompt/parser. No tools/Gold."""
    from paper_agent import (call_openai_chat, PAPERSEARCH_V2_TOOL_SCHEMAS, PAPERSEARCH_V2_SYSTEM_PROMPT,
                             PAPERSEARCH_V2_USER_PROMPT, publication_date_instruction,
                             _optional_year_month_cli, PaperSearchV2Agent, adapt_prompt_format, adapt_system_prompt,
                             request_planner_turn)
    from model_compat import parse_tool_message, FALLBACK_PARSER_VERSION, TOOL_PARSE_RETRIES_ENV
    model = os.environ["PAPER_AGENT_V2_MODEL_NAME"]
    trace_path = project_path(output).parent / "preflight_planner.jsonl"
    trace = InteractionTrace(trace_path, metadata={"query_id": "preflight", "model": model,
                             "purpose": "agent_prompt_tool_compatibility"},
                             secrets=(os.getenv("PAPER_AGENT_V2_API_KEY"), os.getenv("PAPER_SEARCH_V2_API_KEY")))
    trace.write("attempt_started", question=question)
    try:
        prompt = PAPERSEARCH_V2_USER_PROMPT.format(user_query=question,
                    paper_list="No papers in the pool.", history_actions="None",
                    date_range_instruction=publication_date_instruction(
                        _optional_year_month_cli(os.getenv("PAPER_AGENT_V2_PAPER_FROM"))[0],
                        _optional_year_month_cli(os.getenv("PAPER_AGENT_V2_PAPER_TO"))[0]))
        prompt = PaperSearchV2Agent._clean_user_prompt(prompt)
        prompt_format = os.getenv("PAPER_AGENT_V2_PROMPT_FORMAT", "legacy")
        prompt = adapt_prompt_format(prompt, prompt_format)
        system_prompt = adapt_system_prompt(PAPERSEARCH_V2_SYSTEM_PROMPT, prompt_format)
        parser = os.getenv("PAPER_AGENT_V2_TOOL_PARSER", "native")
        if parser == FALLBACK_PARSER_VERSION or os.getenv("PAPER_AGENT_V2_PLANNER_GUARD"):
            _, calls, _, source = request_planner_turn(
                model_name=model, system_prompt=system_prompt, user_prompt=prompt,
                api_key=os.environ["PAPER_AGENT_V2_API_KEY"], api_base=os.environ["PAPER_AGENT_V2_API_BASE"],
                tools=PAPERSEARCH_V2_TOOL_SCHEMAS, tool_parser=parser,
                tool_parse_retries=int(os.getenv(TOOL_PARSE_RETRIES_ENV, "2" if parser == FALLBACK_PARSER_VERSION else "0")),
                logger=logging.getLogger("paperscout.preflight"), trace=trace, step_idx=0)
        else:
            response = call_openai_chat(
                model, system_prompt, prompt,
                os.environ["PAPER_AGENT_V2_API_KEY"], os.environ["PAPER_AGENT_V2_API_BASE"],
                tools=PAPERSEARCH_V2_TOOL_SCHEMAS, tool_choice="required",
                trace_callback=lambda event, payload: trace.write(event, step_idx=0, **payload))
            calls, source = parse_tool_message(response.choices[0].message, parser)
        if not calls:
            raise ValueError("模型未返回可校验的tool_calls；当前显式parser=" + parser)
        if source != "native" and parser != FALLBACK_PARSER_VERSION:
            from interaction_trace import jsonable
            trace.write("tool_parse", step_idx=0, parser=parser, source=source, normalized_tool_calls=jsonable(calls))
        tools = []
        for call in calls:
            args = json.loads(call.function.arguments)
            name = call.function.name
            key = "query" if name == "search" else "paper_id"
            if name not in {"search", "expand"} or not isinstance(args, dict) or not isinstance(args.get(key), str) or not args[key].strip():
                raise ValueError("模型返回了无效的原生工具名或参数")
            tools.append({"name": name, "arguments": args})
        trace.finish("completed", completed_rounds=1)
        return {"ok": True, "configured_model": model, "tool_calls": tools,
                "trace_file": trace_path.name, "paid_api_probe": True, "parser": parser, "tool_source": source}
    except Exception as exc:
        trace.finish("failed", error_type=type(exc).__name__, error=str(exc))
        return {"ok": False, "configured_model": model, "paid_api_probe": True,
                "trace_file": trace_path.name, "error": trace.redact(f"{type(exc).__name__}: {exc}")}


async def check_services(dataset: str, output: str, *, planner_tool_probe: bool = False) -> dict:
    row = load_dataset(project_path(dataset))[0]
    services = {}
    # Credentials are consumed privately from env_config, never included in output.
    async with PaperSearchV2Client() as client:
        try:
            papers = await client.search(row["question"], limit=1,
                                        to_month=os.getenv("PAPER_AGENT_V2_PAPER_TO"))
            if papers and (not papers[0].paper_id or not papers[0].title):
                raise ValueError("Search returned a paper without ID/title")
            services["paper_search"] = {"ok": True, "base_url": client.base_url, "returned_papers": len(papers),
                                        "first_paper_id": papers[0].paper_id if papers else None,
                                        "abstract_available": bool(papers and papers[0].abstract),
                                        "warning": None if papers else "Valid HTTP 200 empty result; planner may need shorter search terms"}
        except Exception as exc:
            services["paper_search"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    planner_base = os.getenv("PAPER_AGENT_V2_API_BASE", "http://127.0.0.1:8998/v1").rstrip("/")
    selector_url = os.getenv("PAPER_AGENT_V2_SELECTOR_URL", "http://127.0.0.1:8993/classify")
    for name, url, model in [
        ("planner", planner_base + "/models", os.getenv("PAPER_AGENT_V2_MODEL_NAME", "Qwen3-4b-instruct")),
        ("selector", selector_url.rsplit("/", 1)[0] + "/v1/models", os.getenv("PAPER_AGENT_V2_SELECTOR_MODEL", "selector")),
    ]:
        key = os.getenv("PAPER_AGENT_V2_API_KEY", model)
        headers = {"Authorization": "Bearer " + key} if name == "planner" else {}
        try:
            async with httpx.AsyncClient(timeout=20, trust_env=trust_environment_for_url(url)) as client:
                response = await client.get(url, headers=headers)
                response.raise_for_status()
                data = response.json()["data"]
                models = [{"id": item["id"], "max_model_len": item.get("max_model_len")} for item in data]
                if model not in [item["id"] for item in models]:
                    raise ValueError(f"Configured model {model!r} not listed by service")
            services[name] = {"ok": True, "url": url, "configured_model": model, "models": models}
        except Exception as exc:
            services[name] = {"ok": False, "url": url, "error": f"{type(exc).__name__}: {exc}"}
    if planner_tool_probe:
        if all(item["ok"] for item in services.values()):
            services["planner_tools"] = await asyncio.to_thread(probe_planner_tools, row["question"], output)
        else:
            services["planner_tools"] = {"ok": False, "paid_api_probe": False,
                                         "error": "其他服务预检未通过，未发送付费工具调用请求"}
    report = {"query_id": row["query_id"], "all_ok": all(item["ok"] for item in services.values()), "services": services}
    atomic_write_json(project_path(output), report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=os.getenv("PAPER_AGENT_V2_DATASET", "datasets/scholarquest_smoke_1.jsonl"))
    parser.add_argument("--output", default="results/service_preflight.json")
    parser.add_argument("--planner-tool-probe", action="store_true", help="增加真实Planner工具预检（会产生API费用；v2格式失败最多额外重试2次），保存完整输入输出")
    args = parser.parse_args()
    report = asyncio.run(check_services(args.dataset, args.output, planner_tool_probe=args.planner_tool_probe))
    # Keep the full source report on disk; do not flood terminal/launcher logs
    # with thousands of unrelated provider model IDs.
    public = {**report, "services": {name: {key: value for key, value in item.items() if key != "models"}
                                     for name, item in report["services"].items()}}
    for name, item in report["services"].items():
        if "models" in item:
            public["services"][name]["available_model_count"] = len(item["models"])
    print(json.dumps(public, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["all_ok"] else 1)
