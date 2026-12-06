# Code and reproduction guide

This guide is the repository index for the ScholarBench benchmark, ScholarBase retrieval service, and ScholarQuest model-level evaluation. The [model request summary](../harness/paperscout/configs/reported_model_requests.json) records the seven reported API model identifiers and request settings reconstructed from run manifests and logged Planner requests.

| Component | Code and data paths |
| --- | --- |
| ScholarBench benchmark | [`datasets/ScholarQuest.jsonl`](../datasets/ScholarQuest.jsonl), [`datasets/ScholarQuest-100.jsonl`](../datasets/ScholarQuest-100.jsonl), and construction code in [`BenchmarkConstruction/`](../BenchmarkConstruction/) |
| ScholarBase retrieval backend | [`ScholarBase/main.py`](../ScholarBase/main.py), [`ScholarBase/api/`](../ScholarBase/api/), [`ScholarBase/core/`](../ScholarBase/core/), and incremental update scripts in [`ScholarBase/incremental/`](../ScholarBase/incremental/) |
| ScholarQuest evaluation | [`harness/paperscout/`](../harness/paperscout/) with the [setup and run commands](../harness/paperscout/README.md) |

The evaluation runner is [`run_eval_100.py`](../harness/paperscout/run_eval_100.py); [`run_paper_agent.py`](../harness/paperscout/run_paper_agent.py) executes Planner turns and the [`paper_agent.py`](../harness/paperscout/paper_agent.py) tool handlers. [`paper_context.py`](../harness/paperscout/paper_context.py) builds the visible paper-pool state, [`workflow_policy.py`](../harness/paperscout/workflow_policy.py) controls Search/Expand allocation, and [`evaluation.py`](../harness/paperscout/evaluation.py) scores the ranked papers. The generic Planner template is in [`agent_prompt.json`](../harness/paperscout/agent_prompt.json); the separate GPT prompt and adapter are in [`prompts/gpt_keyword_v1.json`](../harness/paperscout/prompts/gpt_keyword_v1.json) and [`gpt_prompt_agent.py`](../harness/paperscout/gpt_prompt_agent.py). The reported A0–A4 context settings are in [`configs/ablations/paperscout4b_context_100_v2.json`](../harness/paperscout/configs/ablations/paperscout4b_context_100_v2.json).

The public harness input is a field-compatible copy of the released 100-query file. It has 100 queries, 5,612 ordered Gold-paper IDs, and runner dataset fingerprint `eb451349e07b8ac9de8152c7d121abe0d9c799d9829c421157c83e9f3336dc32`. A new run writes its settings fingerprint to `run_manifest.json`, aggregate scores to `metrics.json`, per-query outputs to `details/`, and interaction events to `interactions/`. The [environment template](../harness/paperscout/configs/local_eval.env.example) lists the service inputs without credentials.

## Reported model settings

The model table records API identifiers, prompt formats, tool parsers, temperature, thinking request fields, and Planner timeouts. An omitted thinking field means the request did not specify it; it does not identify a provider default. DeepSeek-v4-Pro was evaluated in disjoint 10-query and 90-query batches under the same reported request settings. The generic and GPT Prompt implementations linked above are available in code.
