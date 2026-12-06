# ScholarQuest model-level harness

This directory contains the multi-turn ScholarQuest runner used for model-level paper-search evaluation. It sends `Search(query)` and `Expand(paper_id)` calls to ScholarBase, scores retrieved papers with a Selector service, maintains a paper pool, and writes per-query results and interaction traces. The 100-query input here is a field-compatible copy of [`../../datasets/ScholarQuest-100.jsonl`](../../datasets/ScholarQuest-100.jsonl); its query text and ordered Gold IDs are identical.

The [repository reproduction guide](../../docs/reproducibility.md) lists the reported model request settings, code paths, and available artifact identifiers.

## Run the 100-query evaluation

From this directory:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp configs/local_eval.env.example configs/local_eval.env
.venv/bin/python run_eval_100.py --no-tunnel --dry-run
```

Edit `configs/local_eval.env` to point to an OpenAI-compatible Planner endpoint, the Selector classification endpoint, and the [ScholarBase](../../ScholarBase/) API. Set API keys through shell environment variables (`PAPER_AGENT_V2_API_KEY` and `PAPER_SEARCH_V2_API_KEY`) when those services require them. The local config and all results are ignored by Git.

After the three services are available, run:

```bash
.venv/bin/python run_eval_100.py --no-tunnel --output results/reproduction
```

`--dry-run` checks the 100-query input and configuration without contacting services or creating output. A real run checks services, executes at most 15 rounds with five calls per round, evaluates all 100 queries, and writes `run_manifest.json`, `metrics.json`, `details/Falcon_i.json`, and `interactions/Falcon_i.jsonl` beneath the chosen output directory. Existing completed queries are reused only when the dataset and settings fingerprints match. Use a new output directory when changing model or service settings.

The runner uses the normal two-tool policy. `run_paper_agent.py --help` exposes Search-only and paper-context options for controlled runs. `model_compat.py` contains model request profiles, while `prompts/gpt_keyword_v1.json` and `run_gpt_prompt_agent.py` provide the separate GPT keyword prompt path. A model-specific experiment must record its actual endpoint, model revision, prompt format, and settings; the example config is a starting point, not a frozen historical manifest.

## Offline checks

```bash
.venv/bin/python -m unittest \
  test_local_harness test_run_eval_100 test_gpt_prompt_agent \
  test_planner_compatibility test_legacy_paper_ids -q
```

The code and benchmark input are public here. Exact reruns of reported model scores also require the same Planner and Selector weights, the evaluation corpus and index snapshot, and their version identities. Those service artifacts are not bundled in this directory.
