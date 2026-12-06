"""Macro metrics over every requested Query; failed/missing results count as zero."""
from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from statistics import mean

import env_config  # noqa: F401
from runtime_io import atomic_write_json, fingerprint, load_dataset, project_path, validate_result


def load_qa_pairs(file_path: str) -> list[tuple[str, list[str]]]:
    return [(row["question"], row["answer_arxiv_id"]) for row in load_dataset(file_path)]


def normalize_arxiv_id(arxiv_id: str) -> str:
    return re.sub(r"v\d+$", "", arxiv_id.strip()) if arxiv_id else ""


def filter_v2_recall_papers(details: dict[str, dict], score_threshold: float) -> list[str]:
    score_id_pairs = []
    for paper_id, paper in details.items():
        arxiv_id = normalize_arxiv_id(paper.get("arxiv_id") or paper_id)
        score = float(paper.get("score", 0.0) or 0.0)
        if not math.isfinite(score):
            raise ValueError("Paper score is not finite")
        if arxiv_id and score >= score_threshold:
            score_id_pairs.append((score, arxiv_id))
    score_id_pairs.sort(key=lambda item: item[0], reverse=True)
    deduped_ids = []
    seen_ids = set()
    for _, arxiv_id in score_id_pairs:
        if arxiv_id not in seen_ids:
            seen_ids.add(arxiv_id)
            deduped_ids.append(arxiv_id)
    return deduped_ids


def calc_precision_recall_f1(pred_list: list[str], gt_list: list[str]) -> tuple[float, float, float]:
    pred_set = {normalize_arxiv_id(aid) for aid in pred_list if aid}
    gt_set = {normalize_arxiv_id(aid) for aid in gt_list if aid}
    true_positive = len(pred_set & gt_set)
    precision = true_positive / len(pred_set) if pred_set else 0.0
    recall = true_positive / len(gt_set) if gt_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def evaluate_dataset(rows: list[dict], details_dir: Path, *, score_threshold: float = 0.0,
                     allow_legacy: bool = False, run_fingerprint: str | None = None) -> dict:
    if not rows or not math.isfinite(score_threshold):
        raise ValueError("Dataset must be nonempty and score threshold must be finite")
    k_values = [10000, 100, 50, 25]
    per_query = []
    for index, row in enumerate(rows):
        path = details_dir / f"Falcon_{index}.json"
        status, error, predictions = "completed", None, []
        if not path.exists():
            status, error = "missing", "Result file does not exist"
        else:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                validate_result(data, row, run_fingerprint=run_fingerprint, allow_legacy=allow_legacy)
                predictions = filter_v2_recall_papers(data["details"], score_threshold)
            except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
                status, error = "invalid_or_failed", f"{type(exc).__name__}: {exc}"
        gold = row["answer_arxiv_id"]
        gold_set = {normalize_arxiv_id(aid) for aid in gold}
        metrics = {}
        for k in k_values:
            top_k = predictions[:k]
            precision, recall, f1 = calc_precision_recall_f1(top_k, gold)
            metrics[str(k)] = {"precision": precision, "recall": recall, "f1": f1,
                               "prediction_count": len(top_k), "matched_count": len(set(top_k) & gold_set)}
        per_query.append({"dataset_index": index, "query_id": row["query_id"], "question": row["question"],
                          "status": status, "error": error, "gold_answer_count": len(gold),
                          "gold_unique_count": len(gold_set), "prediction_count": len(predictions),
                          "matched_arxiv_ids": [aid for aid in predictions if aid in gold_set], "top_k": metrics})
    completed = sum(row["status"] == "completed" for row in per_query)
    return {
        "schema_version": 2, "complete": completed == len(rows), "expected_queries": len(rows),
        "completed_queries": completed, "missing_queries": sum(row["status"] == "missing" for row in per_query),
        "invalid_or_failed_queries": sum(row["status"] == "invalid_or_failed" for row in per_query),
        "metric_denominator": len(rows), "missing_or_failed_policy": "zero_score_include_in_denominator",
        "score_threshold": score_threshold, "legacy_results_explicitly_allowed": allow_legacy,
        "top_k": {str(k): {metric: mean(row["top_k"][str(k)][metric] for row in per_query)
                            for metric in ["precision", "recall", "f1"]} for k in k_values},
        "average_prediction_count": mean(row["prediction_count"] for row in per_query), "per_query": per_query,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=os.getenv("EVAL_V2_DATASET", "datasets/RealScholarQuery/test.jsonl"))
    parser.add_argument("--save-dir", default=os.getenv("EVAL_V2_SAVE_DIR", "results/realscholar/paper_agent_lewen_local_db_pspo_160step/details"), help="Directory containing Falcon_i.json")
    parser.add_argument("--score-threshold", type=float, default=float(os.getenv("EVAL_V2_SCORE_THRESHOLD", "0.0")))
    parser.add_argument("--output", default=None, help="Metrics JSON path; default is sibling of details directory")
    parser.add_argument("--allow-legacy-results", action="store_true", help="Explicitly accept old results without Query identity/status; use with caution")
    args = parser.parse_args()
    rows = load_dataset(project_path(args.dataset))
    details_dir = project_path(args.save_dir)
    manifest_path = details_dir.parent / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if manifest.get("dataset_fingerprint") and manifest["dataset_fingerprint"] != fingerprint({"dataset": rows}):
        raise ValueError("Evaluation dataset (including Gold answers/order) differs from the executed dataset")
    run_id = manifest.get("run_fingerprint")
    report = evaluate_dataset(rows, details_dir, score_threshold=args.score_threshold,
                              allow_legacy=args.allow_legacy_results, run_fingerprint=run_id)
    report.update(dataset=str(project_path(args.dataset)), details_dir=str(details_dir), run_fingerprint=run_id)
    output = project_path(args.output) if args.output else details_dir.parent / "metrics.json"
    if output.resolve() in {project_path(args.dataset).resolve(), manifest_path.resolve()} or output.parent.resolve() == details_dir.resolve():
        raise ValueError("Metrics output must not overwrite dataset, run manifest, or Query results")
    atomic_write_json(output, report)
    print(f"Completed queries: {report['completed_queries']}/{report['expected_queries']}; metric denominator: {report['metric_denominator']}")
    print(f"Missing: {report['missing_queries']}; invalid/failed: {report['invalid_or_failed_queries']}")
    for k, metrics in report["top_k"].items():
        print(f"[Top-{k}] Precision: {metrics['precision']:.6f}; Recall: {metrics['recall']:.6f}; F1: {metrics['f1']:.6f}")
    print(f"Metrics written to: {output}")
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
