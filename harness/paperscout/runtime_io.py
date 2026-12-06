"""Shared dataset indexing, atomic results, and strict result validation."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit


PROJECT_ROOT = Path(__file__).resolve().parent


def trust_environment_for_url(url: str) -> bool:
    """Never route local SSH forwards through macOS/system HTTP proxies."""
    return urlsplit(url).hostname not in {"127.0.0.1", "localhost", "::1"}


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_dataset(file_path: str | Path) -> list[dict]:
    rows = []
    seen_ids = set()
    with Path(file_path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number}: dataset row must be a JSON object")
            question = row.get("question", row.get("final_query"))
            answers = row.get("answer_arxiv_id", row.get("answer_arxiv_ids"))
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Line {line_number}: question/final_query must be a nonempty string")
            if not isinstance(answers, list) or not answers or any(not isinstance(aid, str) or not aid.strip() for aid in answers):
                raise ValueError(f"Line {line_number}: Gold answers must be a nonempty list of ID strings")
            if "question" in row and "final_query" in row and row["question"] != row["final_query"]:
                raise ValueError(f"Line {line_number}: conflicting Query fields")
            if "answer_arxiv_id" in row and "answer_arxiv_ids" in row and row["answer_arxiv_id"] != row["answer_arxiv_ids"]:
                raise ValueError(f"Line {line_number}: conflicting answer fields")
            if "answer_count" in row and row["answer_count"] != len(answers):
                raise ValueError(f"Line {line_number}: answer_count does not match list length")
            qid = row.get("query_id", f"row_{len(rows)}")
            if not isinstance(qid, str) or not qid or qid in seen_ids:
                raise ValueError(f"Line {line_number}: query_id is invalid or duplicated")
            seen_ids.add(qid)
            rows.append({**row, "query_id": qid, "question": question, "answer_arxiv_id": list(answers)})
    if not rows:
        raise ValueError("Dataset is empty")
    return rows


def atomic_write_json(file_path: str | Path, value: dict) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def fingerprint(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def validate_result(data: dict, row: dict, *, run_fingerprint: str | None = None, allow_legacy: bool = False) -> None:
    if not isinstance(data, dict) or not isinstance(data.get("details"), dict):
        raise ValueError("Result lacks a valid details object")
    if allow_legacy and "status" not in data:
        return
    if data.get("status") != "completed":
        raise ValueError(f"Result is not completed: {data.get('status')}")
    if data.get("query_id") != row["query_id"] or data.get("question") != row["question"]:
        raise ValueError("Result Query does not match this dataset row")
    if run_fingerprint is not None and data.get("run_fingerprint") != run_fingerprint:
        raise ValueError("Result belongs to another dataset/configuration")
    for key, paper in data["details"].items():
        if not isinstance(key, str) or not isinstance(paper, dict):
            raise ValueError("Malformed paper result")
        try:
            score = float(paper["score"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError("Paper has no valid score") from exc
        if not 0 <= score <= 1:
            raise ValueError("Paper score must be a probability")
