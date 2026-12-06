"""Adapt ScholarQuest JSONL without changing Query text or ordered Gold IDs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from runtime_io import atomic_write_json, load_dataset


def adapt_dataset(source: Path, destination: Path, *, offset: int = 0, limit: int | None = None) -> list[dict]:
    if source.resolve() == destination.resolve():
        raise ValueError("Adapter output must not overwrite its source")
    if destination.exists():
        raise FileExistsError(destination)
    if offset < 0 or (limit is not None and limit < 1):
        raise ValueError("offset must be >= 0 and limit must be >= 1")
    rows = load_dataset(source)
    chosen = rows[offset:] if limit is None else rows[offset:offset + limit]
    if not chosen:
        raise ValueError("The selected dataset slice is empty")
    for index, row in enumerate(chosen, start=offset):
        row["source_dataset_index"] = index
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as handle:
        for row in chosen:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    assert load_dataset(destination) == chosen
    atomic_write_json(destination.with_suffix(destination.suffix + ".manifest.json"), {
        "source": str(source.resolve()), "output": str(destination.resolve()),
        "query_count": len(chosen), "answer_count": sum(len(row["answer_arxiv_id"]) for row in chosen),
        "offset": offset, "limit": limit, "query_text_and_answer_order_preserved": True,
    })
    return chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    rows = adapt_dataset(args.input, args.output, offset=args.offset, limit=args.limit)
    print(f"Adapted {len(rows)} queries / {sum(len(row['answer_arxiv_id']) for row in rows)} Gold answers -> {args.output}")
