"""Pure, reproducible presentation of already-selected papers to the Planner."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import random
from typing import Optional, Sequence, Any

PROTOCOL = "context_display_v1"
MODES = ("baseline", "hide_score", "shuffle_order", "hide_score_shuffle_order", "title_only_shuffle_order")
SHUFFLED_MODES = ("shuffle_order", "hide_score_shuffle_order", "title_only_shuffle_order")


@dataclass(frozen=True)
class ContextConfig:
    mode: str = "baseline"
    seed: Optional[int] = None
    protocol: str = PROTOCOL

    def __post_init__(self):
        if self.protocol != PROTOCOL or self.mode not in MODES:
            raise ValueError("Unsupported context protocol or mode")
        if self.mode in SHUFFLED_MODES:
            if type(self.seed) is not int or self.seed < 0:
                raise ValueError("Shuffled context requires a nonnegative integer seed")
        elif self.seed is not None:
            raise ValueError("A context seed is only valid for shuffled context")

    @property
    def score_visible(self) -> bool:
        return self.mode in ("baseline", "shuffle_order")

    @property
    def abstract_visible(self) -> bool:
        return self.mode != "title_only_shuffle_order"

    def to_dict(self) -> dict:
        return asdict(self)

    def cli_args(self) -> list[str]:
        args = ["--context-mode", self.mode]
        if self.seed is not None:
            args.extend(["--context-seed", str(self.seed)])
        return args


@dataclass(frozen=True)
class PaperContext:
    text: str
    selected_ids: tuple[str, ...]
    displayed_ids: tuple[str, ...]
    config: ContextConfig
    round_seed: Optional[int] = None

    def metadata(self) -> dict:
        return {
            **self.config.to_dict(), "selected_ids": list(self.selected_ids),
            "displayed_ids": list(self.displayed_ids), "round_seed": self.round_seed,
            "score_visible": self.config.score_visible,
            "abstract_visible": self.config.abstract_visible,
            "text_sha256": hashlib.sha256(self.text.encode("utf-8")).hexdigest(),
        }


def build_paper_context(entries: Sequence[Any], *, has_papers: bool,
                        max_abstract_words: int, config: Optional[ContextConfig] = None,
                        query_id: Optional[str] = None, round_index: int = 0) -> PaperContext:
    """Copy a view of entries; never mutate the pool, scores, or expansion flags.

    Input entries are in the legacy display order. Selection and thresholds belong
    to PaperPool. This module neither reads environment variables nor uses Gold.
    """
    config = config or ContextConfig()
    # Snapshot primitive fields before rendering; returned context retains no pool references.
    cards = [(e.paper.paper_id, e.score, e.expand, e.paper.title, e.paper.abstract)
             for e in entries]
    selected_ids = tuple(card[0] for card in cards)
    round_seed = None
    if config.mode in SHUFFLED_MODES:
        if not query_id or type(round_index) is not int or round_index < 0:
            raise ValueError("Shuffling requires a stable query_id and nonnegative round index")
        material = json.dumps([config.protocol, config.seed, query_id, round_index],
                              ensure_ascii=False, separators=(",", ":"))
        round_seed = int.from_bytes(hashlib.sha256(material.encode("utf-8")).digest(), "big")
        random.Random(round_seed).shuffle(cards)
    if not cards:
        text = "No relevant papers found above threshold." if has_papers else "No papers in the pool."
    else:
        score_format = " (score)" if config.score_visible else ""
        description = (
            "Paper Pool Status:\n"
            "- [EXP]: Paper has been expanded already.\n"
            "- [NEW]: New paper found via search or expansion.\n"
            f"- Format: [paper_id]{score_format} [STATUS] Title\n"
        )
        lines = [description]
        for paper_id, score, expanded, title, abstract in cards:
            words = abstract.split()
            if len(words) > max_abstract_words:
                abstract = " ".join(words[:max_abstract_words]) + "..."
            status = "EXP" if expanded else "NEW"
            score_text = f" ({score:.2f})" if config.score_visible else ""
            abstract_text = f"\nAbstract: {abstract}" if config.abstract_visible else ""
            lines.append(f"[{paper_id}]{score_text} [{status}] {title}{abstract_text}")
        text = "\n\n".join(lines)
    return PaperContext(text, selected_ids, tuple(c[0] for c in cards), config, round_seed)
