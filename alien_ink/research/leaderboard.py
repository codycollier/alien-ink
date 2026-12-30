"""Comparison rules independent of archive layout."""

from dataclasses import dataclass, field
from math import isfinite

from .xperiment import identifier


@dataclass(frozen=True)
class Leaderboard:
    slug: str
    title: str
    protocol: str
    metric: str
    direction: str = "min"
    columns: tuple[str, ...] = ()
    filters: dict = field(default_factory=dict)
    under_params: int | None = None
    run_refs: tuple[str, ...] = ()
    pareto: tuple[str, ...] = ()

    def __post_init__(self):
        identifier(self.slug)
        if self.direction not in ("min", "max"):
            raise ValueError(self.direction)


PROTOCOLS = {
    "tinystories-bpe6144-seq512-v1": dict(
        eval_source=dict(
            dataset="roneneldan/TinyStories",
            name="default",
            revision="f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
            split="validation",
            text_column="text",
        ),
        mode="subset",
        max_eval_samples=1000,
        seed=101,
        stream_shuffle_buffer=10000,
        block_size=512,
        respect_document_boundaries=False,
        completion_eval_path=None,
        tokenizer="output/tokenizers/tinystories-bpe-6144",
        tokenizer_sha256="76c23523c0a79fd8d41dd5d72f3e7aa712a57f297d14c302c7fc31cfe9e35f78",
        metric="exp(eval_loss)",
    )
}


def exclusion(board, r):
    if r.status != "completed":
        return r.status
    if board.run_refs and r.run_name not in board.run_refs:
        return "outside selection"
    for key, value in PROTOCOLS[board.protocol].items():
        if key not in r.evaluation or r.evaluation[key] != value:
            return f"incompatible {key}"
    fields = {**r.provenance, **r.metrics, "status": r.status}
    for key, value in board.filters.items():
        if fields.get(key) != value:
            return f"incompatible {key}"
    if (
        board.under_params
        and not (fields.get("trainable_params") or float("inf")) < board.under_params
    ):
        return "parameter limit"
    for key in (board.metric, *board.pareto):
        value = r.metrics.get(key)
        if not isinstance(value, (float, int)) or not isfinite(value):
            return f"missing or non-finite {key}"
    return ""


def rank_results(board, results):
    sign = 1 if board.direction == "min" else -1
    return sorted(
        (r for r in results if not exclusion(board, r)),
        key=lambda r: (sign * r.metrics[board.metric], r.run_name),
    )


def frontier(board, results):
    def dominates(a, b):
        pairs = [(a.metrics[k], b.metrics[k]) for k in board.pareto]
        return all(x <= y for x, y in pairs) and any(x < y for x, y in pairs)

    return {r.run_name for r in results if not any(dominates(s, r) for s in results)}
