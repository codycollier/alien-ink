"""Dependency-free research definitions."""

import math
import re
from dataclasses import dataclass
from datetime import date


def identifier(value):
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", value):
        raise ValueError(f"Invalid identifier {value!r}")
    return value


@dataclass(frozen=True)
class Xperiment:
    slug: str
    title: str
    date: str
    series: str = ""
    tags: tuple[str, ...] = ()
    description: str = ""
    hypothesis: str = ""
    method: str = ""
    success_criteria: str = ""
    runner: str = ""
    manifests: tuple[str, ...] = ()
    references: tuple[str, ...] = ()
    architecture: str = ""
    run_refs: tuple[str, ...] = ()
    executor: str = ""
    perplexity_target: float | None = None

    def __post_init__(self):
        if self.perplexity_target is not None and not 1 < self.perplexity_target < math.inf:
            raise ValueError("Expected a finite perplexity target above one")
        if self.executor not in ("", "tinystories") or (self.runner and self.executor):
            raise ValueError("Expected a known executor or a custom runner")
        day = date.fromisoformat(self.date)
        if (
            self.date != day.isoformat()
            or not identifier(self.slug).startswith(day.strftime("%Y%m%d-"))
            or not self.title.strip()
        ):
            raise ValueError(self.slug)
        for name in (*self.tags, *self.references, self.series or "none"):
            identifier(name)
        if self.slug in self.references or len(set(self.references)) != len(self.references):
            raise ValueError("Invalid references")
