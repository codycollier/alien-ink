"""Archive of explicit research definitions and execution recipes."""

from alien_ink.research import (
    Case,
    Leaderboard,
    Xperiment,
    available_xperiments,
    capture_run,
    load_cases,
    load_results,
    load_xperiment,
    rank_results,
    render_report,
)
from alien_ink.research.archive import boards

__all__ = [
    "available_xperiments",
    "load_xperiment",
    "load_cases",
    "boards",
    # Preserve the original package-level API for existing callers.
    "Case",
    "Leaderboard",
    "Xperiment",
    "capture_run",
    "load_results",
    "rank_results",
    "render_report",
]
