"""Summary contract adapted from MASbench to accept MAS-World terminal results.

This report leaves checker success and training rewards unchanged. Continuous
construction metrics are averaged over evaluated episodes, with coverage shown
against the entire planned evaluation. Missing measurements are never zeroed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from numbers import Real
from statistics import mean

SCHEMA_VERSION = "masbench.minecraft.construction_metrics.v1"
PARTIAL_COMPLETION_THRESHOLDS = (0.25, 0.50, 0.75, 0.90)


def _ratio(value, *, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not 0 <= float(value) <= 1
    ):
        raise ValueError(f"{name} must be a finite ratio in [0, 1]")
    return float(value)


def summarize_construction(rows: Iterable[Mapping], *, expected_episodes: int) -> dict:
    """Summarize one normalized terminal score per finalized episode.

    ``expected_episodes`` includes pending episodes and repeats. Each evaluated
    row requires both checker hit rates. Unassessed rows may retain diagnostic
    measurements, but they do not enter construction means or completion rates.
    Strict success remains exactly BHR == 1 and VHR == 1.
    """
    if (
        isinstance(expected_episodes, bool)
        or not isinstance(expected_episodes, int)
        or expected_episodes < 0
    ):
        raise ValueError("expected_episodes must be a non-negative integer")
    episode_ids = set()
    block_rates, view_rates = [], []
    strict_successes = unassessed = 0
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("score rows must be mappings")
        episode_id = row.get("episode_id")
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("every score requires a non-empty episode_id")
        if episode_id in episode_ids:
            raise ValueError(f"duplicate episode_id: {episode_id}")
        episode_ids.add(episode_id)
        status = row.get("evaluation_status")
        if status not in {"evaluated", "unassessed"}:
            raise ValueError(f"{episode_id}: invalid evaluation_status")
        checks = row.get("checks", {})
        if not isinstance(checks, Mapping):
            raise ValueError(f"{episode_id}: checks must be a mapping")
        measured = {
            name: _ratio(checks[name], name=f"{episode_id}.{name}")
            for name in ("block_hit_rate", "view_hit_rate")
            if name in checks
        }
        if status == "unassessed":
            if row.get("success") is not None:
                raise ValueError(f"{episode_id}: unassessed success must be null")
            unassessed += 1
            continue
        if len(measured) != 2:
            raise ValueError(f"{episode_id}: evaluated construction requires both hit rates")
        block, view = measured["block_hit_rate"], measured["view_hit_rate"]
        strict = block == 1.0 and view == 1.0
        if not isinstance(row.get("success"), bool) or row["success"] != strict:
            raise ValueError(f"{episode_id}: success disagrees with the strict checker definition")
        block_rates.append(block)
        view_rates.append(view)
        strict_successes += int(strict)

    finalized = len(episode_ids)
    if finalized > expected_episodes:
        raise ValueError("finalized episodes exceed expected_episodes")
    evaluated = len(block_rates)
    partial = {}
    for threshold in PARTIAL_COMPLETION_THRESHOLDS:
        count = sum(value >= threshold for value in block_rates)
        partial[f"{int(threshold * 100)}_percent"] = {
            "block_hit_rate_threshold": threshold,
            "episodes": count,
            "rate": count / evaluated if evaluated else None,
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "primary_metric": "macro_block_hit_rate",
        "units": {"ratios": "fraction_in_[0,1]", "counts": "episodes"},
        "aggregation": "equal_weight_per_evaluated_episode",
        "strict_success_definition": "block_hit_rate == 1 and view_hit_rate == 1",
        "expected_episodes": expected_episodes,
        "finalized_episodes": finalized,
        "evaluated_episodes": evaluated,
        "unassessed_episodes": unassessed,
        "pending_episodes": expected_episodes - finalized,
        "coverage": evaluated / expected_episodes if expected_episodes else None,
        "finalization_rate": finalized / expected_episodes if expected_episodes else None,
        "macro_block_hit_rate": mean(block_rates) if evaluated else None,
        "macro_view_hit_rate": mean(view_rates) if evaluated else None,
        "strict_successes": strict_successes,
        "strict_success_rate": strict_successes / evaluated if evaluated else None,
        "partial_completion": partial,
    }
