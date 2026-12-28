"""Aggregate checked terminal records without a game server or a model endpoint."""

from __future__ import annotations

from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import mean

from .data import table
from .reference import CONDITIONS, PAPER_MODELS, asset
from .resources import NON_VANILLA, inventory_slots, stages
from .tasks import Task

NAMES = dict(zip(PAPER_MODELS, ("Qwen4-Max", "DeepSeek-V4-Pro", "GLM-5.3"), strict=True))
ACCOUNTED = frozenset(map(str, range(398, 469)))


def _verify_record(idx: str, row: list, starts: dict) -> None:
    rounds, bhr, vhr = row
    item = starts[idx]
    if type(rounds) is not int or not 0 < rounds <= item["round_limit"]:
        raise ValueError(f"Invalid round count for {idx}")
    if not all(isfinite(x) and 0 <= x <= 100 for x in (bhr, vhr)):
        raise ValueError(f"Invalid score for {idx}")
    hits = bhr * item["scored"] / 100
    if abs(hits - round(hits)) > 1e-6 or round(hits) > item["scored"] - sum(
        item["unavailable"].values()
    ):
        raise ValueError(f"Invalid BHR numerator for {idx}")


def _summary(rows: list, digits: int = 2) -> dict:
    if not rows:
        raise ValueError("No eligible observations")
    rounds, bhr, vhr = zip(*rows, strict=True)
    return {
        "n": len(rows),
        "BHR_pct": round(mean(bhr), digits),
        "VHR_pct": round(mean(vhr), digits),
        "mean_rounds": round(mean(rounds), 2),
    }


def _contrast(a: list, b: list) -> dict:
    """Take paired differences at source precision before rounding the mean."""
    delta = [
        [y - x for x, y in zip(left, right, strict=True)] for left, right in zip(a, b, strict=True)
    ]
    return {
        "n": len(delta),
        "delta_BHR_pp": round(mean(x[1] for x in delta), 2),
        "delta_VHR_pp": round(mean(x[2] for x in delta), 2),
        "delta_rounds": round(mean(x[0] for x in delta), 2),
        "BHR_wins": sum(x[1] > 0 for x in delta),
        "VHR_wins": sum(x[2] > 0 for x in delta),
    }


def _verify_reference(folder: Path | None) -> dict:
    starts = asset("starts")
    episodes = asset("attribution")["episodes"]
    if set(starts) != ACCOUNTED or set(episodes) != set(PAPER_MODELS):
        raise ValueError("Unexpected reference cohort")
    for model in PAPER_MODELS:
        if set(episodes[model]) != ACCOUNTED:
            raise ValueError("Incomplete model group")
        for idx, case in episodes[model].items():
            if (
                set(case) != set(CONDITIONS)
                or len({case[k][0] for k in ("match2", "match4", "match8")}) != 1
            ):
                raise ValueError(f"Unpaired group for {model} on task {idx}")
            for record in case.values():
                _verify_record(idx, record, starts)
    out: dict = {"test_data_checked": folder is not None}
    if folder is None:
        return out
    checked = set()
    for row in table(folder, "test").to_pylist():
        task = Task.from_row(row)
        idx = str(task.task_id)
        if idx in checked:
            raise ValueError("Duplicate task ID")
        checked.add(idx)
        missing = Counter(b for b, _ in task.targets.values() if b in NON_VANILLA)
        if missing != starts[idx]["unavailable"]:
            raise ValueError("Registry mismatch")
        for size in (1, 2, 4, 8):
            inventory_slots(task, size)
        for model in PAPER_MODELS:
            for key in CONDITIONS:
                size = int(key[-1])
                stages(
                    task,
                    size,
                    dict(
                        model=model,
                        condition=key,
                        builders=size,
                        task_id=task.task_id,
                        seed=task.seed,
                    ),
                )
    if checked != ACCOUNTED:
        raise ValueError("Incomplete test data")
    out.update(
        goals_checked=len(checked),
        rosters_checked=4 * len(checked),
        starting_positions_checked=len(checked) * len(PAPER_MODELS) * len(CONDITIONS),
    )
    return out


def _scaling(ids: list[str]) -> dict:
    source = asset("attribution")["episodes"]
    report = {}
    for model in (*PAPER_MODELS, "pooled"):
        models = PAPER_MODELS if model == "pooled" else (model,)
        by_key = {k: [source[m][i][k] for m in models for i in ids] for k in CONDITIONS}
        report[model] = {
            "conditions": {k: _summary(values) for k, values in by_key.items()},
            "eight_minus_four": {
                mode: _contrast(by_key[mode + "4"], by_key[mode + "8"])
                for mode in ("time", "match")
            },
        }
    return report


def _main(ids: list[str]) -> dict:
    starts = asset("starts")
    groups = list(asset("main")["groups"])
    for m, by_task in asset("attribution")["episodes"].items():
        groups.append(
            dict(
                model=NAMES[m],
                controller="sas",
                hours=2,
                records={i: row["time1"] for i, row in by_task.items()},
            )
        )
    unique = {}
    rows = []
    for g in groups:
        key = g["model"], g["controller"], g["hours"]
        records = g["records"]
        if key in unique or not set(records) <= ACCOUNTED:
            raise ValueError("Unexpected main-study group")
        unique[key] = records
        for idx, record in records.items():
            _verify_record(idx, record, starts)
        data = [records[i] for i in ids if i in records]
        full = set(records) == ACCOUNTED
        rows.append(
            {
                "model": key[0],
                "controller": key[1],
                "hours": key[2],
                "original_n": len(records),
                "covers_full_split": full,
                "full_two_hour_cohort": full and key[2] == 2,
                **_summary(data, 4 if key[0].startswith("Qwen2.5") else 2),
            }
        )
    astra = unique["GPT-6.2 Astra", "independent", 6]
    sol = unique["GPT-6.2 Sol", "independent", 6]
    shared = sorted(set(astra) & set(sol) & set(ids))
    paired_a = [astra[i] for i in shared]
    paired_s = [sol[i] for i in shared]
    return {
        "groups": rows,
        "six_hour_pairs": {
            "astra": _summary(paired_a),
            "sol": _summary(paired_s),
            "astra_minus_sol": _contrast(paired_s, paired_a),
        },
        "unverified_table_3_groups": {
            "sas": ["GPT-6.2 Sol"],
            "independent": ["Qwen4-Max", "DeepSeek-V4-Pro", "GLM-5.3", "Grok 4.7", "Kimi K3.1"],
        },
    }


def reproduce(
    section: str = "all", *, registry_only: bool = False, data: Path | None = None
) -> dict:
    """Recompute averages from archived per-episode rows, never from rounded table cells."""
    if section not in ("all", "main", "scaling"):
        raise ValueError("Unknown section")
    checked = _verify_reference(data)
    starts = asset("starts")
    missing = {idx: sum(r["unavailable"].values()) for idx, r in starts.items() if r["unavailable"]}
    ids = sorted(ACCOUNTED - set(missing) if registry_only else ACCOUNTED)
    out = {
        "source": "archived_episode_scores",
        "subset": "registry_sensitivity" if registry_only else "all_blueprints",
        "eligible_tasks": len(ids),
        "all_tasks": len(starts),
        "scored_cells": sum(r["scored"] for r in starts.values()),
        "absent_names": len(NON_VANILLA),
        "affected_cells": sum(missing.values()),
        "affected_tasks": missing,
        **checked,
    }
    if section in ("all", "scaling"):
        out["scaling"] = _scaling(ids)
    if section in ("all", "main"):
        out["main"] = _main(ids)
    return out
