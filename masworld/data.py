"""Pinned, anonymous Hugging Face downloads. The core demo has no network dependencies."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .resources import NON_VANILLA
from .tasks import Task, demo

REPO = "YsTuT/MAS-World"
REVISION = "42148cd181846a01fc6655b837a23bcd4cc8d41a"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}"
FILES = {
    "test": ("feb580ffd35b4bacc7cd6cc32ee12b6f118c16b03cf73b252cdb4bc25215ad50", 71),
    "sft": ("adb7ee8b4d4fea2e859e40707c73cc1ae7c7493e2bc6f4a9550f44f466b095ed", 3540),
    "rl": ("eef4d1cb7ea18e3e24f99c92fc22213fd109dadf2affb5c49e7159e2bc58252e", 120),
}


def validate_file(path: Path, name: str) -> None:
    if not path.is_file():
        raise ValueError(
            f"Missing {path}. Run 'masworld data fetch --dir {path.parent} --split {name}'."
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != FILES[name][0]:
        raise ValueError(
            f"Checksum mismatch for {path}. Move the file aside before fetching again."
        )


def fetch(folder: Path, name: str) -> Path:
    if name not in FILES:
        raise ValueError("Unknown dataset")
    path = folder / f"{name}.parquet"
    folder.mkdir(exist_ok=True, parents=True)
    if path.exists():
        validate_file(path, name)
        return path
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with urlopen(f"{BASE}/{path.name}", timeout=90) as src, temp.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        validate_file(temp, name)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def table(folder: Path, name: str, **kwargs):
    if name not in FILES:
        raise ValueError("Unknown dataset")
    path = folder / f"{name}.parquet"
    validate_file(path, name)
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Install the data extra with python -m pip install -e '.[data]'"
        ) from exc
    return pq.read_table(path, **kwargs)


def load_task(folder: Path, task_id: str | int) -> Task:
    if task_id == "demo":
        return demo()
    if not str(task_id).isdigit() or not 398 <= int(task_id) <= 468:
        raise ValueError("Use 'demo' or a test task ID from 398 to 468, not a row index")
    rows = table(folder, "test", filters=[("task_id", "=", int(task_id))]).to_pylist()
    if len(rows) != 1:
        raise ValueError("Expected exactly one task")
    return Task.from_row(rows[0])


def verify(folder: Path, names) -> dict:
    """Validate row-level contracts, including the episode-level SFT split."""
    info = {}
    sft_ids = set()
    rl_ids = set()
    for name in names:
        t = table(folder, name)
        if t.num_rows != FILES[name][1]:
            raise ValueError(f"Unexpected {name} row count")
        info[name] = {"rows": t.num_rows, "sha256": FILES[name][0]}
        if name == "test":
            count = 0
            unavailable = {}
            for i, row in enumerate(t.to_pylist()):
                task = Task.from_row(row)
                n = len(task.targets)
                expected = (max(256, n + 64) + 31) // 32 * 32
                if (task.task_id, task.seed, task.round_limit) != (398 + i, 1042 + i, expected):
                    raise ValueError("Inconsistent task ID, seed or round budget")
                if not task.pages:
                    raise ValueError("Empty goal")
                count += n
                missing = sum(block in NON_VANILLA for block, _ in task.targets.values())
                if missing:
                    unavailable[task.task_id] = missing
            if count != 334350:
                raise ValueError("Unexpected number of target blocks")
            info[name].update(
                scored_blocks=count,
                vanilla_1_19_2={
                    "tasks_with_missing_names": len(unavailable),
                    "affected_cells": sum(unavailable.values()),
                    "affected_cells_per_task": unavailable,
                },
            )
        elif name == "rl":
            for row in t.to_pylist():
                if row["task_id"] in rl_ids or len(row["blueprint"]["blocks"]) != row["num_blocks"]:
                    raise ValueError("Invalid RL task")
                rl_ids.add(row["task_id"])
        else:
            split: Counter[str] = Counter()
            episodes: dict[str, str] = {}
            for row in t.to_pylist():
                label, uid = row["split"], row["episode_id"]
                if episodes.setdefault(uid, label) != label:
                    raise ValueError("SFT episode crosses the train/validation split")
                split[label] += 1
                sft_ids.add(row["task_id"])
                last = row["messages"][-1]
                if last["role"] != "assistant" or set(json.loads(last["content"])) != {
                    "agent_0",
                    "agent_1",
                }:
                    raise ValueError("Invalid SFT teacher label")
            if split != {"train": 2586, "validation": 954} or len(episodes) != 377:
                raise ValueError("Unexpected SFT split")
            info[name].update(split=split, episodes=len(episodes))
    if rl_ids and not sft_ids <= rl_ids:
        raise ValueError("SFT task outside the RL curriculum")
    return info
