"""Read only the allowlisted public fields of the archived experiment records."""

from __future__ import annotations

import hashlib
import json
from functools import cache
from pathlib import Path

from .codec import fingerprint
from .tasks import Task

ASSETS = Path(__file__).with_name("assets")
SHA256 = {
    "instructions": "dd200204b8780e65aff1edcdb6a6efa584cc250066242e34d372d120ab1d0e85",
    "main": "f7721b15b5cb7a563f4ebae5e0b17f0b144b8ff9b2e4a1d0e1c24dcef2eeb1fb",
    "starts": "f7bf76bb66f83be68bee006044c050ab5b63cddf098fe1f9645cd71fb567c1c5",
    "attribution": "7d2b23e22627cd9dcb59981cc7704bdbbd1264a24f8476b58a997c4091279239",
    "snapshot": "9d57b3cbf0631145715bbcb0b8236d90e8867df8ae3f919c573f04564edc138b",
}
PAPER_MODELS = ("qwen4-max", "deepseek-v4-pro-0813", "glm-5.3")
CONDITIONS = ("time1", "time4", "time8", "match2", "match4", "match8")
JAR_SHA256 = "b26727069ef5f61c704add9a378ac90e3d271fd7876c0bd3dcfbe9fd0bec4d96"
# This seed belongs to the world, independently of the per-task policy seeds.
WORLD_SEED = 4213952144157480275


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@cache
def asset(name: str) -> dict:
    expected = SHA256[name]
    raw = (ASSETS / f"{name}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Corrupt reference data in {name}.json")
    return json.loads(raw)


def start_record(task: Task) -> dict:
    row = asset("starts").get(str(task.task_id))
    if (
        row is None
        or task.signature != row["goal"]
        or task.seed != row["seed"]
        or task.round_limit != row["round_limit"]
        or len(task.targets) != row["scored"]
    ):
        raise ValueError("This task, seed, map or budget differs from the frozen test split")
    return row


def treatment(model: str, task: Task, agents: int, budget: str) -> dict:
    """Select the original cohort. Fixed-round runs are anchored to a specific two-bot run."""
    start_record(task)
    if model not in PAPER_MODELS:
        raise ValueError("Unknown reference model. Choose " + ", ".join(PAPER_MODELS))
    if budget == "wall2h" and agents in (1, 4, 8):
        key = f"time{agents}"
        seconds = 7200
    elif budget == "wall6h" and agents == 2:
        key = "match2"
        seconds = 21600
    elif budget == "matched" and agents in (4, 8):
        key = f"match{agents}"
        seconds = 0
    else:
        raise ValueError(
            "wall2h requires one, four or eight agents, wall6h requires two, and matched requires four or eight"
        )
    data = asset("attribution")
    item = data["episodes"][model][str(task.task_id)]
    anchor = item["match2"][0] if budget == "matched" else None
    if anchor is not None and (item[key][0] != anchor or not 0 < anchor <= task.round_limit):
        raise ValueError("Invalid matched-round reference")
    # Never send archived outcomes to a policy.
    return {
        "condition": key,
        "model": model,
        "task_id": task.task_id,
        "seed": task.seed,
        "builders": agents,
        "rounds": anchor,
        "seconds": seconds or None,
        "checker_sample": "fresh_interval" if anchor else "terminal",
    }


def copy_snapshot(source: Path, destination: Path) -> None:
    """Copy just the pinned game files, never a working server or player account directory."""
    if not source.is_dir() or destination.exists():
        raise ValueError("Expected an existing snapshot and a new private destination")
    for name, expected in asset("snapshot").items():
        src = source / name
        if (
            src.is_symlink()
            or not src.is_file()
            or not src.resolve().is_relative_to(source.resolve())
        ):
            raise ValueError(f"Missing or linked snapshot file {name}")
        if src.stat().st_size > 16 * 1024**2:
            raise ValueError(f"Unexpected size for {name}")
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Snapshot file does not match the archived world: {name}")
        path = destination / name
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as fp:
            fp.write(data)


def slot_digest(rows: list[dict]) -> str:
    return fingerprint(rows)
