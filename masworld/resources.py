"""Restore captured player inventories before the first decision."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy

from .reference import asset, slot_digest, start_record
from .tasks import NAMES, Task, material, xyz

# Preserve the names and target coordinates used by the native checker.
NON_VANILLA = frozenset(
    {
        "block_boundary",
        "block_dark_lamp",
        "block_glass_slab",
        "block_glass_stairs",
        "block_grass_stairs",
        "block_light_switch",
        "block_paper_lantern",
        "block_phasic",
        "block_quartz_crete",
        "block_quartz_crete_slab",
        "block_quartz_crete_smooth",
        "block_quartz_crete_smooth_slab",
        "block_quartz_crete_smooth_stairs",
        "block_quartz_crete_stairs",
    }
)

CAMP = (
    "spruce_fence",
    "spruce_planks",
    "crafting_table",
    "chest",
    "furnace",
    "spruce_planks",
    "spruce_fence",
)


def _split(rows: list[dict]) -> list[dict]:
    """One split sends parent i to i and i+N, preserving the original slot index."""
    n = len(rows)
    children = [{"selected": r["selected"], "slots": [None] * 36} for r in rows * 2]
    for i, row in enumerate(rows):
        extra = 0
        for j, stack in enumerate(row["slots"]):
            if stack is None:
                continue
            item, count = stack
            half, odd = divmod(count, 2)
            for k in (0, 1):
                amount = half + int(odd and k == extra)
                if amount:
                    children[i + n * k]["slots"][j] = [item, amount]
            extra ^= odd
    return children


def inventory_slots(task: Task, players: int) -> list[dict]:
    if players not in (1, 2, 4, 8):
        raise ValueError("Expected 1, 2, 4 or 8 players")
    if task.task_id == "demo":
        return [
            {"selected": 0, "slots": [None] * 27 + [["stone_bricks", 8 // players]] + [None] * 8}
            for _ in range(players)
        ]
    entry = start_record(task)
    # In SAS only Alice is present. Bob contributes neither inventory nor messages.
    rows = deepcopy(entry["pair"][:players])
    while len(rows) < players:
        rows = _split(rows)
    if slot_digest(rows) != entry["slots_sha256"][str(players)]:
        raise ValueError("Starting slots or held items differ from the experiment")
    return rows


def spawn(task: Task, i: int):
    if task.task_id == "demo":
        return (-2 + i % 4, 103, 0 if i < 4 else 3)
    return (-7 + i // 4, 103, (0, 3, 1, 2)[i % 4])


def stages(task: Task, n: int, reference: dict | None = None):
    default = [spawn(task, i) for i in range(n)]
    if reference is None:
        return default
    if (reference["task_id"], reference["seed"], reference["builders"]) != (
        task.task_id,
        task.seed,
        n,
    ):
        raise ValueError("Incompatible start reference")
    key = f"{reference['model']}/{task.task_id}/{reference['condition']}"
    points = [xyz(p) for p in asset("attribution")["alternate_starts"].get(key, default)]
    if (
        len(set(points)) != n
        or len(points) != n
        or any(
            y != 103
            or not -8 <= x <= -5
            or abs(z) > 3
            or (x, y, z) in task.targets
            or (x, y + 1, z) in task.targets
            for x, y, z in points
        )
    ):
        raise ValueError("Invalid archived staging area")
    return points


def supplies(task: Task, team: tuple[str, ...], sizes: dict[str, int] | None = None) -> dict:
    if team != NAMES[: len(team)] or len(team) not in (1, 2, 4, 8):
        raise ValueError("Invalid builder roster")
    inventories = {}
    rows = inventory_slots(task, len(team))
    for builder, row in zip(team, rows, strict=True):
        if len(row["slots"]) != 36 or not 0 <= row["selected"] < 9:
            raise ValueError("Invalid native inventory")
        items: Counter[str] = Counter()
        for stack in row["slots"]:
            if stack is None:
                continue
            item, count = stack
            material(item)
            if not 0 < count <= (sizes.get(item, 0) if sizes is not None else 64):
                raise ValueError(f"Invalid starting stack for {item}")
            items[item] += count
        inventories[builder] = dict(items)
    missing = Counter(n for n, _ in task.targets.values() if n in NON_VANILLA)
    if task.task_id != "demo" and missing != start_record(task)["unavailable"]:
        raise ValueError("Unexpected material registry difference")
    # The original camp creates exactly one chest. Do not infer extra supplies from the goal.
    return {
        "slots": rows,
        "inventories": inventories,
        "chests": [] if task.task_id == "demo" else [{"position": [-4, 103, 0], "stacks": []}],
        "unavailable": dict(missing),
    }
