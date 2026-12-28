"""Decode public tasks once. All other modules use absolute integer world coordinates."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cached_property
from math import prod
from typing import Any

from .codec import FACING, IGNORED_NAMES, canonical, decode_blocks, encode_blocks, fingerprint

Pos = tuple[int, int, int]
Block = tuple[str, str]
World = dict[Pos, Block]
NAMES = ("Alice", "Bob", "Charlie", "Dave", "Eve", "Frank", "Grace", "Henry")
ITEM = re.compile(r"[a-z0-9_]{1,80}")
AIR = ("air", "A")


def xyz(values) -> Pos:
    if (
        not isinstance(values, (list, tuple))
        or len(values) != 3
        or any(type(v) is not int or abs(v) > 30_000_000 for v in values)
    ):
        raise ValueError("Expected three integer coordinates")
    return tuple(values)


def material(name: Any, facing: Any = "A") -> Block:
    if not isinstance(name, str) or not ITEM.fullmatch(name):
        raise ValueError("Invalid Minecraft material")
    if not isinstance(facing, str) or facing not in FACING:
        raise ValueError("Invalid block orientation")
    return (name, facing)


def records(world: World) -> list[dict]:
    return [{"position": list(p), "name": b[0], "facing": b[1]} for p, b in sorted(world.items())]


def world_from_records(rows: list[dict]) -> World:
    cells: World = {}
    for row in rows:
        p = xyz(row["position"])
        if p in cells:
            raise ValueError("Duplicate world position")
        cells[p] = material(row["name"], row.get("facing", "A"))
    return cells


@dataclass(frozen=True)
class Task:
    task_id: int | str
    seed: int
    goal: str
    round_limit: int
    targets: World
    low: Pos
    high: Pos

    @classmethod
    def from_row(cls, row: dict) -> Task:
        offset = xyz(row["world_offset"])
        blueprint = row["blueprint"]
        size = xyz(blueprint["size"])
        positions = []
        targets = {}
        for block in blueprint["blocks"]:
            p = xyz([n + d for n, d in zip(xyz(block["position"]), offset, strict=True)])
            positions.append(p)
            value = material(block["name"], block["facing"])
            if value[0] in IGNORED_NAMES:
                continue
            if p in targets:
                raise ValueError("Duplicate scored cell")
            targets[p] = value
        if not targets or len(targets) != row["scored_blocks"]:
            raise ValueError("Scored block count mismatch")
        low = xyz([min(v) for v in zip(*positions, strict=True)])
        # Preserve the checker's inclusive map limits, including liquid-only margins.
        high = xyz([v + d for v, d in zip(low, size, strict=True)])
        if any(d < 0 for d in size) or prod(d + 1 for d in size) > 1_000_000:
            raise ValueError("Invalid blueprint extent")
        if any(any(a > b for a, b in zip(p, high, strict=True)) for p in positions):
            raise ValueError("Block outside declared blueprint bounds")
        limit = row["round_limit"]
        if type(limit) is not int or limit <= 0 or type(row["seed"]) is not int:
            raise ValueError("Invalid task budget or seed")
        return cls(row["task_id"], row["seed"], row["goal"], limit, targets, low, high)

    @cached_property
    def signature(self) -> str:
        return fingerprint([self.task_id, self.seed, self.low, self.high, records(self.targets)])

    @cached_property
    def pages(self) -> list[list[dict]]:
        """A lossless, deterministic partition, independent of the live world and all policies."""
        chunks: list[list[dict]] = [[]]
        size = 0
        for group in encode_blocks(records(self.targets)):
            mode = "x_runs" if "x_runs" in group else "xyz"
            # Split even a very large material group into manageable pieces.
            for start in range(0, len(group[mode]), 128):
                part = {**group, mode: group[mode][start : start + 128]}
                cost = len(canonical(part)) + 1
                if chunks[-1] and size + cost > 12_000:
                    chunks.append([])
                    size = 0
                chunks[-1].append(part)
                size += cost
        restored = world_from_records(decode_blocks([g for page in chunks for g in page]))
        if restored != self.targets:
            raise ValueError("Goal encoding changed the target")
        return chunks

    def window(self, page: int, offset: int = 0, length: int | None = None) -> dict:
        """One cursor unit is one xyz entry or one complete, inclusive x-run."""
        if type(page) is not int or not 0 <= page < len(self.pages):
            raise ValueError("Invalid target_page")
        groups = self.pages[page]
        count = sum(len(g.get("xyz", g.get("x_runs", []))) for g in groups)
        if type(offset) is not int or not 0 <= offset < count:
            raise ValueError("Invalid target_offset")
        if length is not None and (type(length) is not int or length < 1):
            raise ValueError("Window size must be positive")
        end = count if length is None else min(count, offset + length)
        index = 0
        selected = []
        for group in groups:
            mode = "xyz" if "xyz" in group else "x_runs"
            entries = group[mode]
            left = max(0, offset - index)
            right = min(len(entries), end - index)
            if left < right:
                selected.append({**group, mode: entries[left:right]})
            index += len(entries)
            if index >= end:
                break
        return {
            "page": page,
            "count": len(self.pages),
            "page_atom_count": count,
            "window_start": offset,
            "window_end": end,
            "has_more": end < count,
            "groups": selected,
        }

    def describe(self) -> dict:
        return {
            "task_id": self.task_id,
            "seed": self.seed,
            "goal": self.goal,
            "scored_blocks": len(self.targets),
            "round_limit": self.round_limit,
            "bounds": [list(self.low), list(self.high)],
            "goal_sha256": self.signature,
            "pages": len(self.pages),
        }


def demo() -> Task:
    """Tiny public example, disjoint from all evaluation and training records."""
    cells = {(x, 103, z): ("stone_bricks", "A") for z in (1, 2) for x in range(-2, 2)}
    return Task(
        "demo", 42, "Build a 4-by-2 stone brick floor", 32, cells, (-2, 103, 1), (1, 103, 2)
    )
