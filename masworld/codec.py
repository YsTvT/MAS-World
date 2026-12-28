"""Lossless block codec, adapted from the original MASbench public goal encoder."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping


class PublicGoalError(ValueError):
    pass


FACING = frozenset(("A", "W", "E", "S", "N", "x", "y", "z"))
IGNORED_NAMES = frozenset(("air", "water", "lava"))
ENCODING = "material_facing_xyz_or_x_runs.v1"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise PublicGoalError(message)


def _xyz(value):
    require(
        isinstance(value, list) and len(value) == 3 and all(type(item) is int for item in value),
        "target positions must be integer xyz lists",
    )
    return tuple(value)


def _cells(blocks):
    require(isinstance(blocks, list), "blueprint blocks must be a list")
    result = []
    for block in blocks:
        require(isinstance(block, Mapping), "blueprint block must be an object")
        name, facing = block.get("name"), block.get("facing")
        require(
            isinstance(name, str) and bool(name) and isinstance(facing, str) and facing in FACING,
            "invalid target material/facing",
        )
        result.append((name, facing, *_xyz(block.get("position"))))
    return result


def _bounds(cells):
    return {
        "min": [min(cell[axis] for cell in cells) for axis in (2, 3, 4)],
        "max": [max(cell[axis] for cell in cells) for axis in (2, 3, 4)],
    }


def encode_blocks(blocks):
    """Group by material/facing; choose exact xyz or inclusive x-runs."""
    groups = defaultdict(list)
    for name, facing, x, y, z in _cells(blocks):
        groups[(name, facing)].append([x, y, z])
    encoded = []
    for (name, facing), positions in sorted(groups.items()):
        positions.sort(key=lambda xyz: (xyz[1], xyz[2], xyz[0]))
        group = {"material": name, "facing": facing, "xyz": positions}
        # Duplicate requirements remain duplicated; do not turn the target
        # into a set. Such groups use xyz rather than an ambiguous run count.
        if len({tuple(xyz) for xyz in positions}) == len(positions):
            rows = defaultdict(list)
            for x, y, z in positions:
                rows[(y, z)].append(x)
            runs = []
            for (y, z), xs in sorted(rows.items()):
                start = end = xs[0]
                for x in xs[1:]:
                    if x == end + 1:
                        end = x
                    else:
                        runs.append([y, z, start, end])
                        start = end = x
                runs.append([y, z, start, end])
            candidate = {"material": name, "facing": facing, "x_runs": runs}
            if len(canonical(candidate).encode()) < len(canonical(group).encode()):
                group = candidate
        encoded.append(group)
    return encoded


def decode_blocks(groups, *, max_cells=1_000_000):
    require(isinstance(groups, list), "encoded target groups must be a list")
    result: list[dict] = []
    for group in groups:
        require(isinstance(group, Mapping), "encoded target group must be an object")
        name, facing = group.get("material"), group.get("facing")
        require(
            isinstance(name, str) and bool(name) and isinstance(facing, str) and facing in FACING,
            "invalid encoded material/facing",
        )
        require(
            ("xyz" in group) != ("x_runs" in group),
            "group must have exactly one coordinate encoding",
        )
        mode = "xyz" if "xyz" in group else "x_runs"
        require(isinstance(group[mode], list), "coordinate encoding must be a list")
        positions: Iterable[tuple[int, int, int]]
        for value in group[mode]:
            if mode == "xyz":
                positions = [_xyz(value)]
            else:
                require(
                    isinstance(value, list)
                    and len(value) == 4
                    and all(type(v) is int for v in value),
                    "x-run must be [y,z,x_start,x_end] integers",
                )
                y, z, start, end = value
                require(
                    end >= start and len(result) + end - start + 1 <= max_cells,
                    "invalid or oversized x-run",
                )
                positions = ((x, y, z) for x in range(start, end + 1))
            for xyz in positions:
                require(len(result) < max_cells, "decoded target exceeds expected cell bound")
                result.append({"name": name, "facing": facing, "position": list(xyz)})
    return result
