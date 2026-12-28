"""BHR on target cells, VHR on occupied rays of the final world."""

from __future__ import annotations

from .codec import IGNORED_NAMES
from .tasks import AIR, Pos, Task, World

# name, depth axis, direction of the observer relative to the build
# Preserve the native summation order as well as the directions.
VIEWS = (("east", 0, 1), ("north", 2, -1), ("south", 2, 1), ("west", 0, -1), ("top", 1, 1))


def project(cells: World, task: Task, axis: int, sign: int) -> dict[tuple[int, int], Pos]:
    nearest: dict[tuple[int, int], Pos] = {}
    for pos, (name, _) in cells.items():
        if name in IGNORED_NAMES or not all(
            lo <= val <= hi for lo, val, hi in zip(task.low, pos, task.high, strict=True)
        ):
            continue
        ray = (pos[(axis + 1) % 3], pos[(axis + 2) % 3])
        if ray not in nearest or sign * pos[axis] > sign * nearest[ray][axis]:
            nearest[ray] = pos
    return nearest


class Checker:
    def __init__(self, task: Task):
        if not task.targets:
            raise ValueError("Cannot score an empty blueprint")
        self.task = task
        self.visible = {key: project(task.targets, task, axis, sign) for key, axis, sign in VIEWS}

    def score(self, world: World) -> dict:
        correct = 0
        for pos, (name, facing) in self.task.targets.items():
            actual, orientation = world.get(pos, AIR)
            correct += actual == name and (facing == "A" or facing == orientation)
        per_view = {}
        for key, axis, sign in VIEWS:
            goal = self.visible[key]
            front = project(world, self.task, axis, sign)
            hits = sum(
                ray in front and world[front[ray]][0] == self.task.targets[pos][0]
                for ray, pos in goal.items()
            )
            per_view[key] = hits / len(goal)
        return {
            "block_hit_rate": correct / len(self.task.targets),
            "view_hit_rate": sum(per_view.values()) / len(per_view),
            "matched_blocks": correct,
            "scored_blocks": len(self.task.targets),
            "views": per_view,
        }
