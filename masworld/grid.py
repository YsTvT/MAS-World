"""A small deterministic world for protocol tests. It is not the Minecraft benchmark."""

from __future__ import annotations

from collections import Counter

from .resources import spawn, supplies
from .tasks import Task, World, records, xyz


class Grid:
    kind = "grid"

    def __init__(self, task: Task, team: tuple[str, ...]):
        self.task = task
        self.team = team
        self.blocks: World = {}
        self.positions = {n: spawn(task, i) for i, n in enumerate(team)}
        plan = supplies(task, team)
        self.items = {n: Counter(inv) for n, inv in plan["inventories"].items()}
        self.stores = {}
        for chest in plan["chests"]:
            inv: Counter[str] = Counter()
            for item, amount in chest["stacks"]:
                inv[item] += amount
            self.stores[tuple(chest["position"])] = inv
        self.resources = {"chests": [list(k) for k in self.stores], "unavailable": {}}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def may_be_complete(self) -> bool:
        return len(self.blocks) >= len(self.task.targets)

    def read(self) -> World:
        return self.blocks.copy()

    def observe(self) -> dict:
        return {
            n: {
                "position": list(p),
                "inventory": dict(+self.items[n]),
                "local_readback": records(
                    {
                        q: b
                        for q, b in self.blocks.items()
                        if sum((a - c) ** 2 for a, c in zip(p, q, strict=True)) <= 16
                    }
                )[:64],
            }
            for n, p in self.positions.items()
        }

    def act(self, actor: str, action: dict) -> dict:
        kind = action["type"]
        item = action.get("item_name", "")
        count = action.get("item_count", 1)
        inv = self.items[actor]
        if kind in ("move", "break", "place"):
            pos = xyz([action[k] for k in "xyz"])
            if kind == "move":
                self.positions[actor] = pos
            elif kind == "break":
                old = self.blocks.pop(pos, None)
                if old is None:
                    return {"ok": False, "message": "No block"}
                inv[old[0]] += 1
            else:
                if pos in self.blocks or inv[item] < 1:
                    return {"ok": False, "message": "Occupied cell or missing material"}
                self.blocks[pos] = (item, action["facing"])
                inv[item] -= 1
        elif kind in ("handoff", "withdraw", "deposit"):
            if kind == "handoff":
                other = self.items[action["target_player_name"]]
            else:
                if not self.stores:
                    return {"ok": False, "message": "No chest"}
                pos = self.positions[actor]
                nearest = min(
                    self.stores,
                    key=lambda q: sum((a - b) ** 2 for a, b in zip(pos, q, strict=True)),
                )
                other = self.stores[nearest]
            src, dst = (other, inv) if kind == "withdraw" else (inv, other)
            if src[item] < count:
                return {"ok": False, "message": "Insufficient stock"}
            src[item] -= count
            dst[item] += count
        elif kind == "inspect_container":
            if item == "inventory":
                return {"ok": True, "items": dict(+inv)}
            if not self.stores:
                return {"ok": False, "message": "No chest"}
            ref = self.positions[actor]
            target = (
                tuple(action["position"])
                if "position" in action
                else min(
                    self.stores,
                    key=lambda q: sum((a - b) ** 2 for a, b in zip(ref, q, strict=True)),
                )
            )
            if target not in self.stores:
                return {"ok": False, "message": "No chest there"}
            return {"ok": True, "items": dict(+self.stores[target]), "chest": list(target)}
        elif kind in ("craft", "equip", "use_item_on_block"):
            return {"ok": False, "message": "This action needs the Minecraft backend"}
        elif kind not in ("submit", "observe", "idle", "talk", "wait"):
            raise ValueError("Invalid grid action")
        return {"ok": True, "message": kind}
