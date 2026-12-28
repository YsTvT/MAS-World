"""Game setup only. No model output is ever forwarded to the server console."""

from __future__ import annotations

import json

from .reference import WORLD_SEED
from .resources import CAMP
from .tasks import Task, material


def settings(port: int, demo: bool) -> str:
    # Offline sessions must never listen on another interface.
    values = {
        "server-ip": "127.0.0.1",
        "server-port": port,
        "level-name": "benchmark",
        "level-seed": 42 if demo else WORLD_SEED,
        "level-type": r"minecraft\:flat" if demo else r"minecraft\:normal",
        "generate-structures": not demo,
        "online-mode": False,
        "enforce-secure-profile": False,
        "difficulty": "peaceful" if demo else "easy",
        "gamemode": "survival" if demo else "creative",
        "pvp": not demo,
        "enable-command-block": False,
        "enable-rcon": False,
        "enable-query": False,
        "spawn-protection": 0 if demo else 16,
        "allow-flight": demo,
        "max-players": 12,
        "view-distance": 6 if demo else 10,
        "simulation-distance": 5 if demo else 10,
    }
    return "".join(f"{name}={str(value).lower()}\n" for name, value in values.items())


def platform(task: Task) -> tuple[int, ...]:
    x, y, z = task.low
    right, back = (max(p[i] for p in task.targets) for i in (0, 2))
    return min(x - 3, -7), y - 1, min(z - 3, -7), max(right + 3, 1), max(back + 3, 7)


def site_commands(task: Task) -> list[str]:
    common = [
        "gamerule doMobSpawning false",
        "gamerule keepInventory true",
        "gamerule doDaylightCycle false",
        "time set day",
        "difficulty peaceful",
        "weather clear",
    ]
    if task.task_id == "demo":
        return [
            *common,
            "gamerule randomTickSpeed 0",
            "gamerule spawnRadius 0",
            "fill -12 102 -12 12 102 12 minecraft:stone",
            "setworldspawn -6 103 0",
        ]
    left, floor, front, right, back = platform(task)
    if floor != 102 or (right - left + 1) * (back - front + 1) > 30000:
        raise ValueError("Build platform exceeds the original setup bounds")
    # Both clear regions, the camp and the final task-specific repair are from the game judge.
    # Splitting the right-hand region keeps each /fill under the vanilla command limit.
    label = json.dumps(json.dumps({"text": task.goal, "color": "blue"}, ensure_ascii=True))
    return [
        *common,
        "kill @e[type=!minecraft:player]",
        "fill 0 103 -40 40 111 40 minecraft:air",
        "fill 0 112 -40 40 120 40 minecraft:air",
        "fill 0 121 -40 40 123 40 minecraft:air",
        "fill -2 103 -19 -40 123 19 minecraft:air",
        "fill -19 102 -20 -5 102 7 minecraft:stone_bricks",
        "fill -19 101 -20 -5 99 7 minecraft:dirt",
        "fill -5 103 -4 -5 107 4 minecraft:air",
        "fill -2 103 4 -2 107 -4 minecraft:stone_bricks",
        "fill -2 103 4 -5 107 4 minecraft:stone_bricks",
        "fill -2 103 -4 -5 107 -4 minecraft:stone_bricks",
        "fill -2 107 -4 -5 107 4 minecraft:glass",
        "fill -2 102 -4 -5 101 4 minecraft:stone_bricks",
        f"setblock -3 105 0 minecraft:oak_wall_sign[facing=west]{{Text2:{label}}}",
        "setblock -4 103 0 minecraft:chest[facing=west]",
        "setblock -4 103 -1 minecraft:crafting_table",
        "setblock -4 103 1 minecraft:furnace[facing=west]",
        "setblock -4 103 -2 minecraft:spruce_planks",
        "setblock -4 103 2 minecraft:spruce_planks",
        "fill -3 103 -3 -3 104 3 minecraft:spruce_planks",
        "setblock -4 103 -3 minecraft:spruce_fence",
        "setblock -4 103 3 minecraft:spruce_fence",
        f"fill {left} {floor} {front} {right} {floor} {back} minecraft:stone_bricks",
        # The four temporary glass walls are gone before the first policy call.
        "fill -19 103 -20 -19 118 7 minecraft:air replace minecraft:glass",
        "fill -5 103 -20 -5 118 7 minecraft:air replace minecraft:glass",
        "fill -19 103 7 -5 118 7 minecraft:air replace minecraft:glass",
        "fill -19 103 -20 -5 118 -20 minecraft:air replace minecraft:glass",
        "time set 0",
    ]


def player_commands(name: str, point, row) -> list[str]:
    x, y, z = point
    result = [
        f"tp {name} {x + 0.5} {y} {z + 0.5}",
        f"spawnpoint {name} {x} {y} {z}",
        f"gamemode survival {name}",
        f"effect give {name} minecraft:instant_health 1 5 true",
        f"clear {name}",
    ]
    # Mineflayer slots 9..35 are inventory.0..26 and slots 36..44 are hotbar.0..8.
    for i, stack in enumerate(row["slots"]):
        if stack:
            item, count = stack
            material(item)
            dest = f"inventory.{i}" if i < 27 else f"hotbar.{i - 27}"
            result.append(f"item replace entity {name} {dest} with minecraft:{item} {count}")
    return result


def checkpoints(task: Task, points) -> dict[tuple[int, int, int], str]:
    if task.task_id == "demo":
        return {}
    left, y, front, right, back = platform(task)
    probes = {(-4, 103, z): name for z, name in enumerate(CAMP, -3)}
    probes.update({(x, y, z): "stone_bricks" for x in (left, right) for z in (front, back)})
    for x, y, z in points:
        probes[(x, y - 1, z)] = "stone_bricks"
        probes[(x, y, z)] = probes[(x, y + 1, z)] = "air"
    return probes
