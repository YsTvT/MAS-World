"""Validated, one-player actions. A model can never send a console command."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .tasks import material, xyz

ALIASES = {
    "navigateTo": "move",
    "placeBlock": "place",
    "MineBlock": "break",
    "mine": "break",
    "gather": "break",
    "handoverBlock": "handoff",
    "scanNearbyEntities": "observe",
    "withdrawItem": "withdraw",
    "storeItem": "deposit",
    "craftBlock": "craft",
    "fetchContainerContents": "inspect_container",
    "inspect": "inspect_container",
    "fetch_container": "inspect_container",
    "store": "deposit",
    "useItemOnBlock": "use_item_on_block",
    "equipItem": "equip",
    "talkTo": "talk",
    "waitForFeedback": "wait",
}
FIELDS = {
    "observe": ("", "target_page target_offset item_name radius item_num"),
    "move": ("x y z", ""),
    "place": ("x y z item_name", "facing"),
    "break": ("x y z", ""),
    "handoff": ("item_name item_count target_player_name", ""),
    "withdraw": ("item_name item_count", "from_name"),
    "deposit": ("item_name item_count", "to_name"),
    "craft": ("item_name count", ""),
    "inspect_container": ("item_name", "position"),
    "equip": ("item_name slot", ""),
    "use_item_on_block": ("x y z item_name", ""),
    "talk": ("entity_name message", ""),
    "wait": ("entity_name", "seconds"),
    "idle": ("", ""),
    "submit": ("", ""),
}


@dataclass(frozen=True)
class Decision:
    action: dict
    message: str = ""
    memory: dict | None = None


def _unique(items):
    obj = {}
    for k, v in items:
        if k in obj:
            raise ValueError("Duplicate JSON key")
        obj[k] = v
    return obj


def _reject_constant(_):
    raise ValueError("Non-finite JSON number")


def _read_object(raw: str) -> dict:
    if not isinstance(raw, str) or len(raw) > 32_768:
        raise ValueError("Expected a short JSON action")
    fence = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n\s*```\s*", raw, re.DOTALL)
    try:
        obj = json.loads(
            fence[1] if fence else raw, object_pairs_hook=_unique, parse_constant=_reject_constant
        )
        json.dumps(obj, ensure_ascii=False).encode("utf-8")
    except (json.JSONDecodeError, RecursionError, UnicodeError) as err:
        raise ValueError("Invalid JSON action") from err
    if not isinstance(obj, dict):
        raise ValueError("Expected one flat action")
    return obj


def split_joint(raw: str) -> tuple[str, str]:
    obj = _read_object(raw)
    if set(obj) != {"agent_0", "agent_1"} or not all(isinstance(v, dict) for v in obj.values()):
        raise ValueError("Expected agent_0 and agent_1 actions")
    return json.dumps(obj["agent_0"]), json.dumps(obj["agent_1"])


def parse(
    raw: str,
    actor: str,
    team: tuple[str, ...],
    pages: int,
    communication: bool,
    *,
    role_wrapper: bool = False,
) -> Decision:
    obj = _read_object(raw)
    if role_wrapper:
        role = f"agent_{team.index(actor)}"
        if set(obj) == {role} and isinstance(obj[role], dict):
            obj = obj[role]
    msg = obj.pop("_message", "")
    if not isinstance(msg, str) or len(msg) > 480 or (not communication and msg):
        raise ValueError("Unexpected or oversized message")
    memory = obj.pop("_working_memory", None)
    if memory is not None:
        allowed = {"objective", "next_checkpoint", "role_agreement", "open_issues"}
        if not isinstance(memory, dict) or set(memory) - allowed:
            raise ValueError("Unknown private memory field")
        for key, val in memory.items():
            if key == "open_issues":
                if (
                    not isinstance(val, list)
                    or len(val) > 4
                    or any(not isinstance(v, str) or len(v) > 128 for v in val)
                ):
                    raise ValueError("Invalid open issues")
            elif not isinstance(val, str) or len(val) > 256:
                raise ValueError("Invalid private memory")
    kind = obj.get("type")
    if not isinstance(kind, str):
        raise ValueError("Missing action type")
    kind = obj["type"] = ALIASES.get(kind, kind)
    if kind not in FIELDS:
        raise ValueError("Unknown tool")
    req, opt = (set(f.split()) for f in FIELDS[kind])
    if req - set(obj) or set(obj) - req - opt - {"type"}:
        raise ValueError(f"Unexpected or missing arguments for {kind}")
    if "x" in req:
        xyz([obj[k] for k in "xyz"])
    if kind == "place":
        obj.setdefault("facing", "A")
    if kind == "observe" and obj.get("item_name") == "":
        obj.pop("item_name")
    if "item_name" in obj:
        material(obj["item_name"], obj.get("facing", "A"))
    if kind == "equip" and obj["slot"] not in ("hand", "head", "torso", "legs", "feet"):
        raise ValueError("Invalid equipment slot")
    if kind == "inspect_container":
        if obj["item_name"] not in ("inventory", "chest", "container"):
            raise ValueError("Expected a chest or inventory")
        if obj.get("position", []) not in ([], [0, 0, 0]):
            xyz(obj["position"])
        else:
            obj.pop("position", None)
    if kind in ("talk", "wait"):
        if not communication or obj["entity_name"] not in team or obj["entity_name"] == actor:
            raise ValueError("A message needs a teammate and an enabled channel")
        if kind == "talk":
            direct = obj.pop("message")
            if msg or not isinstance(direct, str) or not 0 < len(direct) <= 480:
                raise ValueError("Expected one short direct message")
            msg = direct
        else:
            obj.setdefault("seconds", 2)
    for key, low, high in (
        ("seconds", 1, 5),
        ("count", 1, 64),
        ("item_count", 1, 64),
        ("radius", 1, 32),
        ("item_num", 0, 64),
        ("target_page", 0, pages - 1),
        ("target_offset", 0, 1_000_000),
    ):
        if key in obj and (type(obj[key]) is not int or not low <= obj[key] <= high):
            raise ValueError(f"Invalid {key}")
    if kind == "handoff" and (
        obj["target_player_name"] not in team or obj["target_player_name"] == actor
    ):
        raise ValueError("A handoff requires another builder in this world")
    if any(obj.get(k, "chest") not in ("chest", "container") for k in ("to_name", "from_name")):
        raise ValueError("Expected a chest")
    return Decision(obj, msg, memory)
