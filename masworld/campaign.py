"""Public reconstruction of the archived independent policy interface."""

from __future__ import annotations

import time
from collections import deque
from math import isfinite
from pathlib import Path

from .actions import ALIASES, FIELDS
from .codec import canonical, fingerprint
from .policies import Chat, Reply
from .reference import CONDITIONS, PAPER_MODELS, SHA256, asset
from .tokenizer import Counter

INPUT = 32_768
VISIBLE = 2_048
PAGE_HELP = (
    "Use absolute XYZ. xyz entries are [x,y,z]. x_runs are [y,z,x_start,x_end], inclusive. "
    "A means any facing, N/E/S/W are directions, x/y/z are axes. "
    "Read your own public_blueprint_goals view. same_as points to an identical view. "
    "Use observe.target_page (zero-based) to change page and observe.target_offset "
    "to select an atom (one xyz or one run). When has_more, continue at window_end."
)


def tool_contract(solo: bool) -> dict:
    """Generate the model's tool list from the same schema that validates actions."""
    deny = {"handoff", "talk", "wait"} if solo else set()
    return {
        "tools": {
            kind: {"required": required.split(), "optional": optional.split()}
            for kind, (required, optional) in FIELDS.items()
            if kind not in deny
        },
        "aliases": {name: kind for name, kind in ALIASES.items() if kind not in deny},
        "arguments": (
            "Choose one type and supply flat fields. Use absolute integer x,y,z, "
            "Minecraft item_name, positive counts up to 64, chest or inventory "
            "for inspect_container, hand/head/torso/legs/feet for slot. "
            "A handoff transfers held items to a player, not to an agent index."
        ),
    }


def remember(ledger: dict, reading: dict, role: str, turn: int) -> None:
    """Keep only actual, timestamped local observations. Do not infer a block from an action."""
    stamp = reading.get("observed_at")
    if (
        reading.get("source") != "live_mineflayer.blockAt"
        or not isinstance(stamp, (int, float))
        or isinstance(stamp, bool)
        or not isfinite(stamp)
        or not 0 <= stamp <= time.time() + 1
        or not isinstance(reading.get("blocks"), list)
    ):
        return
    for cell in reading["blocks"]:
        if not isinstance(cell, dict) or cell.get("loaded") is not True:
            continue
        pos = cell.get("position")
        if not isinstance(pos, list) or len(pos) != 3 or not all(type(x) is int for x in pos):
            continue
        if not isinstance(cell.get("name"), str) or not cell["name"]:
            continue
        key = tuple(pos)
        if key in ledger and ledger[key]["observed_at"] > stamp:
            continue
        ledger.pop(key, None)
        ledger[key] = {**cell, "role": role, "turn": turn, "observed_at": stamp}
        if len(ledger) > 512:
            ledger.pop(next(iter(ledger)))


def fit_views(task, states, roles, public, count, limit):
    """Shrink only visible target windows. Keep at least one atom for every distinct cursor."""
    owners: dict = {}
    lengths: dict = {}
    cursors = {}
    for name, role in roles.items():
        view = states[name]["blueprint"]
        cursor = (view["page"], view["window_start"])
        owner = owners.setdefault(cursor, role)
        lengths[owner] = view["page_atom_count"] - cursor[1]
        cursors[role] = cursor

    while True:
        views = {}
        for role, cursor in cursors.items():
            owner = owners[cursor]
            views[role] = (
                task.window(*cursor, lengths[owner]) if role == owner else {"same_as": owner}
            )
        public["task_context"]["public_blueprint_goals"] = views
        if count(canonical(public)) <= limit:
            return {
                name: {"page": page, "offset": start, "atoms": lengths[owners[page, start]]}
                for name, (page, start) in zip(roles, cursors.values(), strict=True)
            }
        largest = max(lengths, key=lambda key: lengths[key])
        if lengths[largest] == 1:
            raise ValueError(
                "Mandatory observations and one atom per role exceed the context budget"
            )
        lengths[largest] //= 2


class CampaignChat(Chat):
    """Independent requests with checked templates, a team barrier and role-private memory."""

    incremental_memory = True
    role_wrapper = True

    def __init__(
        self, model: str, base_url: str, condition: str, tokenizer: Path, transport="standard"
    ):
        if model not in PAPER_MODELS or condition not in CONDITIONS:
            raise ValueError("Unknown model or evaluation condition")
        if transport not in {"standard", "bailian"}:
            raise ValueError("Unknown reference transport")
        super().__init__(model, base_url, VISIBLE)
        self.condition = condition
        self.transport = transport
        self.template = asset("instructions")[condition]
        self.count = Counter(tokenizer)
        self.team_size = int(condition[-1])
        self.snapshot_budget = 28_672 if self.team_size <= 2 else 26_624
        self.receipt = {
            "profile": condition,
            "instructions_sha256": SHA256["instructions"],
            "tokenizer": self.count.receipt,
            "public_tokens": self.snapshot_budget,
            "input_tokens": INPUT,
            "visible_output_tokens": VISIBLE,
            "transport_options": {k: v for k, v in self.payload([]).items() if k != "messages"},
        }
        self.history: deque = deque(maxlen=8)
        self.ledger: dict = {}
        self.prepared: dict = {}
        self.details: dict = {}

    def payload(self, messages):
        if self.transport == "standard":
            return super().payload(messages)
        # Archived wire settings apply only when the caller explicitly selects this transport.
        params = {
            **super().payload(messages),
            "temperature": 1.0,
            "max_tokens": 32_768,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.name == "deepseek-v4-pro-0813":
            params.update(thinking={"type": "enabled"}, reasoning_effort="max")
        elif self.name == "glm-5.3":
            params.update(
                enable_thinking=True, reasoning_effort="high" if self.team_size == 1 else "max"
            )
        else:
            params.update(enable_thinking=True, reasoning_effort="xhigh")
        return params

    def _content(self, state, roles, public, history):
        name = state["self"]
        role = roles[name]
        prior = state["previous_results"].get(name, {})
        payload = {
            "public_state": public,
            "private_plan": state["private_memory"],
            "previous_validation": prior.get("result", {}).get("message")
            if prior and prior["action"] is None
            else None,
        }
        if self.team_size == 1:
            if history:
                payload["historical_local_readbacks"] = history
            return self.template + canonical(payload)
        if self.ledger:
            payload["public_state"] = {
                **public,
                "physical_progress_ledger": {
                    "source": "local readbacks only; no checker or missing-cell oracle",
                    "historical": True,
                    "cells": history,
                    "omitted_oldest_cells": min(128, len(self.ledger)) - len(history),
                },
            }
        mates = [other for other in roles if other != name]
        head = self.template["instruction"].format(
            name=name,
            role=role,
            teammate=mates[0],
            teammates=", ".join(f"{other} ({roles[other]})" for other in mates),
        )
        turn = state["round"] - 1
        payload.update(
            communication_enabled=True,
            inbox=[
                {
                    "sender": roles[m["from"]],
                    "recipient": role,
                    "text": m["text"],
                    "sent_round": turn - 1,
                    "delivery_round": turn,
                    "provenance": "agent_authored_unverified",
                }
                for m in state["inbox"]
            ],
        )
        return (
            head
            + canonical(payload)
            + "\nOnly "
            + name
            + "'s action now. Flat shape example only (choose your actual action): "
            + '{"type":"observe"}. Never output another player\'s action.'
            + self.template["cooperation"]
        )

    def prepare(self, task, world, states):
        """Prepare and admit every request before sending any request for this round."""
        if len(states) != self.team_size:
            raise ValueError("Roster does not match the selected campaign")
        first = next(iter(states.values()))
        if first["communication"] != (self.team_size > 1):
            raise ValueError("Unexpected communication setting")
        if first["round"] == 1:
            self.history.clear()
            self.ledger.clear()
        self.prepared.clear()
        self.details.clear()
        roles = {n: f"agent_{i}" for i, n in enumerate(states)}
        turn = first["round"] - 1
        last = {roles[n]: v for n, v in first["previous_results"].items()}
        if last:
            self.history.append({"turn": turn - 1, "actions": last})
        positions: dict = {}
        for row in reversed(self.history):
            for entry in row["actions"].values():
                a = entry["action"] or {}
                if a.get("type") in ("place", "break", "use_item_on_block"):
                    positions[tuple(a[k] for k in "xyz")] = None
        nearby = world.local_readbacks(list(positions)[:32])
        observations = {}
        for n, role in roles.items():
            remember(self.ledger, nearby[n], role, turn)
            obs = first["observations"][n]
            observations[role] = {k: obs[k] for k in ("position", "inventory", "held_item")}
            observations[role]["local_readback"] = nearby[n]
        public = {
            "turn": turn,
            "real_rollout": True,
            "observations": observations,
            "last_results": last,
            "task_context": {
                "goal": task.goal,
                "players": {role: n for n, role in roles.items()},
                "tool_contract": tool_contract(len(roles) == 1),
                "public_blueprint_goal": {
                    "required_cells": len(task.targets),
                    "page_count": len(task.pages),
                    "world_bounds": [task.low, task.high],
                    "page_access": PAGE_HELP,
                },
            },
            "recent_action_history": list(self.history)[:-1],
        }
        # Keep the previous result and all observations even after an unusually long scan.
        while (
            public["recent_action_history"]
            and self.count(canonical(public)) > self.snapshot_budget - 1024
        ):
            public["recent_action_history"].pop(0)
        cursors = fit_views(task, states, roles, public, self.count, self.snapshot_budget)
        for name, state in states.items():
            history = list(self.ledger.values())[-128:]
            while True:
                content = self._content(state, roles, public, history)
                size = self.count(content)
                if size <= INPUT:
                    break
                if not history:
                    raise ValueError("Mandatory role state exceeds reference input budget")
                history = history[max(1, len(history) // 4) :]
            messages = [{"role": "user", "content": content}]
            self.prepared[name] = messages
            self.details[name] = {
                "input_reference_tokens": size,
                "goal_window": cursors[name],
                "messages_sha256": fingerprint(messages),
            }

    def decide(self, state, timeout) -> Reply:
        name = state["self"]
        reply = self.request(self.prepared[name], timeout)
        size = self.count(reply.text)
        self.details[name]["visible_output_reference_tokens"] = size
        if size > VISIBLE:
            reply.rejection = "Visible output exceeds reference token budget"
        return reply

    def audit(self, name):
        return self.details[name].copy()
