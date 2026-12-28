"""One observation per role and round, independent or joint decisions, ordered actions."""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from . import __version__
from .actions import Decision, parse, split_joint
from .codec import canonical, fingerprint
from .data import REVISION
from .policies import ProviderTimeout, prompt
from .scoring import Checker
from .tasks import Task, records


@dataclass(frozen=True)
class Budget:
    seconds: float | None = None
    rounds: int | None = None
    max_calls: int | None = None
    timeout: float = 600
    reference: dict | None = None

    def __post_init__(self):
        if (self.seconds is None) == (self.rounds is None):
            raise ValueError("Choose exactly one of seconds or rounds")
        if self.reference is not None and self.rounds is None:
            raise ValueError("A matched budget requires an explicit round count")
        for n in (self.rounds, self.max_calls):
            if n is not None and (type(n) is not int or n <= 0):
                raise ValueError("Round and call limits must be positive integers")
        for v in (self.timeout, self.seconds):
            if v is not None and (not isfinite(v) or v <= 0):
                raise ValueError("Time limits must be finite and positive")

    @property
    def regime(self) -> str:
        if self.reference is not None:
            return "matched"
        return "timed" if self.seconds is not None else "fixed"


def matched_budget(
    path: Path,
    task: Task,
    model: str,
    world: str,
    *,
    communication=True,
    max_tokens=None,
    max_calls=None,
    timeout=600,
    world_source=None,
) -> Budget:
    """Reproduce completed team rounds, retaining the reference condition for aggregation."""
    report = json.loads((path / "result.json" if path.is_dir() else path).read_text())
    for key, expected in {
        "evaluation_status": "evaluated",
        "goal_sha256": task.signature,
        "seed": task.seed,
        "task_id": task.task_id,
        "builders": 2,
        "controller": "mas",
        "transport": "standard",
        "paper_budget": None,
        "version": __version__,
        "communication": communication,
        "max_tokens": max_tokens,
        "data_revision": REVISION if task.task_id != "demo" else None,
        "model": model,
        "world": world,
    }.items():
        if report.get(key) != expected:
            raise ValueError(f"Reference mismatch: {key}")
    if world_source and report.get("environment", {}).get("world_source") != world_source:
        raise ValueError("Reference mismatch: starting world")
    n = report["rounds"]
    prior = Budget(**report["budget"])
    if (
        type(n) is not int
        or not 0 < n <= task.round_limit
        or prior.regime != "timed"
        or report["calls"] < 2 * n
    ):
        raise ValueError("Reference must be a timed two-builder run with completed rounds")
    return Budget(
        rounds=n,
        max_calls=max_calls,
        timeout=timeout,
        reference={
            "seconds": prior.seconds,
            "max_calls": prior.max_calls,
            "timeout": prior.timeout,
        },
    )


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(canonical(value) + "\n", encoding="utf-8")
    temp.replace(path)


def observation_record(task: Task, world) -> dict:
    blocks = world.initial_records()
    return {
        "goal_sha256": task.signature,
        "world_source": world.receipt["world_source"],
        "blocks_sha256": fingerprint(blocks),
        "blocks": blocks,
    }


def run(
    task: Task,
    world,
    policy,
    budget: Budget,
    folder: Path,
    *,
    communication=True,
    trace_prompts=False,
    clock=time.monotonic,
) -> dict:
    """Run exactly one episode in a fresh directory. Never turn infrastructure failures into zeros."""
    team = world.team
    joint = getattr(policy, "joint", False)
    if joint and (len(team) != 2 or budget.reference is not None):
        raise ValueError("Joint control requires exactly two builders and a standalone budget")
    calls = 1 if joint else len(team)
    communication = bool(communication and len(team) > 1 and not joint)
    if budget.max_calls is not None and budget.max_calls < calls:
        raise ValueError("Call limit must cover at least one whole team round")
    if (
        budget.rounds is not None
        and budget.max_calls is not None
        and budget.max_calls < calls * budget.rounds
    ):
        raise ValueError("A fixed round budget requires enough calls to complete every round")
    checker = Checker(task)
    result = {
        **task.describe(),
        "episode_id": str(task.task_id),
        "version": __version__,
        "data_revision": REVISION if task.task_id != "demo" else None,
        "world": world.kind,
        "paper_budget": getattr(world, "reference", None),
        "transport": getattr(policy, "transport", "standard"),
        "builders": len(team),
        "communication": communication,
        "controller": "sas" if len(team) == 1 else ("joint" if joint else "mas"),
        "model": policy.name,
        "max_tokens": getattr(policy, "max_tokens", None),
        "budget": vars(budget),
        "regime": budget.regime,
        "evaluation_status": "unassessed",
        "success": None,
        "calls": 0,
        "rounds": 0,
        "invalid_actions": 0,
        "dispatched": 0,
        "messages": 0,
        "tokens": {},
        "usage_reports": 0,
    }
    if getattr(policy, "receipt", None):
        result["policy"] = policy.receipt
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    target = folder / "result.json"
    write_json(target, result)
    try:
        with world, (folder / "trace.jsonl").open("x", encoding="utf-8") as trace:
            result["unavailable_blocks"] = world.resources.get("unavailable", {})
            if getattr(world, "receipt", None):
                result["environment"] = world.receipt
                result["initial_checks"] = checker.score(world.initial)
                initial = observation_record(task, world)
                result["initial_sha256"] = initial["blocks_sha256"]
                write_json(folder / "initial_world.json", initial)
                write_json(target, result)
            reason = _play(
                task,
                world,
                policy,
                budget,
                result,
                trace,
                communication,
                trace_prompts,
                clock,
                checker,
            )
            final = world.read()
            scores = checker.score(final)
            terminal = records(final)
            result["terminal_sha256"] = fingerprint(terminal)
            write_json(folder / "world.json", {"goal_sha256": task.signature, "blocks": terminal})
        result.update(
            evaluation_status="evaluated",
            checks=scores,
            stop_reason=reason,
            success=scores["block_hit_rate"] == scores["view_hit_rate"] == 1,
        )
    except BaseException as err:
        # Provider error bodies and private paths never belong in a shareable result.
        result.update(stop_reason="interrupted", error=type(err).__name__)
        write_json(target, result)
        raise
    write_json(target, result)
    return result


def _play(task, world, policy, budget, result, trace, communication, trace_prompts, clock, checker):
    team = world.team
    private: dict[str, dict] = {n: {} for n in team}
    messages: dict[str, list[dict]] = {n: [] for n in team}
    pages = {n: 0 for n in team}
    offsets = dict(pages)
    joint = result["controller"] == "joint"
    callers = team[:1] if joint else team
    last: dict[str, dict] = {}
    tokens: Counter[str] = Counter()
    start = clock()
    limit = budget.rounds if budget.rounds is not None else task.round_limit
    deadline = start + budget.seconds if budget.seconds else None

    def time_left():
        return None if deadline is None else max(0, deadline - clock())

    def timed_out():
        return deadline is not None and clock() >= deadline

    def finish(reason):
        result["elapsed_seconds"] = round(clock() - start, 6)
        return reason

    def decide(state, timeout):
        t = clock()
        reply = policy.decide(state, timeout)
        return reply, round(clock() - t, 6)

    def log(event):
        trace.write(canonical(event) + "\n")
        trace.flush()

    def parse_for(raw, name):
        decision = parse(
            raw,
            name,
            team,
            len(task.pages),
            communication,
            role_wrapper=getattr(policy, "role_wrapper", False),
        )
        action = decision.action
        if "target_page" in action or "target_offset" in action:
            task.window(action.get("target_page", pages[name]), action.get("target_offset", 0), 1)
        return decision

    with ThreadPoolExecutor(max_workers=len(callers)) as pool:
        for number in range(1, limit + 1):
            if timed_out():
                return finish("deadline")
            if budget.max_calls is not None and result["calls"] + len(callers) > budget.max_calls:
                return finish("call_limit")
            observations = world.observe()
            remaining = time_left()
            if remaining == 0:
                return finish("deadline")
            public = {
                "task_id": task.task_id,
                "goal": task.goal,
                "builders": list(team),
                "round": number,
                "round_limit": limit,
                "fixed_rounds": deadline is None,
                "seconds_remaining": remaining,
                "communication": communication,
                "observations": observations,
                "previous_results": last,
                "resources": world.resources,
            }
            # Snapshot all inputs before calling any controller. The HTTP client is stateless.
            states = {
                n: deepcopy(
                    {
                        **public,
                        "self": n,
                        "private_memory": private[n],
                        "inbox": messages[n],
                        "blueprint": task.window(pages[n], offsets[n]),
                    }
                )
                for n in team
            }
            if joint:
                states[team[0]]["roles"] = {
                    f"agent_{i}": {
                        "name": name,
                        "blueprint": states[name]["blueprint"],
                        "memory": states[name]["private_memory"],
                    }
                    for i, name in enumerate(team)
                }
            if hasattr(policy, "prepare"):
                policy.prepare(task, world, states)
            remaining = time_left()
            if remaining == 0:
                return finish("deadline")
            timeout = budget.timeout if remaining is None else min(budget.timeout, remaining)
            pending = {n: pool.submit(decide, states[n], timeout) for n in callers}
            result["calls"] += len(callers)
            event: dict = {
                "round": number,
                "agents": {
                    n: {"page": pages[n], "offset": offsets[n], "inbox": messages[n]} for n in team
                },
                "complete": False,
            }
            choices: dict[str, Decision] = {}
            for n in callers:
                try:
                    reply, elapsed = pending[n].result()
                except ProviderTimeout:
                    if timed_out() and result["rounds"] and remaining <= budget.timeout:
                        event["agents"][n] = {"interruption": "deadline"}
                        log(event)
                        return finish("deadline")
                    raise
                tokens.update(reply.tokens)
                result["tokens"] = dict(tokens)
                result["usage_reports"] += int(bool(reply.tokens))
                # A joint response is one billable call, even if either action is invalid.
                call = event.setdefault("joint_call", {}) if joint else event["agents"][n]
                call.update(call_seconds=elapsed, usage=reply.tokens)
                if hasattr(policy, "audit"):
                    call.update(policy.audit(n))
                if trace_prompts:
                    call.update(
                        input=reply.messages or prompt(states[n]),
                        completion=reply.text.encode("utf-8", "replace").decode(),
                    )
                names = team if joint else (n,)
                try:
                    if reply.rejection:
                        raise ValueError(reply.rejection)
                    replies = split_joint(reply.text) if joint else (reply.text,)
                    decisions = {
                        actor: parse_for(raw, actor)
                        for actor, raw in zip(names, replies, strict=True)
                    }
                except ValueError as error:
                    result["invalid_actions"] += len(names)
                    for actor in names:
                        event["agents"][actor].update(action=None, rejection=str(error))
                else:
                    choices.update(decisions)
                    for actor, parsed in decisions.items():
                        event["agents"][actor].update(action=parsed.action, message=parsed.message)
            new_messages: dict[str, list[dict]] = {n: [] for n in team}
            last = {}
            for n in team:
                if timed_out():
                    log(event)
                    return finish("deadline")
                row = event["agents"][n]
                choice = choices.get(n)
                if not choice:
                    outcome = {"ok": False, "message": row["rejection"]}
                else:
                    if choice.memory is not None:
                        if getattr(policy, "incremental_memory", False):
                            private[n].update(choice.memory)
                            if len(team) == 1:
                                private[n].pop("role_agreement", None)
                        else:
                            private[n] = choice.memory
                    if choice.message:
                        result["messages"] += 1
                        recipient = (
                            choice.action.get("entity_name")
                            if choice.action["type"] == "talk"
                            else None
                        )
                        for peer in team:
                            if peer != n and recipient in (None, peer):
                                new_messages[peer].append({"from": n, "text": choice.message})
                    action = choice.action
                    if "target_page" in action or "target_offset" in action:
                        pages[n] = action.get("target_page", pages[n])
                        offsets[n] = action.get("target_offset", 0)
                    outcome = world.act(n, action)
                    result["dispatched"] += 1
                row["result"] = outcome
                last[n] = {"action": row["action"], "result": outcome}
            messages = new_messages
            result["rounds"] = number
            event["complete"] = True
            event["elapsed_seconds"] = round(clock() - start, 6)
            log(event)
            if budget.rounds is None:
                if any(c.action["type"] == "submit" for c in choices.values()):
                    return finish("submitted")
                if timed_out():
                    return finish("deadline")
                if world.may_be_complete():
                    scores = checker.score(world.read())
                    if scores["block_hit_rate"] == scores["view_hit_rate"] == 1:
                        return finish("success")
    return finish("round_limit")
