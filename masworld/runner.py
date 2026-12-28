"""One sensor barrier per round, concurrent independent decisions, ordered actions."""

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
from .actions import Decision, parse
from .codec import canonical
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
) -> Budget:
    """Reproduce completed team rounds, retaining the reference condition for aggregation."""
    report = json.loads((path / "result.json" if path.is_dir() else path).read_text())
    for key, expected in {
        "evaluation_status": "evaluated",
        "goal_sha256": task.signature,
        "seed": task.seed,
        "task_id": task.task_id,
        "builders": 2,
        "version": __version__,
        "communication": communication,
        "max_tokens": max_tokens,
        "data_revision": REVISION if task.task_id != "demo" else None,
        "model": model,
        "world": world,
    }.items():
        if report.get(key) != expected:
            raise ValueError(f"Reference mismatch: {key}")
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
    communication = bool(communication and len(team) > 1)
    if budget.max_calls is not None and budget.max_calls < len(team):
        raise ValueError("Call limit must cover at least one whole team round")
    if (
        budget.rounds is not None
        and budget.max_calls is not None
        and budget.max_calls < len(team) * budget.rounds
    ):
        raise ValueError("A fixed round budget requires enough calls to complete every round")
    checker = Checker(task)
    result = {
        **task.describe(),
        "episode_id": str(task.task_id),
        "version": __version__,
        "data_revision": REVISION if task.task_id != "demo" else None,
        "world": world.kind,
        "builders": len(team),
        "communication": communication,
        "controller": "sas" if len(team) == 1 else "mas",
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
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    target = folder / "result.json"
    write_json(target, result)
    try:
        with world, (folder / "trace.jsonl").open("x", encoding="utf-8") as trace:
            result["unavailable_blocks"] = world.resources.get("unavailable", {})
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
            write_json(
                folder / "world.json", {"goal_sha256": task.signature, "blocks": records(final)}
            )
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

    with ThreadPoolExecutor(max_workers=len(team)) as pool:
        for number in range(1, limit + 1):
            if timed_out():
                return finish("deadline")
            if budget.max_calls is not None and result["calls"] + len(team) > budget.max_calls:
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
                        "blueprint": {
                            "page": pages[n],
                            "count": len(task.pages),
                            "groups": task.pages[pages[n]],
                        },
                    }
                )
                for n in team
            }
            remaining = time_left()
            if remaining == 0:
                return finish("deadline")
            timeout = budget.timeout if remaining is None else min(budget.timeout, remaining)
            pending = {n: pool.submit(decide, states[n], timeout) for n in team}
            result["calls"] += len(team)
            event: dict = {"round": number, "agents": {}, "complete": False}
            choices: dict[str, Decision] = {}
            for n in team:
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
                row = {
                    "page": pages[n],
                    "inbox": messages[n],
                    "call_seconds": elapsed,
                    "usage": reply.tokens,
                }
                if trace_prompts:
                    row.update(
                        input=prompt(states[n]),
                        completion=reply.text.encode("utf-8", "replace").decode(),
                    )
                try:
                    parsed = parse(reply.text, n, team, len(task.pages), communication)
                except ValueError as error:
                    result["invalid_actions"] += 1
                    row.update(action=None, rejection=str(error))
                else:
                    choices[n] = parsed
                    row.update(action=parsed.action, message=parsed.message)
                event["agents"][n] = row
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
                    if "target_page" in action:
                        pages[n] = action["target_page"]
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
