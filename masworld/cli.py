"""Command line for data checks, SAS/MAS runs and reproducible terminal scoring."""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from collections import Counter
from pathlib import Path
from statistics import mean

from . import __version__
from .data import FILES, fetch, load_task, verify
from .grid import Grid
from .minecraft import Minecraft
from .policies import Chat, DemoPolicy
from .resources import NON_VANILLA
from .runner import Budget, matched_budget, run
from .scoring import Checker
from .summary import summarize_construction
from .tasks import NAMES, world_from_records


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("Must be positive")
    return n


def parser():
    root = argparse.ArgumentParser(prog="masworld", description="MAS-World construction benchmark")
    root.add_argument("--version", action="version", version=__version__)
    sub = root.add_subparsers(dest="cmd", required=True)

    data = sub.add_parser("data", help="Download or check the pinned Hugging Face data")
    data.add_argument("op", choices=["fetch", "verify"])
    data.add_argument("--split", choices=[*FILES, "all"], default="all")
    data.add_argument("--dir", type=Path, default=Path("data"))

    show = sub.add_parser("inspect", help="Inspect an evaluation task and its world bounds")
    show.add_argument("task")
    show.add_argument("--data", type=Path, default=Path("data"))
    show.add_argument("--page", type=int)

    for mode, description in [
        ("sas", "One builder without messages"),
        ("mas", "Independent builders in one world"),
    ]:
        p = sub.add_parser(mode, help=description, description=description)
        if mode == "mas":
            p.add_argument("--agents", type=int, choices=(2, 4, 8), default=2)
            p.add_argument(
                "--no-messages",
                action="store_true",
                help="Disable communication, keep multiple policies",
            )
        else:
            p.set_defaults(agents=1, no_messages=True)
        p.add_argument("--task", default="demo", help="demo or evaluation task ID (398–468)")
        p.add_argument("--data", type=Path, default=Path("data"))
        p.add_argument(
            "--world",
            choices=("grid", "minecraft"),
            help="Defaults to grid for demo, minecraft for test tasks",
        )
        p.add_argument("--server-jar", type=Path, default=os.getenv("MASWORLD_SERVER_JAR"))
        p.add_argument("--java", default="java")
        p.add_argument(
            "--accept-eula", action="store_true", help="I agree to https://www.minecraft.net/eula"
        )
        p.add_argument("--model", help="Explicit chat model ID. Omit only for the scripted demo")
        p.add_argument(
            "--base-url",
            default=os.getenv("MASWORLD_BASE_URL"),
            help="Chat API base URL, usually ending in /v1",
        )
        p.add_argument("--max-tokens", type=positive, default=2048)
        p.add_argument(
            "--request-timeout", type=float, default=600, help="Per-call network timeout in seconds"
        )
        p.add_argument(
            "--max-calls", type=positive, help="Cap logical model requests across the team"
        )
        budget = p.add_mutually_exclusive_group()
        budget.add_argument("--seconds", type=float, help="Wall budget after setup, default 7200")
        budget.add_argument("--rounds", type=positive, help="Exact team rounds, no task deadline")
        budget.add_argument(
            "--match",
            type=Path,
            help="Use the completed rounds of a matching two-builder timed run",
        )
        p.add_argument(
            "--out", type=Path, help="New directory for this run (existing paths are protected)"
        )
        p.add_argument(
            "--trace-prompts",
            action="store_true",
            help="Locally retain chat prompts and raw completions",
        )

    score = sub.add_parser("rescore", help="Recompute BHR/VHR from a terminal snapshot")
    score.add_argument("run", type=Path)
    score.add_argument("--data", type=Path, default=Path("data"))
    summary = sub.add_parser(
        "summarize", help="Macro-average one condition, one episode per blueprint"
    )
    summary.add_argument("runs", type=Path, nargs="+")
    summary.add_argument(
        "--expected", type=positive, help="Planned task count, e.g. 71 for a benchmark sweep"
    )
    return root


def _report(folder):
    return json.loads(
        (folder / "result.json" if folder.is_dir() else folder).read_text(encoding="utf-8")
    )


def rescore(folder, data):
    report = _report(folder)
    if report["evaluation_status"] != "evaluated":
        raise ValueError("Unassessed episode has no terminal score")
    task = load_task(data, report["task_id"])
    final = json.loads((folder / "world.json").read_text(encoding="utf-8"))
    if not task.signature == report["goal_sha256"] == final["goal_sha256"]:
        raise ValueError("Goal fingerprint mismatch")
    checks = Checker(task).score(world_from_records(final["blocks"]))
    if checks != report["checks"]:
        raise ValueError("Recorded scores disagree with the terminal world")
    return {"verified": True, "checks": checks}


def summarize(folders, expected):
    rows = [_report(p) for p in folders]
    conditions = {
        (
            r["world"],
            r["model"],
            r["builders"],
            r["communication"],
            r["version"],
            r["max_tokens"],
            r["regime"],
            r["budget"]["seconds"],
            r["budget"]["rounds"] if r["regime"] == "fixed" else None,
            r["budget"]["max_calls"],
            r["budget"]["timeout"],
            json.dumps(r["budget"]["reference"], sort_keys=True),
            r["task_id"] == "demo",
            r["data_revision"],
        )
        for r in rows
    }
    if len(conditions) != 1:
        raise ValueError("Select one model, world, roster, communication setting and budget regime")
    if any(str(r["task_id"]) != r["episode_id"] for r in rows):
        raise ValueError("Invalid episode ID")
    stats = summarize_construction(
        rows, expected_episodes=expected if expected is not None else len(rows)
    )
    complete = [r for r in rows if r["evaluation_status"] == "evaluated"]
    stats.update(
        mean_rounds=mean(r["rounds"] for r in complete) if complete else None,
        model=rows[0]["model"],
        world=rows[0]["world"],
        builders=rows[0]["builders"],
        communication=rows[0]["communication"],
        budget_regime=rows[0]["regime"],
    )
    return stats


def resolve_budget(args, task, model, kind, max_tokens):
    if args.match is not None:
        if args.agents not in (4, 8):
            raise ValueError("--match expects a team of 4 or 8")
        budget = matched_budget(
            args.match,
            task,
            model,
            kind,
            communication=not args.no_messages,
            max_tokens=max_tokens,
            max_calls=args.max_calls,
            timeout=args.request_timeout,
        )
    else:
        seconds = args.seconds
        if args.rounds is None and seconds is None:
            seconds = 7200
        budget = Budget(seconds, args.rounds, args.max_calls, args.request_timeout)
    if args.max_calls is not None and (budget.rounds or 1) * args.agents > args.max_calls:
        raise ValueError(f"The call cap is too small for task {task.task_id}")
    return budget


def execute(args):
    task = load_task(args.data, args.task)
    team = NAMES[: args.agents]
    policy: Chat | DemoPolicy
    world: Grid | Minecraft
    kind = args.world or ("grid" if args.task == "demo" else "minecraft")
    if args.model:
        if not args.base_url:
            raise ValueError("An explicit --base-url or MASWORLD_BASE_URL is required")
        policy = Chat(args.model, args.base_url, args.max_tokens)
    else:
        if args.task != "demo":
            raise ValueError("Evaluation tasks require --model and a chat API base URL")
        policy = DemoPolicy()
    budget = resolve_budget(args, task, policy.name, kind, getattr(policy, "max_tokens", None))
    if kind == "minecraft":
        if args.server_jar is None:
            raise ValueError("Provide --server-jar or MASWORLD_SERVER_JAR")
        world = Minecraft(
            task, team, jar=args.server_jar, accepted=args.accept_eula, java=args.java
        )
    else:
        world = Grid(task, team)
    folder = (
        args.out
        or Path("runs") / f"{args.cmd}-{args.agents}-{task.task_id}-{uuid.uuid4().hex[:10]}"
    )
    print(f"Run directory: {folder}", file=sys.stderr, flush=True)
    missing = Counter(n for n, _ in task.targets.values() if n in NON_VANILLA)
    if kind == "minecraft" and missing:
        print(
            f"Warning: {sum(missing.values())} target cells use names absent in vanilla 1.19.2. "
            "These remain in the score denominator.",
            file=sys.stderr,
        )
    return run(
        task,
        world,
        policy,
        budget,
        folder,
        communication=not args.no_messages,
        trace_prompts=args.trace_prompts,
    )


def dispatch(args):
    if args.cmd == "data":
        names = list(FILES) if args.split == "all" else [args.split]
        if args.op == "fetch":
            for name in names:
                fetch(args.dir, name)
        return verify(args.dir, names)
    if args.cmd == "inspect":
        task = load_task(args.data, args.task)
        report = task.describe()
        report["absent_in_vanilla"] = Counter(
            n for n, _ in task.targets.values() if n in NON_VANILLA
        )
        if args.page is not None:
            if not 0 <= args.page < len(task.pages):
                raise ValueError("Page index out of range")
            report["page"] = task.pages[args.page]
        return report
    if args.cmd == "rescore":
        return rescore(args.run, args.data)
    if args.cmd == "summarize":
        return summarize(args.runs, args.expected)
    return execute(args)


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = dispatch(args)
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as e:
        print(f"masworld: {e}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0
