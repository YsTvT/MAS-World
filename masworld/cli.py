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
from .campaign import VISIBLE, CampaignChat
from .codec import canonical, fingerprint
from .data import FILES, fetch, load_task, verify
from .grid import Grid
from .minecraft import Minecraft
from .paper import reproduce
from .policies import Chat, DemoPolicy, JointChat
from .reference import PAPER_MODELS, treatment
from .resources import NON_VANILLA, inventory_slots, stages
from .runner import Budget, matched_budget, observation_record, run
from .scoring import Checker
from .summary import summarize_construction
from .tasks import NAMES, world_from_records
from .tokenizer import resources as tokenizer_resources


def positive(value):
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("Must be positive")
    return n


def runtime_options(p):
    p.add_argument("--server-jar", type=Path, default=os.getenv("MASWORLD_SERVER_JAR"))
    p.add_argument("--java", default="java")
    p.add_argument(
        "--snapshot",
        type=Path,
        default=os.getenv("MASWORLD_SNAPSHOT"),
        help="Use an existing verified experiment world as a read-only template",
    )
    p.add_argument(
        "--accept-eula", action="store_true", help="I agree to https://www.minecraft.net/eula"
    )


def parser():
    root = argparse.ArgumentParser(prog="masworld", description="MAS-World construction benchmark")
    root.add_argument("--version", action="version", version=__version__)
    sub = root.add_subparsers(dest="cmd", required=True)

    data = sub.add_parser("data", help="Download or check the pinned Hugging Face data")
    data.add_argument("op", choices=["fetch", "verify"])
    data.add_argument("--split", choices=[*FILES, "all"], default="all")
    data.add_argument("--dir", type=Path, default=Path("data"))

    default_tokens = os.getenv("MASWORLD_TOKENIZER", "data/qwen-tokenizer")
    tok = sub.add_parser(
        "tokenizer", help="Download or check three pinned tokenizer files for paper budgets"
    )
    tok.add_argument("op", choices=["fetch", "verify"])
    tok.add_argument("--dir", type=Path, default=default_tokens)

    show = sub.add_parser("inspect", help="Inspect an evaluation task and its world bounds")
    show.add_argument("task")
    show.add_argument("--data", type=Path, default=Path("data"))
    show.add_argument("--page", type=int)

    report = sub.add_parser(
        "reproduce", help="Recompute paper summaries from archived scores offline"
    )
    report.add_argument("--table", choices=("all", "main", "scaling"), default="all")
    report.add_argument(
        "--registry-only", action="store_true", help="Sensitivity check on 55 tasks"
    )
    report.add_argument(
        "--data", type=Path, help="Also validate the pinned test split and all rosters"
    )
    budget_names = ("wall2h", "wall6h", "matched")
    for name, help_text in (
        ("plan", "Print the starting positions and budget without starting a server"),
        ("check-env", "Start a local server and verify the initial state without a model"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--task", required=True)
        cmd.add_argument("--data", type=Path, default=Path("data"))
        cmd.add_argument("--agents", type=int, choices=(1, 2, 4, 8), required=True)
        cmd.add_argument("--model", choices=PAPER_MODELS)
        cmd.add_argument("--paper-budget", choices=budget_names)
        if name == "check-env":
            runtime_options(cmd)
            cmd.add_argument(
                "--save-start",
                type=Path,
                help="Write the initial observed volume to a new JSON file",
            )
            cmd.add_argument(
                "--compare-start",
                type=Path,
                help="Compare the observed volume to a saved initial_world.json for the same goal",
            )

    for mode, description in [
        ("sas", "One builder without messages"),
        ("mas", "Independent or jointly controlled builders in one world"),
    ]:
        p = sub.add_parser(mode, help=description, description=description)
        if mode == "mas":
            p.add_argument("--agents", type=int, choices=(2, 4, 8), default=2)
            p.add_argument(
                "--joint",
                action="store_true",
                help="One shared model call per round, for two builders only",
            )
            p.add_argument(
                "--no-messages",
                action="store_true",
                help="Disable communication, keep multiple policies",
            )
        else:
            p.set_defaults(agents=1, no_messages=True, joint=False)
        p.add_argument("--task", default="demo", help="demo or evaluation task ID (398–468)")
        p.add_argument("--data", type=Path, default=Path("data"))
        p.add_argument(
            "--world",
            choices=("grid", "minecraft"),
            help="Defaults to grid for demo, minecraft for test tasks",
        )
        runtime_options(p)
        p.add_argument("--model", help="Explicit chat model ID. Omit only for the scripted demo")
        p.add_argument(
            "--base-url",
            default=os.getenv("MASWORLD_BASE_URL"),
            help="Chat API base URL, usually ending in /v1",
        )
        p.add_argument("--max-tokens", type=positive, default=VISIBLE)
        p.add_argument(
            "--tokenizer",
            type=Path,
            default=default_tokens,
            help="Verified tokenizer directory for --paper-budget",
        )
        p.add_argument(
            "--transport",
            choices=("standard", "bailian"),
            default="standard",
            help="bailian uses the archived streaming options for paper budgets",
        )
        p.add_argument(
            "--request-timeout", type=float, default=600, help="Per-call network timeout in seconds"
        )
        p.add_argument(
            "--max-calls", type=positive, help="Cap logical model requests across the team"
        )
        budget = p.add_mutually_exclusive_group()
        budget.add_argument(
            "--paper-budget",
            choices=budget_names,
            help="Use an archived budget and staging for the selected model and task",
        )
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
    if "terminal_sha256" in report and fingerprint(final["blocks"]) != report["terminal_sha256"]:
        raise ValueError("Recorded cells disagree with the terminal fingerprint")
    output = {"verified": True, "checks": checks}
    if "initial_checks" in report:
        initial = json.loads((folder / "initial_world.json").read_text(encoding="utf-8"))
        if (
            initial["goal_sha256"] != task.signature
            or (
                "initial_sha256" in report
                and (
                    report["initial_sha256"] != initial.get("blocks_sha256")
                    or report["initial_sha256"] != fingerprint(initial["blocks"])
                )
            )
            or Checker(task).score(world_from_records(initial["blocks"]))
            != report["initial_checks"]
        ):
            raise ValueError("Recorded scores disagree with the initial world")
        output["initial_verified"] = True
    return output


def summarize(folders, expected):
    rows = [_report(p) for p in folders]
    conditions = {
        (
            r["world"],
            r["controller"],
            r.get("transport", "standard"),
            r.get("environment", {}).get("world_source"),
            (r.get("paper_budget") or {}).get("condition"),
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
        controller=rows[0]["controller"],
        transport=rows[0].get("transport", "standard"),
        budget_regime=rows[0]["regime"],
    )
    return stats


def plan_reference(args, task):
    if not args.paper_budget:
        return None
    if not args.model or task.task_id == "demo":
        raise ValueError(
            "The paper budget needs an evaluation task and an exact reference model ID"
        )
    return treatment(args.model, task, args.agents, args.paper_budget)


def resolve_budget(args, task, model, kind, max_tokens):
    if args.joint and (args.agents != 2 or args.paper_budget or args.match or not args.model):
        raise ValueError("Joint control requires a model, two builders and a standalone budget")
    if args.transport != "standard" and not args.paper_budget:
        raise ValueError("The bailian transport requires --paper-budget")
    reference = plan_reference(args, task)
    if reference:
        if kind != "minecraft" or (args.agents > 1 and args.no_messages):
            raise ValueError(
                "Paper budgets require Minecraft with the original communication setting"
            )
        if max_tokens != VISIBLE:
            raise ValueError("Paper budgets require the original visible output limit of 2048")
        if args.max_calls is not None:
            raise ValueError("A separate call cap can truncate a paper budget")
        budget = Budget(
            reference["seconds"],
            reference["rounds"],
            None,
            args.request_timeout,
            {"source": "archived_match2", "seconds": 21600} if reference["rounds"] else None,
        )
    elif args.match is not None:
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
            world_source=("snapshot" if args.snapshot else "seed")
            if kind == "minecraft" and task.task_id != "demo"
            else None,
        )
    else:
        seconds = args.seconds
        if args.rounds is None and seconds is None:
            seconds = 7200
        budget = Budget(seconds, args.rounds, args.max_calls, args.request_timeout)
    if (
        args.max_calls is not None
        and (budget.rounds or 1) * (1 if args.joint else args.agents) > args.max_calls
    ):
        raise ValueError(f"The call cap is too small for task {task.task_id}")
    return budget


def execute(args):
    task = load_task(args.data, args.task)
    team = NAMES[: args.agents]
    policy: Chat | DemoPolicy
    world: Grid | Minecraft
    kind = args.world or ("grid" if args.task == "demo" else "minecraft")
    if not args.model and args.task != "demo":
        raise ValueError("Evaluation tasks require --model and a chat API base URL")
    if args.model and not args.base_url:
        raise ValueError("An explicit --base-url or MASWORLD_BASE_URL is required")
    budget = resolve_budget(
        args, task, args.model or DemoPolicy.name, kind, args.max_tokens if args.model else None
    )
    reference = plan_reference(args, task)
    if reference:
        policy = CampaignChat(
            args.model, args.base_url, reference["condition"], args.tokenizer, args.transport
        )
    elif args.model:
        policy = (JointChat if args.joint else Chat)(args.model, args.base_url, args.max_tokens)
    else:
        policy = DemoPolicy()
    if kind == "minecraft":
        if args.server_jar is None:
            raise ValueError("Provide --server-jar or MASWORLD_SERVER_JAR")
        world = Minecraft(
            task,
            team,
            jar=args.server_jar,
            accepted=args.accept_eula,
            java=args.java,
            snapshot=args.snapshot,
            reference=reference,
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


def load_start(task, path):
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("goal_sha256") != task.signature:
        raise ValueError("Starting snapshot belongs to a different goal")
    if "blocks_sha256" not in record or record["blocks_sha256"] != fingerprint(record["blocks"]):
        raise ValueError("Invalid starting snapshot fingerprint")
    return world_from_records(record["blocks"])


def compare_start(prior, current):
    changes: Counter[str] = Counter()
    for p in prior.keys() | current.keys():
        if prior.get(p) != current.get(p):
            old, now = (w.get(p, ("air", "A")) for w in (prior, current))
            changes[f"{old[0]}/{old[1]} -> {now[0]}/{now[1]}"] += 1
    return {
        "identical": not changes,
        "changed_cells": sum(changes.values()),
        "transitions": dict(sorted(changes.items())),
    }


def check_environment(args):
    task = load_task(args.data, args.task)
    ref = plan_reference(args, task)
    if args.model and not ref:
        raise ValueError("Specify --paper-budget along with --model")
    team = NAMES[: args.agents]
    plan = {
        **task.describe(),
        "builders": len(team),
        "paper_budget": ref,
        "staging": stages(task, len(team), ref),
        "verified_slots": sum(len(r["slots"]) for r in inventory_slots(task, len(team))),
    }
    if args.cmd == "plan":
        return plan
    prior = load_start(task, args.compare_start) if args.compare_start else None
    if args.save_start and args.save_start.exists():
        raise ValueError("Choose a new path for --save-start")
    if args.server_jar is None:
        raise ValueError("Provide --server-jar or MASWORLD_SERVER_JAR")
    with Minecraft(
        task,
        team,
        jar=args.server_jar,
        accepted=args.accept_eula,
        java=args.java,
        snapshot=args.snapshot,
        reference=ref,
    ) as world:
        initial = observation_record(task, world)
        if args.save_start:
            with args.save_start.open("x", encoding="utf-8") as f:
                f.write(canonical(initial) + "\n")
        if prior is not None:
            plan["start_comparison"] = compare_start(prior, world.initial)
        plan.update(
            initial_sha256=initial["blocks_sha256"],
            environment=world.receipt,
            initial_checks=Checker(task).score(world.initial),
            unavailable_blocks=world.resources["unavailable"],
        )
    return plan


def dispatch(args):
    if args.cmd == "tokenizer":
        return tokenizer_resources(args.dir, fetch=args.op == "fetch")
    if args.cmd == "reproduce":
        return reproduce(args.table, registry_only=args.registry_only, data=args.data)
    if args.cmd in ("plan", "check-env"):
        return check_environment(args)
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
