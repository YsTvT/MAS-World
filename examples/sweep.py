"""Run a task range sequentially with a fresh server and directory per blueprint.

Use --execute to perform the printed plan. All arguments after -- go to
masworld sas or masworld mas. A completed run is reused only after checking
its task, model, world, controller, budget and terminal snapshot.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from masworld import __version__
from masworld.cli import execute, parser, plan_reference, rescore, resolve_budget, summarize
from masworld.data import REVISION, load_task


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--first", type=int, default=398)
    p.add_argument("--last", type=int, default=468)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--references", type=Path, help="Directory of two-builder task subdirectories")
    p.add_argument("--execute", action="store_true")
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args(argv)
    words = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not 398 <= args.first <= args.last <= 468:
        p.error("Choose an inclusive task range in 398–468")
    if words[:1] not in (["sas"], ["mas"]):
        p.error("After --, supply sas or mas followed by the model and runtime options")
    opts = parser().parse_args(words)
    if opts.task != "demo" or opts.out or opts.match or not opts.model:
        p.error("Specify --model. Use the range, --root and --references to select tasks and paths")
    if args.references and (
        opts.agents not in (4, 8)
        or opts.seconds is not None
        or opts.rounds is not None
        or opts.paper_budget is not None
    ):
        p.error("Use --references only with 4/8 builders and no other task budget")
    kind = opts.world or "minecraft"
    folders = []
    todo = []
    # Preflight every reference before any call can incur cost.
    for i in range(args.first, args.last + 1):
        task = load_task(opts.data, i)
        folder = args.root / str(i)
        ref = args.references / str(i) if args.references else None
        opts.match = ref
        budget = resolve_budget(opts, task, opts.model, kind, opts.max_tokens)
        folders.append(folder)
        if folder.exists():
            prior = json.loads((folder / "result.json").read_text())
            checks = {
                "goal_sha256": task.signature,
                "version": __version__,
                "data_revision": REVISION,
                "task_id": i,
                "episode_id": str(i),
                "world": kind,
                "builders": opts.agents,
                "communication": not opts.no_messages and not opts.joint,
                "controller": "joint" if opts.joint else opts.cmd,
                "transport": opts.transport,
                "model": opts.model,
                "max_tokens": opts.max_tokens,
                "budget": vars(budget),
                "paper_budget": plan_reference(opts, task),
                "regime": budget.regime,
            }
            if kind == "minecraft" and prior.get("environment", {}).get("world_source") != (
                "snapshot" if opts.snapshot else "seed"
            ):
                raise ValueError(f"Existing world differs at {folder}. Use a new --root")
            if any(prior.get(k) != v for k, v in checks.items()):
                raise ValueError(f"Existing condition differs at {folder}. Use a new --root")
            rescore(folder, opts.data)
            print(f"{i}: verified existing episode", file=sys.stderr)
            continue
        todo.append((i, folder, ref))
    print(
        f"{len(todo)} new / {len(folders)} tasks, {opts.agents} builder(s), {kind}, model {opts.model}",
        file=sys.stderr,
    )
    if not args.execute:
        print("Plan only. Add --execute before -- to run.", file=sys.stderr)
        return 0
    for i, folder, ref in todo:
        opts.task, opts.out, opts.match = str(i), folder, ref
        execute(opts)
    print(json.dumps(summarize(folders, len(folders)), indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        raise SystemExit(str(exc)) from None
