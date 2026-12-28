"""Reconstruct only target cells that are frontmost in at least one view."""

import argparse
from pathlib import Path
from statistics import mean

from masworld.data import table
from masworld.scoring import Checker
from masworld.tasks import Task


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    args = p.parse_args()
    scores = []
    for row in table(args.data, "test").to_pylist():
        task = Task.from_row(row)
        checker = Checker(task)
        shell = {
            pos: task.targets[pos] for rays in checker.visible.values() for pos in rays.values()
        }
        scores.append(checker.score(shell))
        if task.task_id == 426:
            print(f"Task 426: {len(shell):,} of {len(task.targets):,} target blocks")
    print(f"Macro BHR: {mean(s['block_hit_rate'] for s in scores):.2%}")
    print(f"Macro VHR: {mean(s['view_hit_rate'] for s in scores):.2%}")


if __name__ == "__main__":
    main()
