"""Read an SFT input/target and its corresponding RL task, without mixing splits."""

import argparse
import json
from pathlib import Path

from masworld.data import table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    args = p.parse_args()
    train = table(args.data, "sft", filters=[("split", "=", "train")])
    valid = table(args.data, "sft", filters=[("split", "=", "validation")])
    rl = {sample["task_id"]: sample for sample in table(args.data, "rl").to_pylist()}
    row = train.slice(0, 1).to_pylist()[0]
    messages = row["messages"]
    task = rl[row["task_id"]]
    print(f"{len(train):,} training, {len(valid)} validation examples, {len(rl)} RL tasks")
    print("Input messages:", len(messages[:-1]), "Loss weight:", row["loss_weight"])
    print("Teacher joint action:", json.loads(messages[-1]["content"]))
    print("Training task:", task["name"], "Blocks:", task["num_blocks"])


if __name__ == "__main__":
    main()
