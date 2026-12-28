import json
import os
import subprocess
from collections import Counter
from pathlib import Path
from statistics import mean

import pytest

from masworld.codec import PublicGoalError, decode_blocks, encode_blocks
from masworld.data import FILES, fetch, load_task, table, verify
from masworld.resources import NON_VANILLA, supplies
from masworld.scoring import Checker
from masworld.tasks import NAMES, Task, records


def test_identical_cells_are_not_deduplicated_by_codec():
    rows = [{"name": "stone", "position": [i, 5, 7], "facing": "A"} for i in range(-6, 10)]
    assert "x_runs" in encode_blocks(rows)[0]
    assert decode_blocks(encode_blocks(rows)) == rows
    assert len(decode_blocks(encode_blocks(rows + rows))) == 32
    with pytest.raises(PublicGoalError):
        decode_blocks([{"material": "dirt", "facing": "A", "x_runs": [[2, 3, 4, 1000000000]]}])


def test_data_hash_failure_does_not_replace_user_file(tmp_path):
    f = tmp_path / "rl.parquet"
    f.write_bytes(b"other data")
    with pytest.raises(ValueError, match="Checksum"):
        fetch(tmp_path, "rl")
    assert f.read_bytes() == b"other data"
    with pytest.raises(ValueError):
        load_task(tmp_path, 0)


def test_task_translation_and_input_contract():
    source = {
        "task_id": 400,
        "seed": 1044,
        "world_offset": [10, 5, 1],
        "goal": "example",
        "scored_blocks": 1,
        "round_limit": 32,
        "blueprint": {
            "size": [1, 0, 0],
            "blocks": [
                {"position": [1, 0, 1], "name": "water", "facing": "A"},
                {"position": [2, 0, 1], "name": "oak_log", "facing": "y"},
            ],
        },
    }
    t = Task.from_row(source)
    assert t.targets == {(12, 5, 2): ("oak_log", "y")}
    assert t.low == (11, 5, 2) and t.high == (12, 5, 2)
    assert decode_blocks(t.pages[0]) == records(t.targets)
    assert source["blueprint"]["blocks"][1]["position"] == [2, 0, 1]
    with pytest.raises(ValueError, match="count"):
        Task.from_row({**source, "scored_blocks": 2})
    with pytest.raises(ValueError):
        Task.from_row({**source, "world_offset": [0, True, 5]})


@pytest.fixture(scope="module")
def folder():
    if not os.getenv("MASWORLD_DATA"):
        pytest.skip("Set MASWORLD_DATA to the pinned Parquet directory for corpus checks")
    return Path(os.environ["MASWORLD_DATA"])


@pytest.mark.data
def test_release_fingerprints_and_splits(folder):
    checked = verify(folder, FILES)
    assert checked["test"]["scored_blocks"] == 334350
    vanilla = checked["test"]["vanilla_1_19_2"]
    assert (vanilla["tasks_with_missing_names"], vanilla["affected_cells"]) == (16, 3454)
    assert vanilla["affected_cells_per_task"][399] == 499
    assert checked["sft"]["split"] == {"train": 2586, "validation": 954}
    assert checked["rl"]["rows"] == 120


@pytest.mark.data
def test_publication_visible_shell_and_registry(folder):
    rates = []
    flagged = []
    for row in table(folder, "test").to_pylist():
        t = Task.from_row(row)
        checker = Checker(t)
        visible = {
            cell: t.targets[cell] for view in checker.visible.values() for cell in view.values()
        }
        if t.task_id == 426:
            assert (len(visible), len(t.targets), t.round_limit) == (1693, 2795, 2880)
        measures = checker.score(visible)
        assert measures["view_hit_rate"] == 1
        rates.append(measures["block_hit_rate"])
        flagged.append(sum(n in NON_VANILLA for n, _ in t.targets.values()))
    assert len(rates) == 71 and mean(rates) * 100 == pytest.approx(44.95534731354825)
    assert (sum(flagged), sum(bool(n) for n in flagged)) == (3454, 16)


@pytest.mark.data
def test_live_registry_and_finite_resource_totals(folder):
    bridge = Path(__file__).parents[1] / "masworld" / "bridge"
    if not (bridge / "node_modules/minecraft-data").exists():
        pytest.skip("Run npm ci in masworld/bridge to check the native registry")
    js = """const d=require('minecraft-data')('1.19.2');
    console.log(JSON.stringify([Object.keys(d.blocksByName),
      Object.fromEntries(d.itemsArray.map(i=>[i.name,i.stackSize]))]))"""
    blocks, sizes = json.loads(subprocess.check_output(["node", "-e", js], cwd=bridge))
    unknown = set()
    for row in table(folder, "test").to_pylist():
        t = Task.from_row(row)
        unknown.update({name for name, _ in t.targets.values()} - set(blocks))
        base = supplies(t, NAMES[:2], sizes)
        assert supplies(t, NAMES[:1], sizes)["inventories"]["Alice"] == base["inventories"]["Alice"]
        before = sum((Counter(b) for b in base["inventories"].values()), Counter())
        for n in (4, 8):
            plan = supplies(t, NAMES[:n], sizes)
            assert plan["chests"] == base["chests"]
            assert sum((Counter(b) for b in plan["inventories"].values()), Counter()) == before
            assert all(1 <= qty <= sizes[item] for c in plan["chests"] for item, qty in c["stacks"])
            assert all(c["position"][0] > t.high[0] for c in plan["chests"])
    assert unknown == NON_VANILLA
