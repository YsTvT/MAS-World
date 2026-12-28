"""Opt in to disposable local servers. No live provider or remote credential is used."""

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from masworld.cli import main, rescore
from masworld.data import load_task

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.getenv("MASWORLD_LIVE") != "1" or os.getenv("MASWORLD_EULA") != "accepted",
        reason="Live tests need explicit opt-in and agreement to the Minecraft EULA",
    ),
]


@pytest.mark.parametrize("players", [1, 2, 4, 8])
def test_real_demo(players, tmp_path):
    folder = tmp_path / "episode"
    args = ["sas"] if players == 1 else ["mas", "--agents", str(players)]
    assert (
        main(
            [
                *args,
                "--world",
                "minecraft",
                "--accept-eula",
                "--rounds",
                str(8 // players),
                "--out",
                str(folder),
            ]
        )
        == 0
    )
    result = json.loads((folder / "result.json").read_text())
    assert result["success"] and result["calls"] == 8
    assert result["rounds"] == 8 // players
    assert rescore(folder, tmp_path)["checks"]["matched_blocks"] == 8


# Use one roster per task for a bounded release check, without any external API.
SPAWN_CASES = [(398, 1), (399, 2), (426, 4), (468, 8)]
if os.getenv("MASWORLD_ALL_TASKS") == "1":
    selected = dict(SPAWN_CASES)
    SPAWN_CASES = [(i, selected.get(i, (1, 2, 4, 8)[(i - 398) % 4])) for i in range(398, 469)]


@pytest.mark.data
@pytest.mark.skipif(
    not os.getenv("MASWORLD_DATA"), reason="Set MASWORLD_DATA to checked parquet directory"
)
@pytest.mark.parametrize(("task_id", "players"), SPAWN_CASES)
def test_real_spawn_and_chat(task_id, players, tmp_path, monkeypatch):
    # End-to-end transport test. This stub never makes a claim about a model score.
    data = Path(os.environ["MASWORLD_DATA"])
    task = load_task(data, task_id)
    seen = []
    monkeypatch.delenv("MASWORLD_LOCAL_KEY", raising=False)

    class Stub(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state = json.loads(body["messages"][-1]["content"])
            assert self.path == "/v1/chat/completions"
            assert self.headers.get("Authorization") is None
            assert state["goal"] == task.goal and state["task_id"] == task_id
            assert len(state["observations"]) == players
            assert state["observations"][state["self"]]["inventory"]
            assert len(state["blueprint"]["groups"]) > 0
            seen.append(state["self"])
            answer = {"type": "observe"}
            if players > 1:
                answer["_message"] = "Check inventory."
            reply = json.dumps(
                {
                    "choices": [{"message": {"content": json.dumps(answer)}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    folder = tmp_path / "episode"
    args = ["sas"] if players == 1 else ["mas", "--agents", str(players)]
    with ThreadingHTTPServer(("127.0.0.1", 0), Stub) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            status = main(
                [
                    *args,
                    "--world",
                    "minecraft",
                    "--accept-eula",
                    "--rounds",
                    "1",
                    "--out",
                    str(folder),
                    "--model",
                    "local-stub",
                    "--task",
                    str(task_id),
                    "--data",
                    str(data),
                    "--base-url",
                    f"http://127.0.0.1:{server.server_port}/v1",
                ]
            )
        finally:
            server.shutdown()
            thread.join()
    assert status == 0 and len(set(seen)) == players
    r = json.loads((folder / "result.json").read_text())
    assert r["rounds"] == 1 and r["tokens"]["prompt_tokens"] == 20 * players
    assert r["checks"]["scored_blocks"] == len(task.targets)
    assert r["evaluation_status"] == "evaluated"
    from collections import Counter

    from masworld.resources import NON_VANILLA

    assert r["unavailable_blocks"] == Counter(
        n for n, _ in task.targets.values() if n in NON_VANILLA
    )
    assert rescore(folder, data)["verified"]


@pytest.mark.data
@pytest.mark.skipif(
    not os.getenv("MASWORLD_DATA"), reason="Set MASWORLD_DATA to the pinned parquet directory"
)
def test_real_tool_readback(tmp_path):
    """A real supply chest, movement, crafting and a placement removed in the same episode."""
    from masworld.actions import parse
    from masworld.minecraft import Minecraft
    from masworld.tasks import NAMES

    task = load_task(Path(os.environ["MASWORLD_DATA"]), 398)
    players = NAMES[:2]
    with Minecraft(task, players, jar=Path(os.environ["MASWORLD_SERVER_JAR"]), accepted=True) as mc:

        def execute(kind, **fields):
            cmd = parse(
                json.dumps({"type": kind, **fields}), "Alice", players, len(task.pages), True
            )
            result = mc.act("Alice", cmd.action)
            assert result["ok"], (kind, result)
            return result

        before = mc.observe()
        assert "blue_wool" not in before["Alice"]["inventory"]
        assert (
            execute("inspect_container", item_name="inventory")["items"]
            == before["Alice"]["inventory"]
        )
        first = execute("inspect_container", item_name="chest", position=[-4, 103, 0])
        assert first["items"] and first["chest"] == [-4, 103, 0]
        execute("handoff", item_name="dirt", item_count=2, target_player_name="Bob")
        after = mc.observe()
        assert after["Bob"]["inventory"]["dirt"] == before["Bob"]["inventory"]["dirt"] + 2
        assert after["Alice"]["inventory"]["dirt"] == before["Alice"]["inventory"]["dirt"] - 2
        execute("withdraw", item_name="blue_wool", item_count=2)
        assert mc.observe()["Alice"]["inventory"]["blue_wool"] == 2
        execute("deposit", item_name="blue_wool", item_count=2)
        assert "blue_wool" not in mc.observe()["Alice"]["inventory"]
        execute("craft", item_name="stick", count=1)
        assert mc.observe()["Alice"]["inventory"]["stick"] >= 4
        pos = {"x": -9, "y": 103, "z": 0}
        execute("place", item_name="dirt", **pos)
        assert mc.read()[-9, 103, 0][0] == "dirt"
        execute("break", **pos)
        assert (-9, 103, 0) not in mc.read()
        for i, facing in enumerate("NESW"):
            execute("place", item_name="stone_brick_stairs", facing=facing, x=-10, y=103, z=i - 1)
        execute("place", item_name="spruce_log", facing="y", x=-10, y=103, z=-2)
        snapshot = mc.read()
        for i, facing in enumerate("NESW"):
            assert snapshot[-10, 103, i - 1] == ("stone_brick_stairs", facing)
        assert snapshot[-10, 103, -2] == ("spruce_log", "y")
        execute("move", x=-9, y=103, z=0)
        assert mc.observe()["Alice"]["position"][0] <= -8


@pytest.mark.data
@pytest.mark.skipif(not os.getenv("MASWORLD_DATA"), reason="Set MASWORLD_DATA to checked data")
def test_farm_tool_use():
    from masworld.actions import parse
    from masworld.minecraft import Minecraft
    from masworld.tasks import NAMES

    task = load_task(Path(os.environ["MASWORLD_DATA"]), 426)
    team = NAMES[:1]
    with Minecraft(task, team, jar=Path(os.environ["MASWORLD_SERVER_JAR"]), accepted=True) as mc:

        def do(kind, item, **fields):
            raw = json.dumps({"type": kind, "item_name": item, **fields})
            action = parse(raw, "Alice", team, len(task.pages), False).action
            result = mc.act("Alice", action)
            assert result["ok"], (kind, result)
            return result

        do("withdraw", "diamond_hoe", item_count=1)
        pos = {"x": -9, "y": 103, "z": 0}
        do("place", "dirt", **pos)
        do("equip", "diamond_hoe", slot="hand")
        assert mc.observe()["Alice"]["held_item"] == "diamond_hoe"
        do("use_item_on_block", "diamond_hoe", **pos)
        assert mc.read()[-9, 103, 0][0] == "farmland"


def test_deadline_demo(tmp_path):
    assert (
        main(
            [
                "mas",
                "--agents",
                "2",
                "--world",
                "minecraft",
                "--accept-eula",
                "--seconds",
                "60",
                "--out",
                str(tmp_path / "ref"),
            ]
        )
        == 0
    )
    result = json.loads((tmp_path / "ref" / "result.json").read_text())
    assert result["success"] and result["stop_reason"] == "success"
    assert result["rounds"] == 4
