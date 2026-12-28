import json
from threading import Barrier

import pytest

from masworld.actions import parse
from masworld.cli import main, rescore, summarize
from masworld.grid import Grid
from masworld.policies import DemoPolicy, ProviderError, ProviderTimeout, Reply
from masworld.runner import Budget, matched_budget, run
from masworld.tasks import NAMES, demo


class Script:
    name = "script"

    def __init__(self, callback):
        self.callback = callback

    def decide(self, state, timeout):
        return Reply(
            json.dumps(self.callback(state)), {"prompt_tokens": 12, "completion_tokens": 3}
        )


def read_trace(path):
    return [json.loads(s) for s in (path / "trace.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("size", [1, 2, 4, 8])
def test_script_smoke_and_snapshot(size, tmp_path):
    task = demo()
    directory = tmp_path / "run"
    result = run(task, Grid(task, NAMES[:size]), DemoPolicy(), Budget(seconds=30), directory)
    assert result["success"] is True and result["stop_reason"] == "success"
    assert result["calls"] == result["dispatched"] == 8
    assert result["rounds"] == 8 // size
    assert result["messages"] == (8 if size > 1 else 0)
    assert rescore(directory, tmp_path)["verified"]
    assert all(
        "input" not in row for event in read_trace(directory) for row in event["agents"].values()
    )
    with pytest.raises(FileExistsError):
        run(task, Grid(task, NAMES[:size]), DemoPolicy(), Budget(rounds=1), directory)
    with pytest.raises(ValueError, match="duplicate"):
        summarize([directory, directory], 2)
    saved = json.loads((directory / "world.json").read_text())
    saved["blocks"].pop()
    (directory / "world.json").write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="disagree"):
        rescore(directory, tmp_path)


def test_parallel_barrier_mailboxes_privacy_and_order(tmp_path):
    task = demo()
    world = Grid(task, NAMES[:4])
    barrier = Barrier(4, timeout=5)
    ordered = []

    def policy(state):
        me = state["self"]
        barrier.wait()
        if state["round"] == 1:
            assert not state["inbox"] and not state["private_memory"]
            state["observations"]["Alice"]["inventory"]["stone_bricks"] = 999
        else:
            assert state["private_memory"] == {"objective": "private-" + me}
            assert state["observations"]["Alice"]["inventory"]["stone_bricks"] == 1
            assert [m["from"] for m in state["inbox"]] == [
                name for name in world.team if name != me
            ]
            for other in world.team:
                if other != me:
                    assert "private-" + other not in json.dumps(state)
            return {"type": "observe"}
        return {
            "type": "placeBlock",
            "x": 0,
            "y": 103,
            "z": 1,
            "item_name": "stone_bricks",
            "_message": "working-" + me,
            "_working_memory": {"objective": "private-" + me},
        }

    act = world.act

    def save(name, action):
        ordered.append(name)
        assert "_working_memory" not in action and "_message" not in action
        return act(name, action)

    world.act = save
    result = run(task, world, Script(policy), Budget(rounds=2), tmp_path / "p")
    assert ordered == list(world.team) * 2
    assert result["checks"]["matched_blocks"] == 1 and result["messages"] == 4
    assert result["tokens"] == {"prompt_tokens": 96, "completion_tokens": 24}
    assert "private-" not in (tmp_path / "p" / "trace.jsonl").read_text()


@pytest.mark.parametrize(
    "raw",
    [
        '{"type":"observe","type":"submit"}',
        '{"Alice":{"type":"observe"}}',
        '{"type":"observe","player_name":"Bob"}',
        '{"type":"move","x":true,"y":0,"z":1}',
        '{"type":"observe","target_page":-1}',
        '{"type":"observe","target_page":3}',
        '{"type":"place","item_name":"stone\\nother","x":1,"y":2,"z":3}',
        '{"type":"handoff","target_player_name":"Alice","item_name":"stone","item_count":1}',
        '{"type":"submit","_message":"hello"}',
        '{"type":"observe","_working_memory":{"other":"note"}}',
        '{"type":"observe","_working_memory":{"open_issues":[1]}}',
        '{"type":"observe","radius":NaN}',
        '{"type":"observe","item_num":0.5}',
        '{"type":"chat","command":"ignored"}',
        "oops",
        "[]",
    ],
)
def test_bad_output_rejected(raw):
    with pytest.raises(ValueError):
        parse(raw, "Alice", ("Alice",), 3, False)


def test_invalid_turn_no_dispatch_and_no_messages(tmp_path):
    task = demo()

    def policy(state):
        assert state["inbox"] == [] and not state["communication"]
        assert len(state["builders"]) == 2
        if state["round"] == 2:
            assert state["previous_results"]["Bob"]["result"]["ok"] is False
            return {"type": "submit"}
        return {"type": "observe", "_message": "no channel"}

    r = run(
        task,
        Grid(task, NAMES[:2]),
        Script(policy),
        Budget(rounds=2),
        tmp_path / "bad",
        communication=False,
    )
    assert r["rounds"] == 2 and r["dispatched"] == r["invalid_actions"] == 2 and r["messages"] == 0


def test_abort_and_unassessed_are_preserved(tmp_path):
    task = demo()

    def broken(_):
        raise ProviderError("secret error text")

    folder = tmp_path / "failure"
    with pytest.raises(ProviderError):
        run(task, Grid(task, NAMES[:2]), Script(broken), Budget(rounds=3), folder)
    text = (folder / "result.json").read_text()
    report = json.loads(text)
    assert "secret error" not in text and report["success"] is None and "checks" not in report
    assert summarize([folder], 3)["macro_block_hit_rate"] is None


def test_different_budget_stop_conditions(tmp_path):
    task = demo()

    def submit(s):
        return {"type": "submit" if s["self"] == "Alice" else "observe"}

    def play(budget, name):
        return run(task, Grid(task, NAMES[:2]), Script(submit), budget, tmp_path / name)

    timed = play(Budget(seconds=6), "t")
    assert timed["stop_reason"] == "submitted" and timed["rounds"] == 1
    fixed = play(Budget(rounds=3), "f")
    assert fixed["stop_reason"] == "round_limit" and fixed["rounds"] == 3
    assert matched_budget(tmp_path / "t", task, "script", "grid").rounds == 1
    with pytest.raises(ValueError, match="timed"):
        matched_budget(tmp_path / "f", task, "script", "grid")
    with pytest.raises(ValueError, match="model"):
        matched_budget(tmp_path / "t", task, "different", "grid")
    with pytest.raises(ValueError):
        summarize([tmp_path / "t", tmp_path / "f"], 2)
    with pytest.raises(ValueError):
        Budget(seconds=5, rounds=3)
    with pytest.raises(ValueError):
        play(Budget(rounds=3, max_calls=5), "cap")
    with pytest.raises(ValueError):
        Budget(seconds=float("nan"))


def test_call_cap_does_not_split_a_team(tmp_path):
    task = demo()
    r = run(
        task,
        Grid(task, NAMES[:4]),
        Script(lambda _: {"type": "observe"}),
        Budget(seconds=60, max_calls=7),
        tmp_path / "cap",
    )
    assert (r["stop_reason"], r["rounds"], r["calls"]) == ("call_limit", 1, 4)


def test_slow_response_cannot_execute_after_deadline(tmp_path):
    now = [0]
    task = demo()

    def late(_):
        now[0] += 2
        return {"type": "place", "item_name": "stone_bricks", "x": 0, "y": 103, "z": 1}

    r = run(
        task,
        Grid(task, NAMES[:1]),
        Script(late),
        Budget(seconds=1),
        tmp_path / "late",
        clock=lambda: now[0],
    )
    assert r["rounds"] == r["dispatched"] == 0 and r["stop_reason"] == "deadline"
    assert not read_trace(tmp_path / "late")[0]["complete"]


def test_mid_episode_timeout_and_short_provider_timeout(tmp_path):
    task = demo()
    now = [0]

    def slow(s):
        if s["round"] == 1:
            return {"type": "observe"}
        now[0] = 20
        raise ProviderTimeout("network")

    r = run(
        task,
        Grid(task, NAMES[:1]),
        Script(slow),
        Budget(seconds=20),
        tmp_path / "wall",
        clock=lambda: now[0],
    )
    assert (
        r["stop_reason"] == "deadline"
        and r["rounds"] == 1
        and r["evaluation_status"] == "evaluated"
    )
    now[0] = 0
    with pytest.raises(ProviderTimeout):
        run(
            task,
            Grid(task, NAMES[:1]),
            Script(slow),
            Budget(seconds=60, timeout=10),
            tmp_path / "fault",
            clock=lambda: now[0],
        )


def test_cli_reference(tmp_path, capsys):
    ref = tmp_path / "two"
    assert main(["mas", "--seconds", "30", "--out", str(ref)]) == 0
    assert json.loads(capsys.readouterr().out)["rounds"] == 4
    for k in ("4", "8"):
        assert main(["mas", "--agents", k, "--match", str(ref), "--out", str(tmp_path / k)]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["rounds"] == 4 and report["calls"] == 4 * int(k)
    assert main(["sas", "--match", str(ref)]) == 1
    assert main(["mas", "--agents", "4", "--rounds", "1", "--max-calls", "2"]) == 1


def test_direct_messages_are_private_and_delayed(tmp_path):
    task = demo()

    def policy(state):
        if state["round"] == 1:
            assert not state["inbox"]
            if state["self"] == "Alice":
                return {"type": "talk", "entity_name": "Bob", "message": "take the north edge"}
            return {"type": "idle"}
        expected = [{"from": "Alice", "text": "take the north edge"}]
        assert state["inbox"] == (expected if state["self"] == "Bob" else [])
        assert "take the north edge" not in json.dumps(state["previous_results"])
        return {"type": "inspect_container", "item_name": "inventory"}

    folder = tmp_path / "direct"
    result = run(task, Grid(task, NAMES[:4]), Script(policy), Budget(rounds=2), folder)
    assert result["messages"] == 1 and result["invalid_actions"] == 0
    assert read_trace(folder)[1]["agents"]["Bob"]["result"]["items"] == {"stone_bricks": 2}


@pytest.mark.parametrize(
    "command",
    [
        {"type": "talk", "entity_name": "Alice", "message": "self"},
        {"type": "talk", "entity_name": "Bob", "message": "short", "_message": "broadcast"},
        {"type": "wait", "entity_name": "Bob", "seconds": 6},
        {"type": "equip", "item_name": "dirt", "slot": "invalid"},
        {"type": "inspect_container", "item_name": "rock"},
        {"type": "inspect_container", "item_name": "chest", "position": [1, 2]},
        {"type": "use_item_on_block", "item_name": "diamond_hoe", "x": 0, "y": 103},
        {"type": "deposit", "item_name": "dirt", "item_count": 1, "to_name": "player"},
    ],
)
def test_invalid_tool_fields(command):
    with pytest.raises(ValueError):
        parse(json.dumps(command), "Alice", NAMES[:2], 1, True)


def test_talk_disabled_and_legacy_action_names():
    with pytest.raises(ValueError):
        parse('{"type":"talkTo","entity_name":"Bob","message":"abc"}', "Alice", NAMES[:2], 1, False)
    action = parse(
        '{"type":"fetchContainerContents","item_name":"chest","position":[]}',
        "Alice",
        NAMES[:1],
        1,
        False,
    )
    assert action.action == {"type": "inspect_container", "item_name": "chest"}
    assert (
        parse('{"type":"waitForFeedback","entity_name":"Bob"}', "Alice", NAMES[:2], 1, True).action[
            "seconds"
        ]
        == 2
    )
