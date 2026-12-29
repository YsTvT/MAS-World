"""Regression checks against frozen terminal scores, layouts and private role boundaries."""

import hashlib
import json
import os
from dataclasses import replace
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from xml.etree import ElementTree

import pytest

from examples.plot_scaling import figure
from masworld import tokenizer
from masworld.actions import split_joint
from masworld.campaign import CampaignChat, fit_views, remember
from masworld.cli import compare_start, load_start, main, parser, resolve_budget
from masworld.codec import fingerprint
from masworld.data import load_task
from masworld.grid import Grid
from masworld.paper import reproduce
from masworld.policies import JointChat, ProviderError, Reply, read_stream
from masworld.reference import CONDITIONS, PAPER_MODELS, asset, start_record, treatment
from masworld.runner import Budget, matched_budget, run
from masworld.tasks import NAMES, demo

URL = "http://127.0.0.1:12345/v1"


def test_scaling_example_matches_archive():
    svg = ElementTree.fromstring(figure())
    labels = [node.text for node in svg.findall(".//{http://www.w3.org/2000/svg}text")]
    changes = [(a, b) for a, b in pairwise(labels) if a in ("BHR", "VHR")]
    assert changes == [
        ("BHR", "−0.27"),
        ("VHR", "−0.35"),
        ("BHR", "+0.12"),
        ("VHR", "+0.43"),
    ]


def test_start_diff_and_goal_mismatch(tmp_path):
    task = demo()
    source = tmp_path / "sample.json"
    blocks = [
        {"position": [1, 103, 1], "name": "oak_leaves", "facing": "A"},
        {"position": [1, 103, 2], "name": "spruce_log", "facing": "z"},
    ]
    data = {"goal_sha256": task.signature, "blocks": blocks, "blocks_sha256": fingerprint(blocks)}
    source.write_text(json.dumps(data))
    baseline = load_start(task, source)
    assert compare_start(baseline, baseline)["identical"]
    actual = compare_start(baseline, {(1, 103, 2): ("spruce_log", "x")})
    assert actual["changed_cells"] == 2
    assert actual["transitions"] == {"oak_leaves/A -> air/A": 1, "spruce_log/z -> spruce_log/x": 1}
    with pytest.raises(ValueError, match="different goal"):
        load_start(replace(task, seed=0), source)
    blocks.pop()
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="fingerprint"):
        load_start(task, source)


def test_recompute_scaling_all_rows():
    result = reproduce()
    assert result["eligible_tasks"] == 71 and result["scored_cells"] == 334350
    assert len(result["affected_tasks"]) == 16 and result["absent_names"] == 14
    assert result["affected_cells"] == 3454
    assert result["affected_tasks"]["399"] == 499
    assert result["affected_tasks"]["465"] == 2446
    expected = {
        "qwen4-max": [
            (0.70, 1.50),
            (0.91, 2.29),
            (0.48, 1.52),
            (3.90, 4.35),
            (2.83, 4.85),
            (2.84, 5.23),
        ],
        "deepseek-v4-pro-0813": [
            (1.64, 2.85),
            (1.23, 2.49),
            (0.95, 2.20),
            (3.05, 3.96),
            (2.20, 3.63),
            (2.51, 4.24),
        ],
        "glm-5.3": [
            (4.96, 6.01),
            (0.76, 1.91),
            (0.67, 1.92),
            (2.57, 3.48),
            (2.41, 3.98),
            (2.46, 4.28),
        ],
        "pooled": [
            (2.43, 3.45),
            (0.97, 2.23),
            (0.70, 1.88),
            (3.17, 3.93),
            (2.48, 4.15),
            (2.60, 4.59),
        ],
    }
    for name, pairs in expected.items():
        group = result["scaling"][name]["conditions"]
        for key, pair in zip(CONDITIONS, pairs, strict=True):
            assert group[key]["n"] == (213 if name == "pooled" else 71)
            assert (group[key]["BHR_pct"], group[key]["VHR_pct"]) == pair
        assert (
            len({group[key]["mean_rounds"] for key in CONDITIONS if key.startswith("match")}) == 1
        )
    assert result["scaling"]["pooled"]["conditions"]["match2"]["mean_rounds"] == 82.93
    assert result["main"]["six_hour_pairs"]["astra"]["BHR_pct"] == 41.49
    assert any(not r["covers_full_split"] for r in result["main"]["groups"])
    assert sum(len(v) for v in result["main"]["unverified_table_3_groups"].values()) == 6


def test_registry_sensitivity_is_explicit():
    result = reproduce("scaling", registry_only=True)
    assert result["eligible_tasks"] == 55
    assert result["all_tasks"] == 71
    assert result["subset"] == "registry_sensitivity"
    assert result["scaling"]["pooled"]["conditions"]["time8"]["n"] == 165
    assert "main" not in result
    assert reproduce("main", registry_only=True)["main"]["groups"]


@pytest.fixture(scope="module")
def dataset():
    if not os.getenv("MASWORLD_DATA"):
        pytest.skip("Set MASWORLD_DATA to the pinned parquet folder")
    return Path(os.environ["MASWORLD_DATA"])


@pytest.mark.data
def test_reference_parquet_and_match(dataset):
    result = reproduce("scaling", data=dataset)
    assert result["goals_checked"] == 71 and result["rosters_checked"] == 284
    assert result["starting_positions_checked"] == 1278
    task = load_task(dataset, 426)
    with pytest.raises(ValueError, match="differs"):
        start_record(replace(task, seed=task.seed + 1))
    for model in PAPER_MODELS:
        for k in (4, 8):
            pair = treatment(model, task, k, "matched")
            expected = asset("attribution")["episodes"][model]["426"]["match2"][0]
            assert pair["rounds"] == expected and pair["seconds"] is None
            assert not {"checks", "BHR", "VHR", "result"} & set(pair)
            opts = parser().parse_args(
                ["mas", "--agents", str(k), "--paper-budget", "matched", "--model", model]
            )
            budget = resolve_budget(opts, task, model, "minecraft", 2048)
            assert (
                budget.regime == "matched" and budget.rounds == expected and budget.seconds is None
            )
            with pytest.raises(ValueError, match="Minecraft"):
                resolve_budget(opts, task, model, "grid", 2048)
            opts.max_calls = 1000
            with pytest.raises(ValueError, match="call cap"):
                resolve_budget(opts, task, model, "minecraft", 2048)
        assert treatment(model, task, 2, "wall6h")["seconds"] == 21600
        assert treatment(model, task, 1, "wall2h")["seconds"] == 7200
        for k, mode in [(2, "wall2h"), (1, "matched"), (8, "wall6h")]:
            with pytest.raises(ValueError):
                treatment(model, task, k, mode)
    with pytest.raises(ValueError, match="Unknown"):
        treatment("other", task, 4, "matched")


@pytest.mark.data
def test_plan_only(dataset, capsys):
    assert (
        main(
            [
                "plan",
                "--task",
                "399",
                "--data",
                str(dataset),
                "--agents",
                "8",
                "--model",
                PAPER_MODELS[0],
                "--paper-budget",
                "matched",
            ]
        )
        == 0
    )
    printed = json.loads(capsys.readouterr().out)
    assert printed["paper_budget"]["condition"] == "match8"
    assert printed["verified_slots"] == 8 * 36 and len(set(map(tuple, printed["staging"]))) == 8
    assert printed["scored_blocks"] == 1766


def test_joint_calls_pair_validation_and_private_memory(tmp_path, monkeypatch):
    task = demo()
    policy = JointChat("joint-test", URL)
    calls = []

    def fake(messages, timeout):
        shared = json.loads(messages[-1]["content"])
        assert "self" not in shared and not shared["communication"]
        assert set(shared["roles"]) == {"agent_0", "agent_1"}
        assert shared["roles"]["agent_1"]["name"] == "Bob"
        calls.append(messages)
        if len(calls) == 1:
            output = {
                "agent_0": {"type": "idle", "_working_memory": {"objective": "floor"}},
                "agent_1": {"type": "observe", "target_offset": 1},
            }
        else:
            assert shared["roles"]["agent_0"]["memory"] == {"objective": "floor"}
            assert shared["roles"]["agent_1"]["blueprint"]["window_start"] == 1
            output = {
                "agent_0": {"type": "idle"},
                "agent_1": {"type": "observe", "target_offset": 999},
            }
        return Reply(json.dumps(output), {"prompt_tokens": 17}, messages)

    monkeypatch.setattr(policy, "request", fake)
    folder = tmp_path / "out"
    stats = run(
        task,
        Grid(task, NAMES[:2]),
        policy,
        Budget(rounds=2, max_calls=2),
        folder,
        trace_prompts=True,
    )
    assert stats["controller"] == "joint" and not stats["communication"]
    assert stats["calls"] == len(calls) == 2 and stats["tokens"]["prompt_tokens"] == 34
    assert stats["dispatched"] == 2 and stats["invalid_actions"] == 2
    trace = [json.loads(t) for t in (folder / "trace.jsonl").read_text().splitlines()]
    assert trace[0]["joint_call"]["input"] == calls[0]
    assert "usage" not in trace[0]["agents"]["Alice"]
    assert trace[1]["agents"]["Bob"]["rejection"] == "Invalid target_offset"
    with pytest.raises(ValueError, match="controller"):
        matched_budget(folder, task, policy.name, "grid", communication=False, max_tokens=2048)
    with pytest.raises(ValueError, match="two builders"):
        run(task, Grid(task, NAMES[:4]), policy, Budget(rounds=1), tmp_path / "bad")


@pytest.mark.parametrize(
    "text", ["{}", '{"agent_0":{},"agent_0":{},"agent_1":{}}', '{"agent_0":{},"agent_1":"x"}']
)
def test_invalid_joint(text):
    with pytest.raises(ValueError):
        split_joint(text)


def test_window_admission_and_shared_cursors():
    t = demo()
    page = t.window(0)
    assert page["page_atom_count"] >= 2
    start = t.window(0, 0, 1)
    assert start["window_end"] == 1 and start["has_more"]
    with pytest.raises(ValueError, match="target_offset"):
        t.window(0, page["window_end"])
    roles = {"Alice": "agent_0", "Bob": "agent_1"}
    states = {n: {"blueprint": page} for n in roles}
    public = {"task_context": {}}
    cursors = fit_views(t, states, roles, public, len, 3000)
    views = public["task_context"]["public_blueprint_goals"]
    assert views["agent_1"] == {"same_as": "agent_0"}
    assert cursors["Alice"] == cursors["Bob"]
    states["Bob"]["blueprint"] = t.window(0, 1)
    fit_views(t, states, roles, public, len, 3000)
    assert public["task_context"]["public_blueprint_goals"]["agent_1"]["window_start"] == 1
    with pytest.raises(ValueError, match="Mandatory"):
        fit_views(t, states, roles, public, len, 1)


def test_only_timestamped_readbacks_update_history():
    ledger = {}
    cell = {"name": "dirt", "loaded": True, "position": [1, 103, 2]}
    state = {"source": "live_mineflayer.blockAt", "observed_at": 10.0, "blocks": [cell]}
    for bad in [
        {"observed_at": None},
        {"observed_at": float("nan")},
        {"source": "model"},
        {"blocks": [{**cell, "loaded": False}]},
    ]:
        remember(ledger, {**state, **bad}, "agent_0", 1)
        assert not ledger
    remember(ledger, state, "agent_0", 1)
    remember(
        ledger, {**state, "observed_at": 9, "blocks": [{**cell, "name": "stone"}]}, "agent_1", 2
    )
    assert ledger[1, 103, 2]["name"] == "dirt"


def test_stream_only_keeps_final_answer():
    frames = [
        {"choices": [{"delta": {"reasoning_content": "discard"}}]},
        {"choices": [{"delta": {"content": "{}"}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"completion_tokens": 32}},
    ]
    stream = (
        b"".join(b"data: " + json.dumps(frame).encode() + b"\n\n" for frame in frames)
        + b"data: [DONE]\n\n"
    )
    result = read_stream(BytesIO(stream))
    assert result["choices"][0]["message"] == {"content": "{}"}
    assert result["usage"]["completion_tokens"] == 32
    assert "discard" not in str(result)
    for broken in [b"data: [DONE]\n", b'data: {"error":"rejected"}\n', b"oops\n"]:
        with pytest.raises(ProviderError):
            read_stream(BytesIO(broken))


def test_missing_or_changed_tokenizer_fails_before_call(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="tokenizer fetch"):
        tokenizer.resources(tmp_path)
    body = b"testing"
    monkeypatch.setattr(tokenizer, "PINS", {"config.json": hashlib.sha256(body).hexdigest()})
    monkeypatch.setattr(tokenizer, "urlopen", lambda url, timeout: BytesIO(body))
    tokenizer.resources(tmp_path, fetch=True)
    bad = tmp_path / "config.json"
    bad.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="mismatched"):
        tokenizer.resources(tmp_path, fetch=True)
    assert bad.read_bytes() == b"invalid"


class InputWorld(Grid):
    def local_readbacks(self, positions):
        return {
            name: {"source": "live_mineflayer.blockAt", "observed_at": 123, "blocks": []}
            for name in self.team
        }

    def observe(self):
        result = super().observe()
        for fields in result.values():
            fields["held_item"] = "stone_bricks"
        return result


@pytest.mark.parametrize("condition", CONDITIONS)
def test_checked_prompts_barrier_and_role_isolation(condition, tmp_path, monkeypatch):
    path = os.getenv("MASWORLD_TOKENIZER")
    if not path:
        pytest.skip("Set MASWORLD_TOKENIZER to the verified tokenizer folder")
    n = int(condition[-1])
    task = demo()
    team = NAMES[:n]
    client = CampaignChat("glm-5.3", URL, condition, Path(path), "bailian")
    options = client.payload([])
    assert options["stream"] and options["enable_thinking"]
    assert options["reasoning_effort"] == ("high" if n == 1 else "max")
    seen = []

    def fake(messages, timeout):
        text = messages[0]["content"]
        actor = next(
            (
                name
                for name in team
                if text.startswith("You are " + name + ",") or f"You are {name} (" in text
            ),
            None,
        )
        assert actor
        assert all(f"note-{other}" not in text for other in team if other != actor)
        assert "archived_episode_scores" not in text
        assert "unavailable" not in text
        assert "public_blueprint_goals" in text and "placeBlock" in text
        action = {"type": "observe", "_working_memory": {"objective": f"note-{actor}"}}
        if n > 1:
            action["_message"] = f"ping-{actor}"
        if '"turn":1' in text:
            assert f"note-{actor}" in text
            for peer in team:
                if peer != actor:
                    assert f"ping-{peer}" in text
        else:
            assert "ping-" not in text
        seen.append(actor)
        return Reply(json.dumps(action), {}, messages)

    monkeypatch.setattr(client, "request", fake)
    stats = run(
        task, InputWorld(task, team), client, Budget(rounds=2), tmp_path / "r", communication=n > 1
    )
    assert stats["rounds"] == 2 and stats["calls"] == 2 * n and len(seen) == 2 * n
    assert stats["invalid_actions"] == 0 and stats["messages"] == (2 * n if n > 1 else 0)
    trace = json.loads((tmp_path / "r" / "trace.jsonl").read_text().splitlines()[0])
    assert trace["agents"]["Alice"]["input_reference_tokens"] <= 32768
    assert "input" not in trace["agents"]["Alice"]
