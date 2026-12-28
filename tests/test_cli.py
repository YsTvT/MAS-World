"""Integration at the command boundary, with no network or Minecraft requirement."""

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import pytest

from examples import sweep
from masworld import __version__, cli, data
from masworld.policies import Chat, Reply
from masworld.tasks import demo


def test_executable():
    version = subprocess.check_output([sys.executable, "-m", "masworld", "--version"], text=True)
    assert version.strip() == __version__


def test_fetch_is_atomic_and_reuses_only_valid_data(tmp_path, monkeypatch):
    body = b"public data"
    monkeypatch.setitem(data.FILES, "test", (hashlib.sha256(body).hexdigest(), 71))
    requests = []

    def download(url, timeout):
        requests.append((url, timeout))
        return BytesIO(b"interrupted" if len(requests) == 1 else body)

    monkeypatch.setattr(data, "urlopen", download)
    with pytest.raises(ValueError, match="Checksum"):
        data.fetch(tmp_path, "test")
    assert not list(tmp_path.iterdir())
    assert data.fetch(tmp_path, "test").read_bytes() == body
    assert data.fetch(tmp_path, "test").read_bytes() == body
    assert requests == [(f"{data.BASE}/test.parquet", 90)] * 2
    with pytest.raises(ValueError, match="Unknown"):
        data.fetch(tmp_path, "other")
    with pytest.raises(ValueError, match="Missing"):
        data.table(tmp_path, "sft")


def test_invalid_invocations_do_not_open_a_world(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("MASWORLD_BASE_URL", raising=False)
    monkeypatch.delenv("MASWORLD_SERVER_JAR", raising=False)
    monkeypatch.chdir(tmp_path)
    for args, expected in [
        (["sas", "--model", "chat"], "--base-url"),
        (["sas", "--world", "minecraft"], "--server-jar"),
        (["mas", "--world", "minecraft", "--server-jar", "absent"], "--accept-eula"),
        (["sas", "--world", "minecraft", "--accept-eula", "--server-jar", "absent"], "JAR"),
        (["mas", "--max-calls", "1"], "cap"),
        (["inspect", "demo", "--page", "2"], "range"),
        (["inspect", "0"], "task ID"),
        (["data", "verify", "--split", "test"], "Missing"),
    ]:
        assert cli.main(args) == 1
        assert expected in capsys.readouterr().err
    for args in (
        ["sas", "--rounds", "1", "--seconds", "10"],
        ["sas", "--rounds", "0"],
        ["mas", "--agents", "3"],
    ):
        with pytest.raises(SystemExit) as exc:
            cli.main(args)
        assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_cli_rescore_and_summary(tmp_path, capsys):
    folder = str(tmp_path / "one")
    assert cli.main(["sas", "--out", folder]) == 0
    assert json.loads(capsys.readouterr().out)["communication"] is False
    assert cli.main(["rescore", folder]) == 0
    assert json.loads(capsys.readouterr().out)["verified"]
    assert cli.main(["summarize", folder, "--expected", "2"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["coverage"] == 0.5 and summary["mean_rounds"] == 8
    assert summary["budget_regime"] == "timed"
    assert cli.main(["inspect", "demo", "--page", "0"]) == 0
    assert json.loads(capsys.readouterr().out)["page"] == demo().pages[0]


@pytest.fixture
def synthetic(monkeypatch):
    # Tiny fixtures with distinct IDs exercise multi-task handling offline.
    calls = []

    def task(folder, uid):
        return replace(demo(), task_id=int(uid), seed=int(uid) + 20)

    def decide(self, state, timeout):
        calls.append((state["task_id"], state["self"]))
        return Reply('{"type":"submit"}')

    # Keep this synthetic grid isolated from the strict inventory and map checks on real tasks.
    from masworld import grid, resources

    monkeypatch.setattr(grid, "supplies", lambda t, team: resources.supplies(demo(), team))
    monkeypatch.setattr(cli, "load_task", task)
    monkeypatch.setattr(sweep, "load_task", task)
    monkeypatch.setattr(Chat, "decide", decide)
    monkeypatch.setenv("MASWORLD_BASE_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.delenv("MASWORLD_LOCAL_KEY", raising=False)
    return calls


def test_sweep_plans_resumes_and_checks_every_reference(tmp_path, synthetic, capsys):
    common = ["--first", "398", "--last", "399"]
    model = ["--model", "stub", "--world", "grid"]
    root = tmp_path / "pair"
    pair = [*common, "--root", str(root)]
    request = ["--", "mas", "--agents", "2", *model, "--seconds", "120"]
    assert sweep.main(pair + request) == 0
    assert not root.exists() and not synthetic
    assert sweep.main([*pair, "--execute", *request]) == 0
    assert len(synthetic) == 4
    assert json.loads(capsys.readouterr().out)["evaluated_episodes"] == 2
    assert sweep.main([*pair, "--execute", *request]) == 0
    assert len(synthetic) == 4
    capsys.readouterr()
    with pytest.raises(ValueError, match="differs"):
        sweep.main([*pair, "--execute", *request, "--max-tokens", "64"])
    target = tmp_path / "team"
    cmd = [
        *common,
        "--root",
        str(target),
        "--references",
        str(root),
        "--execute",
        "--",
        "mas",
        "--agents",
        "4",
        *model,
    ]
    with pytest.raises(ValueError, match="cap"):
        sweep.main([*cmd, "--max-calls", "3"])
    with pytest.raises(ValueError, match="communication"):
        sweep.main([*cmd, "--no-messages"])
    report_path = root / "399" / "result.json"
    saved = report_path.read_text()
    report_path.write_text(json.dumps(dict(json.loads(saved), seed=12345)))
    with pytest.raises(ValueError, match="seed"):
        sweep.main(cmd)
    assert not target.exists() and len(synthetic) == 4
    report_path.write_text(saved)
    assert sweep.main(cmd) == 0
    assert len(synthetic) == 12
    summary = json.loads(capsys.readouterr().out)
    assert summary["mean_rounds"] == 1 and summary["budget_regime"] == "matched"
    assert summary["coverage"] == 1
    assert json.loads((target / "398" / "result.json").read_text())["calls"] == 4
    (target / "399" / "world.json").write_text('{"goal_sha256":"changed","blocks":[]}')
    with pytest.raises(ValueError, match="fingerprint"):
        sweep.main(cmd)
    assert len(synthetic) == 12


def test_summary_rejects_mixed_conditions(tmp_path, synthetic):
    def episode(name, task_id, *options):
        folder = tmp_path / name
        args = [
            "sas",
            "--task",
            task_id,
            "--model",
            "stub",
            "--world",
            "grid",
            "--out",
            str(folder),
            "--rounds",
            "1",
            *options,
        ]
        assert cli.main(args) == 0
        return folder

    ref = episode("ref", "398")
    for key, alternatives in [
        ("rounds", ["--rounds", "2"]),
        ("calls", ["--max-calls", "3"]),
        ("tokens", ["--max-tokens", "512"]),
    ]:
        other = episode(key, "399", *alternatives)
        with pytest.raises(ValueError, match="budget"):
            cli.summarize([ref, other], 2)
    assert cli.main(["sas", "--task", "398", "--out", str(tmp_path / "none")]) == 1


@pytest.mark.data
@pytest.mark.skipif(not os.getenv("MASWORLD_DATA"), reason="Set MASWORLD_DATA to checked data")
def test_real_inspect_and_cached_fetch(capsys, monkeypatch):
    root = Path(os.environ["MASWORLD_DATA"])
    if not (root / "test.parquet").is_file():
        pytest.fail("Missing test.parquet")
    monkeypatch.setattr(data, "urlopen", lambda *_a, **_kw: pytest.fail("Unexpected download"))
    assert cli.main(["data", "fetch", "--split", "test", "--dir", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["test"]["rows"] == 71
    assert cli.main(["inspect", "399", "--data", str(root), "--page", "0"]) == 0
    task = json.loads(capsys.readouterr().out)
    assert task["page"] and sum(task["absent_in_vanilla"].values()) == 499
