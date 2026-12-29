import json
import traceback
from http.client import BadStatusLine
from io import BytesIO
from urllib.error import HTTPError, URLError

import pytest

from masworld import policies
from masworld.actions import parse
from masworld.grid import Grid
from masworld.policies import Chat, NoRedirect, ProviderError, ProviderTimeout
from masworld.runner import Budget, run
from masworld.tasks import NAMES, demo


@pytest.mark.parametrize(
    "url",
    [
        "http://api.example.org/v1",
        "ftp://localhost/v1",
        "https://example.org/?secret=1",
        "https://alice@example.org/v1",
        "http://localhost.example.org",
        "https://bad port",
    ],
)
def test_unsafe_url(url, monkeypatch):
    monkeypatch.setenv("MASWORLD_API_KEY", "test-value")
    with pytest.raises(ValueError):
        Chat("model", url)


def test_no_key_reuse(monkeypatch):
    monkeypatch.setenv("MASWORLD_API_KEY", "test-value")
    monkeypatch.delenv("MASWORLD_LOCAL_KEY", raising=False)
    model = Chat("model", "http://127.0.0.1:8100/v1/")
    assert not model.key and model.endpoint.endswith("/v1/chat/completions")
    monkeypatch.delenv("MASWORLD_API_KEY")
    with pytest.raises(ValueError):
        Chat("model", "https://model.example.org/v1")
    with pytest.raises(ProviderError, match="redirect"):
        NoRedirect().redirect_request(None, None, 302, "", {}, "https://other.example.org")


def serve(monkeypatch, handler):
    class Mock:
        def open(self, request, timeout):
            return handler(request, timeout)

    monkeypatch.setattr(policies, "build_opener", lambda *_: Mock())


def test_remote_transport_no_key_in_artifacts(tmp_path, monkeypatch):
    key = "only-used-in-test"
    monkeypatch.setenv("MASWORLD_API_KEY", key)

    def check(request, timeout):
        assert request.get_header("Authorization") == "Bearer " + key
        assert request.full_url == "https://model.example.org/v1/chat/completions"
        body = json.loads(request.data)
        assert body["max_tokens"] == 2048 and body["model"] == "local-test"
        assert timeout == 30
        assert len(body["messages"]) == 2
        assert json.loads(body["messages"][1]["content"])["self"] == "Alice"
        return BytesIO(
            json.dumps(
                {
                    "choices": [{"message": {"content": '{"type":"observe"}'}}],
                    "usage": {"prompt_tokens": 4, "completion_tokens": 5, "untrusted": key},
                }
            ).encode()
        )

    serve(monkeypatch, check)
    task = demo()
    result = run(
        task,
        Grid(task, NAMES[:1]),
        Chat("local-test", "https://model.example.org/v1"),
        Budget(rounds=1, timeout=30),
        tmp_path / "run",
        trace_prompts=True,
    )
    assert result["tokens"] == {"prompt_tokens": 4, "completion_tokens": 5}
    assert all(key not in p.read_text() for p in (tmp_path / "run").iterdir())


@pytest.mark.parametrize(
    "result", ["timeout", "http", "bad-status", "html", "too-large", "empty", "redirect", "echo"]
)
def test_faults_do_not_store_provider_body(tmp_path, monkeypatch, result):
    key = "never-log-this"
    monkeypatch.setenv("MASWORLD_API_KEY", key)

    def reply(req, timeout):
        if result == "timeout":
            raise URLError(TimeoutError())
        if result == "redirect":
            raise ProviderError("redirect")
        if result == "http":
            raise HTTPError(req.full_url, 429, key, {}, BytesIO(key.encode()))
        if result == "bad-status":
            raise BadStatusLine(key)
        if result == "html":
            return BytesIO(b"<html>unavailable</html>")
        if result == "too-large":
            return BytesIO(b"x" * 2000001)
        if result == "empty":
            return BytesIO(b'{"choices":[]}')
        return BytesIO(json.dumps({"choices": [{"message": {"content": key}}]}).encode())

    serve(monkeypatch, reply)
    task = demo()
    with pytest.raises(ProviderTimeout if result == "timeout" else ProviderError) as exc:
        run(
            task,
            Grid(task, NAMES[:1]),
            Chat("model", "https://model.example.org/v1"),
            Budget(rounds=1),
            tmp_path / "test",
        )
    assert key not in str(exc.value)
    assert key not in "".join(traceback.format_exception(exc.value))
    assert (tmp_path / "test" / "result.json").is_file()
    assert all(key not in p.read_text() for p in (tmp_path / "test").iterdir())


def test_alias_and_memory_boundaries():
    d = parse('```json\n{"type":"MineBlock","x":0,"y":105,"z":1}\n```', "Alice", NAMES[:2], 1, True)
    assert d.action["type"] == "break"
    msg = {"type": "observe", "_message": "m" * 480, "_working_memory": {"objective": "a" * 256}}
    assert len(parse(json.dumps(msg), "Alice", NAMES[:2], 1, True).message) == 480
    msg["_message"] += "!"
    with pytest.raises(ValueError):
        parse(json.dumps(msg), "Alice", NAMES[:2], 1, True)


def test_inventory_conservation():
    world = Grid(demo(), NAMES[:2])
    act = {
        "type": "handoff",
        "target_player_name": "Bob",
        "item_name": "stone_bricks",
        "item_count": 5,
    }
    assert not world.act("Alice", act)["ok"]
    assert world.act("Alice", {**act, "item_count": 2})["ok"]
    assert world.items["Bob"]["stone_bricks"] == 6 and world.items["Alice"]["stone_bricks"] == 2
    pos = {"x": 1, "y": 103, "z": 1}
    assert world.act("Bob", {"type": "place", "item_name": "stone_bricks", "facing": "A", **pos})[
        "ok"
    ]
    assert world.act("Alice", {"type": "break", **pos})["ok"]
    assert world.items["Alice"]["stone_bricks"] == 3 and not world.blocks
