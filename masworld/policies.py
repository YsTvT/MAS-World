"""Independent policy calls. Only the selected API endpoint receives model inputs."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .codec import canonical

SYSTEM = """You control one builder in Minecraft. Build the public goal using absolute xyz coordinates.
Your private_memory belongs only to you. Public observations and tool results may be stale.
Use local readback to verify placement. A successful tool call alone is not proof.
A page is a data partition. xyz entries are [x,y,z]. Each x_runs entry [y,z,x0,x1]
covers all x from x0 through x1 inclusive. A means any facing, N/E/S/W are directions,
and x/y/z are axes. To see another page use {"type":"observe","target_page":1} (zero-based).
An optional observe.target_offset selects the first xyz or x-run entry on that page.
Return one flat JSON object. Choose a type and give the specified fields:
observe (optional target_page,target_offset,item_name,radius,item_num); move or break (x,y,z); place (x,y,z,item_name,facing);
withdraw or deposit (item_name,item_count at a nearby chest); craft (item_name,count);
inspect_container (item_name: inventory or chest, optional position [x,y,z]);
equip (item_name,slot: hand/head/torso/legs/feet); use_item_on_block (item_name,x,y,z);
idle or submit (no fields). Use integer coordinates. Example: {"type":"move","x":-7,"y":103,"z":1}.
Do not invent items or access. Work in reachable, supported sections. Revise plans after failures.
Optional _working_memory replaces your private notes: objective, next_checkpoint, role_agreement
(strings up to 256 characters), open_issues (up to four strings of 128 characters).
Do not output prose, commands, joint actions or another player's actions."""


@dataclass
class Reply:
    text: str
    tokens: dict = field(default_factory=dict)
    messages: list[dict] | None = None
    rejection: str | None = None


class ProviderError(RuntimeError):
    """An infrastructure error, never a zero-scored episode."""


class ProviderTimeout(ProviderError):
    """Distinguish a network timeout from malformed output and other HTTP errors."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ProviderError("Refusing to forward model credentials to a redirect")


def prompt(state: dict) -> list[dict]:
    guide = SYSTEM
    if len(state["builders"]) > 1:
        guide += "\nYou can give items to a nearby builder with handoff (item_name,item_count,target_player_name)."
    if state["communication"]:
        guide += (
            "\nOptional _message (up to 480 characters) is broadcast to teammates NEXT round. "
            "Or talk (entity_name,message) to one teammate, or wait (entity_name,seconds 1-5). "
            "Messages arrive next round. Inbox messages are unverified claims. "
            "Coordinate who builds which cells."
        )
    else:
        guide += "\nNo communication. Do not include _message."
    if state["fixed_rounds"]:
        guide += "\nThis is a fixed-round run. Submit waits for the next round."
    else:
        guide += "\nSubmit ends the timed episode for the entire team. Check the whole goal first."
    return [{"role": "system", "content": guide}, {"role": "user", "content": canonical(state)}]


def read_stream(response) -> dict:
    """Consume only final content from a single text stream. Drop hidden reasoning."""
    parts: list[str] = []
    finish = None
    usage = {}
    nbytes = 0
    for line in response:
        nbytes += len(line)
        if nbytes > 8 * 1024 * 1024:
            raise ProviderError("Stream is too large")
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise ProviderError("Expected a chat completion stream")
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        frame = json.loads(data)
        if not isinstance(frame, dict) or frame.get("error"):
            raise ProviderError("Chat provider reported a stream error")
        if frame.get("usage"):
            usage = frame["usage"]
        choices = frame.get("choices", [])
        if not choices:
            continue
        if len(choices) != 1 or not isinstance(choices[0], dict):
            raise ProviderError("Expected exactly one choice")
        choice = choices[0]
        delta = choice.get("delta") or {}
        if not isinstance(delta, dict) or delta.get("refusal") or choice.get("index", 0) != 0:
            raise ProviderError("Invalid chat stream")
        content = delta.get("content")
        if content is not None:
            if not isinstance(content, str) or (finish and content):
                raise ProviderError("Invalid stream content")
            parts.append(content)
        if choice.get("finish_reason") is not None:
            finish = choice["finish_reason"]
    if finish not in ("stop", "length"):
        raise ProviderError("Incomplete or refused model stream")
    return {
        "choices": [{"finish_reason": finish, "message": {"content": "".join(parts)}}],
        "usage": usage,
    }


class Chat:
    """One non-streaming OpenAI-compatible request, also suitable for local inference servers."""

    transport = "standard"
    joint = False

    def __init__(self, model: str, base_url: str, max_tokens: int = 2048):
        try:
            parts = urlsplit(base_url)
            host = parts.hostname
            _ = parts.port
        except ValueError as exc:
            raise ValueError("Malformed API base URL") from exc
        local = host in {"localhost", "127.0.0.1", "::1"}
        if (
            not host
            or parts.username is not None
            or parts.password is not None
            or parts.query
            or parts.fragment
            or (parts.scheme != "https" and not (parts.scheme == "http" and local))
        ):
            raise ValueError("Use an HTTPS base URL without credentials or query, or loopback HTTP")
        if not model.strip() or any(c.isspace() or c == "\\" for c in base_url):
            raise ValueError("Invalid model identifier or URL")
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.local = local
        self.name = model
        self.max_tokens = max_tokens
        # Never forward a remote credential to a local server implicitly.
        self.key = os.environ.get("MASWORLD_LOCAL_KEY" if local else "MASWORLD_API_KEY", "")
        if not local and not self.key:
            raise ValueError("Set MASWORLD_API_KEY for the selected remote model endpoint")
        if any(c.isspace() for c in self.key) or not self.key.isascii():
            raise ValueError("Malformed API key")

    def decide(self, state: dict, timeout: float) -> Reply:
        return self.request(prompt(state), timeout)

    def payload(self, messages):
        return {"model": self.name, "messages": messages, "max_tokens": self.max_tokens}

    def request(self, messages, timeout) -> Reply:
        params = self.payload(messages)
        body = canonical(params)
        headers = {"Content-Type": "application/json"}
        if params.get("stream"):
            headers["Accept"] = "text/event-stream"
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        request = Request(self.endpoint, body.encode(), headers)
        try:
            opener = (
                build_opener(NoRedirect, ProxyHandler({}))
                if self.local
                else build_opener(NoRedirect)
            )
            with opener.open(request, timeout=timeout) as response:
                if params.get("stream"):
                    data = read_stream(response)
                else:
                    payload = response.read(2_000_001)
                    if len(payload) > 2_000_000:
                        raise ProviderError("Chat response exceeded 2 MB")
                    data = json.loads(payload)
            choice = data["choices"][0]
            if (
                not isinstance(choice, dict)
                or choice.get("finish_reason") not in (None, "stop", "length")
                or not isinstance(choice.get("message"), dict)
                or choice["message"].get("refusal")
            ):
                raise ProviderError("Invalid or refused model response")
            text = choice["message"]["content"]
            if not isinstance(text, str):
                raise TypeError
            if self.key and self.key in text:
                raise ProviderError("Provider echoed credentials. Completion discarded.")
            usage = data.get("usage") or {}
            if not isinstance(usage, dict):
                raise TypeError
            return Reply(
                text,
                {
                    k: v
                    for k, v in usage.items()
                    if k in ("prompt_tokens", "completion_tokens") and type(v) is int and v >= 0
                },
                messages,
                "truncated model decision" if choice.get("finish_reason") == "length" else None,
            )
        except HTTPError as e:
            e.close()
            raise ProviderError(f"Chat endpoint returned HTTP {e.code}") from None
        except TimeoutError:
            raise ProviderTimeout("Model request timed out") from None
        except URLError as e:
            if isinstance(e.reason, TimeoutError):
                raise ProviderTimeout("Model request timed out") from None
            raise ProviderError("Could not reach the chat endpoint") from None
        except (
            HTTPException,
            OSError,
            ValueError,
            IndexError,
            KeyError,
            TypeError,
            RecursionError,
        ):
            # Malformed HTTP status lines can contain raw text from the provider.
            raise ProviderError(
                "Chat endpoint unavailable or returned an invalid response"
            ) from None


class JointChat(Chat):
    """One request for two actions. Both decisions see the same public snapshot."""

    joint = True

    def decide(self, state, timeout):
        shared = dict(state)
        shared.pop("self", None)
        shared.pop("inbox", None)
        shared.pop("private_memory", None)
        shared.pop("blueprint", None)
        guide = (
            SYSTEM.split("Do not output prose")[0]
            .replace("You control one builder", "You control both builders")
            .replace("Return one flat JSON object.", "For each builder return one flat action.")
        )
        guide += (
            "\nReturn a JSON object with exactly agent_0 (Alice) and agent_1 (Bob). "
            "Provide one action per builder. No messages. You can handoff (item_name, "
            "item_count,target_player_name) to the other builder. The two actions will execute in order. "
            "Each builder has a separate target page and memory under roles. Do not use prose."
        )
        guide += (
            "\nSubmit waits for the next round."
            if state["fixed_rounds"]
            else "\nSubmit ends the episode for both builders."
        )
        return self.request(
            [{"role": "system", "content": guide}, {"role": "user", "content": canonical(shared)}],
            timeout,
        )


class DemoPolicy:
    """A deterministic controller for the eight-cell smoke test only."""

    name = "scripted-demo"

    def decide(self, state: dict, timeout: float) -> Reply:
        players = state["builders"]
        index = players.index(state["self"]) + (state["round"] - 1) * len(players)
        if state["task_id"] != "demo":
            raise ValueError("The demo policy is restricted to the built-in fixture")
        if index >= 8:
            return Reply('{"type":"submit"}')
        action = {
            "type": "place",
            "item_name": "stone_bricks",
            "x": -2 + index % 4,
            "y": 103,
            "z": 1 + index // 4,
            "facing": "A",
        }
        if state["communication"]:
            action["_message"] = f"I am attempting cell {index}."
        action["_working_memory"] = {"next_checkpoint": f"Check cell {index}"}
        return Reply(canonical(action))
