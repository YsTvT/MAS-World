"""Disposable Java 1.19.2 server with a local, non-privileged Mineflayer bridge."""

from __future__ import annotations

import json
import os
import queue
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from collections import deque
from contextlib import ExitStack
from pathlib import Path

from .codec import canonical
from .reference import JAR_SHA256, WORLD_SEED, copy_snapshot, file_sha256, slot_digest
from .resources import NON_VANILLA, stages, supplies
from .site import checkpoints, platform, player_commands, settings, site_commands
from .tasks import Task, World, records, world_from_records

BRIDGE = Path(__file__).parent / "bridge" / "client.cjs"


class RuntimeFailure(RuntimeError):
    pass


class Lines:
    """Drain child stdout even while model calls are in flight."""

    def __init__(self, pipe, *, console=False):
        self.messages: queue.Queue[str | None] = queue.Queue()
        self.recent: deque[str] = deque(maxlen=5)

        def read():
            try:
                for line in pipe:
                    if console:
                        self.recent.append(line.strip()[-260:])
                        if "Done (" not in line and "MW_READY_" not in line:
                            continue
                    self.messages.put(line.strip())
            finally:
                self.messages.put(None)

        self.thread = threading.Thread(target=read, daemon=True)
        self.thread.start()

    def get(self, timeout, token=""):
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self.messages.get(timeout=max(0, deadline - time.monotonic()))
            except queue.Empty:
                raise RuntimeFailure("Local runtime timed out. " + " ".join(self.recent)) from None
            if line is None:
                raise RuntimeFailure("Local runtime stopped. " + " ".join(self.recent))
            if token in line:
                return line


def _start(stack, cmd, cwd, *, console=False):
    # Server JVM and Node never need model keys, proxies or cloud credentials.
    env = {
        k: os.environ[k]
        for k in ("PATH", "SYSTEMROOT", "LANG", "JAVA_HOME", "TMPDIR")
        if k in os.environ
    }
    env["HOME"] = str(cwd)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT if console else None,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    assert proc.stdout is not None and proc.stdin is not None
    source, sink = proc.stdout, proc.stdin
    lines = Lines(source, console=console)

    def stop():
        if proc.poll() is None:
            try:
                if console:
                    sink.write("stop\n")
                sink.close()
            except BrokenPipeError:
                pass
            try:
                proc.wait(timeout=18 if console else 4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=8)
        lines.thread.join(2)
        source.close()
        if not sink.closed:
            sink.close()

    stack.callback(stop)
    return proc, lines


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Minecraft:
    kind = "minecraft"

    def __init__(
        self,
        task: Task,
        team: tuple[str, ...],
        *,
        jar: Path,
        accepted: bool,
        java="java",
        snapshot: Path | None = None,
        reference: dict | None = None,
    ):
        if not accepted:
            raise ValueError("Read the Minecraft EULA and pass --accept-eula only if you agree")
        if not jar.is_file():
            raise ValueError("Supply a local 1.19.2 server JAR using --server-jar")
        if not shutil.which(java) or not shutil.which("node"):
            raise ValueError("Minecraft requires Java 17 and Node.js 22+ on PATH")
        if not (BRIDGE.parent / "node_modules" / "mineflayer").is_dir():
            raise ValueError(
                f"Install the bridge first: npm ci --ignore-scripts --prefix {BRIDGE.parent}"
            )
        self.task = task
        self.team = team
        self.jar = jar.resolve()
        self.java = Path(shutil.which(java)).resolve()
        self.reference = reference
        self.snapshot = snapshot
        self.stack = ExitStack()
        self.receipt: dict = {}
        self.initial: World = {}
        self.serial = 0

    def __enter__(self):
        try:
            self._setup()
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *_):
        self.stack.close()

    def _commands(self, commands):
        self.serial += 1
        tag = f"MW_READY_{self.serial}"
        for c in [*commands, "say " + tag]:
            self.proc.stdin.write(c + "\n")
        self.proc.stdin.flush()
        self.log.get(50, tag)

    def _rpc(self, op, *, timeout=45, **fields):
        self.js.stdin.write(canonical({"op": op, **fields}) + "\n")
        self.js.stdin.flush()
        response = json.loads(self.responses.get(timeout))
        if "error" in response:
            raise RuntimeFailure(response["error"])
        return response["result"]

    def _setup(self):
        root = Path(self.stack.enter_context(tempfile.TemporaryDirectory(prefix="mas-world-")))
        self.js, self.responses = _start(self.stack, ["node", str(BRIDGE.resolve())], root)
        sizes = self._rpc("registry")
        plan = supplies(self.task, self.team, sizes)
        demo = self.task.task_id == "demo"
        if not demo:
            registry = set(self._rpc("blocks"))
            absent = {n for n, _ in self.task.targets.values()} - registry
            if absent != set(plan["unavailable"]) or not absent <= NON_VANILLA:
                raise RuntimeFailure("The Minecraft block registry differs from the campaign")
        if file_sha256(self.jar) != JAR_SHA256:
            raise ValueError("The server JAR must match the pinned Minecraft Java 1.19.2 build")
        if not demo and self.snapshot is not None:
            copy_snapshot(self.snapshot, root / "benchmark")
        self.resources = {
            "unavailable": plan["unavailable"],
            "chests": [ch["position"] for ch in plan["chests"]],
            "initial_chest_items": [] if demo else [[]],
            "crafting_table": None if demo else [-4, 103, -1],
            "furnace": None if demo else [-4, 103, 1],
        }
        port = _port()
        (root / "server.properties").write_text(settings(port, demo), encoding="ascii")
        (root / "eula.txt").write_text("eula=true\n", encoding="ascii")
        self.proc, self.log = _start(
            self.stack,
            [
                str(self.java),
                "-Xms512M",
                "-Xmx3G",
                "-XX:ActiveProcessorCount=4",
                "-jar",
                str(self.jar),
                "nogui",
            ],
            root,
            console=True,
        )
        self.log.get(240, "Done (")
        self._commands(["forceload add -80 -48 48 48"])
        # Connect the checker and players first so that the server has sent the site chunks.
        self._rpc("connect", port=port, team=self.team, timeout=30 * (1 + len(self.team)))
        self._commands(["gamemode spectator build_judge", "tp build_judge -5 103 0"])
        self._commands(site_commands(self.task))
        points = stages(self.task, len(self.team), self.reference)
        commands = []
        if demo:
            commands.extend(
                [
                    "team add builders",
                    "team modify builders collisionRule never",
                    "team join builders @a",
                ]
            )
        for name, point, row in zip(self.team, points, plan["slots"], strict=True):
            commands.extend(player_commands(name, point, row))
        self._commands(commands)
        # Verify the live server's 36 consecutive slots, selection, spawn, game mode and camp.
        probes = checkpoints(self.task, points)
        failures: list[str] = []
        for _ in range(75):
            state = self._rpc(
                "start", selected=[r["selected"] for r in plan["slots"]], probes=list(probes)
            )
            obs = self.observe()
            failures = []
            if not state["survival"]:
                failures.append("game mode")
            if state["slots"] != plan["slots"]:
                failures.append("inventory or selected slot")
            for point, expected, actual in zip(
                probes, probes.values(), state["blocks"], strict=True
            ):
                if expected != actual:
                    failures.append(f"{point} expected {expected}, got {actual}")
            for name, point, slot in zip(self.team, points, plan["slots"], strict=True):
                held = slot["slots"][27 + slot["selected"]]
                if (
                    obs[name]["inventory"] != plan["inventories"][name]
                    or obs[name]["held_item"] != (held[0] if held else None)
                    or tuple(obs[name]["position"]) != point
                ):
                    failures.append(
                        f"{name} at {obs[name]['position']} with {obs[name]['held_item']}"
                    )
            if not failures:
                try:
                    self.initial = self.read()
                except RuntimeFailure as e:
                    if "Unloaded checker chunk" in str(e):
                        failures.append(str(e))
                        continue
                    raise
                self._rpc("clearChanges")
                self.receipt = {
                    "world_source": "demo"
                    if demo
                    else "snapshot"
                    if self.snapshot is not None
                    else "seed",
                    "world_seed": 42 if demo else WORLD_SEED,
                    "server_sha256": JAR_SHA256,
                    "slots_sha256": slot_digest(state["slots"]),
                    "verified_slots": 36 * len(self.team),
                    "selected_hotbars": [row["selected"] for row in state["slots"]],
                    "staging": [list(p) for p in points],
                    "platform": None if demo else list(platform(self.task)),
                    "probes": len(probes),
                    "initial_blocks": len(self.initial),
                    "survival": True,
                }
                return
            time.sleep(0.1)
        raise RuntimeFailure("Native initialization failed: " + ", ".join(failures[:5]))

    def initial_records(self) -> list[dict]:
        return records(self.initial)

    def observe(self) -> dict:
        return self._rpc("observe")

    def local_readbacks(self, positions: list[tuple[int, int, int]]) -> dict:
        return self._rpc("local", positions=positions)

    def act(self, actor, action) -> dict:
        return self._rpc("act", actor=actor, action=action)

    def may_be_complete(self) -> bool:
        # A successful build in a fresh world must have changed at least this many cells.
        return not self.resources["unavailable"] and self._rpc("changed") + len(
            self.initial
        ) >= len(self.task.targets)

    def read(self) -> World:
        return world_from_records(self._rpc("read", bounds=[self.task.low, self.task.high]))
