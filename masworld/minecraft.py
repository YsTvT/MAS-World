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
from .resources import spawn, supplies
from .tasks import Task, World, material, world_from_records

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


def _settings(port, seed):
    return f"""server-ip=127.0.0.1
server-port={port}
level-seed={seed}
level-type=minecraft\\:flat
level-name=benchmark
generate-structures=false
online-mode=false
enforce-secure-profile=false
spawn-protection=0
spawn-monsters=false
spawn-animals=false
spawn-npcs=false
difficulty=peaceful
gamemode=survival
pvp=false
enable-command-block=false
enable-rcon=false
enable-query=false
allow-flight=true
max-players=12
view-distance=6
simulation-distance=5
network-compression-threshold=256
sync-chunk-writes=false
"""


class Minecraft:
    kind = "minecraft"

    def __init__(
        self, task: Task, team: tuple[str, ...], *, jar: Path, accepted: bool, java="java"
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
        self.stack = ExitStack()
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
        self.resources = {
            "unavailable": plan["unavailable"],
            "chests": [ch["position"] for ch in plan["chests"]],
            "initial_chest_items": [sorted({k for k, _ in ch["stacks"]}) for ch in plan["chests"]],
            "crafting_table": [-4, 103, 1],
        }
        port = _port()
        (root / "server.properties").write_text(_settings(port, self.task.seed), encoding="ascii")
        (root / "eula.txt").write_text("eula=true\n", encoding="ascii")
        self.proc, self.log = _start(
            self.stack,
            [
                str(self.java),
                "-Xms512M",
                "-Xmx2G",
                "-XX:ActiveProcessorCount=4",
                "-jar",
                str(self.jar),
                "nogui",
            ],
            root,
            console=True,
        )
        self.log.get(180, "Done (")
        self._commands(
            [
                "gamerule doDaylightCycle false",
                "gamerule doWeatherCycle false",
                "gamerule randomTickSpeed 0",
                "gamerule doMobSpawning false",
                "gamerule spawnRadius 0",
                "gamerule keepInventory true",
                "time set day",
                "forceload add -77 -33 17 33",
                "fill -77 102 -33 17 102 33 minecraft:stone",
                "setworldspawn -6 103 0",
                "setblock -4 103 1 minecraft:crafting_table",
            ]
        )
        commands = []
        for chest in plan["chests"]:
            x, y, z = chest["position"]
            stacks = []
            for index, (item, count) in enumerate(chest["stacks"]):
                material(item)
                stacks.append(f'{{Slot:{index}b,id:"minecraft:{item}",Count:{count}b}}')
            commands.append(
                f"setblock {x} {y} {z} minecraft:chest" + "{Items:[" + ",".join(stacks) + "]}"
            )
        if commands:
            self._commands(commands)
        self._rpc("connect", port=port, team=self.team, timeout=30 * (1 + len(self.team)))
        center = [(a + b) // 2 for a, b in zip(self.task.low, self.task.high, strict=True)]
        commands = [
            "team add builders",
            "team modify builders collisionRule never",
            "team join builders @a",
            "gamemode spectator MWChecker",
            f"tp MWChecker {center[0]} {center[1] + 6} {center[2]}",
        ]
        for i, name in enumerate(self.team):
            x, y, z = spawn(self.task, i)
            commands.extend([f"tp {name} {x + 0.5} {y} {z + 0.5}", f"clear {name}"])
            for j, (item, count) in enumerate(plan["inventories"][name].items()):
                material(item)
                slot = f"hotbar.{j}" if j < 9 else f"inventory.{j - 9}"
                commands.append(f"item replace entity {name} {slot} with minecraft:{item} {count}")
        self._commands(commands)
        # The console ack comes before client-side inventory packets and chunk delivery.
        for _ in range(60):
            time.sleep(0.2)
            obs = self.observe()
            if all(
                obs[n]["inventory"] == plan["inventories"][n]
                and tuple(obs[n]["position"]) == spawn(self.task, i)
                for i, n in enumerate(self.team)
            ):
                try:
                    if self.read():
                        raise RuntimeFailure("Initial build volume must be empty")
                except RuntimeFailure as e:
                    if "Unloaded checker chunk" in str(e):
                        continue
                    raise
                return
        raise RuntimeFailure("Spawn, inventory or checker chunks did not stabilize")

    def observe(self) -> dict:
        return self._rpc("observe")

    def act(self, actor, action) -> dict:
        return self._rpc("act", actor=actor, action=action)

    def may_be_complete(self) -> bool:
        # A successful build in a fresh world must have changed at least this many cells.
        return not self.resources["unavailable"] and self._rpc("changed") >= len(self.task.targets)

    def read(self) -> World:
        return world_from_records(self._rpc("read", bounds=[self.task.low, self.task.high]))
