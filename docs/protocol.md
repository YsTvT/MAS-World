# Evaluation protocol

[Overview](../README.md) · [Minecraft setup](../README.md#run-minecraft-on-an-evaluation-server) · [Reproduction](reproduction.md) · [Pinned data](https://huggingface.co/datasets/YsTuT/MAS-World/tree/42148cd181846a01fc6655b837a23bcd4cc8d41a)

## From a blueprint to an episode

Each test row specifies the goal, a local blueprint, a world offset, a seed and a round limit. The loader adds the offset once, removes `air`, `water` and `lava` from the targets, checks for duplicate scored cells and verifies the count. The original spatial bounds include margins occupied only by liquid. The 71 goals contain between 1,766 and 31,626 scored cells each.

A builder receives a losslessly encoded page of the goal. Each material and facing group contains either `xyz` triples or inclusive `x_runs` of the form `[y,z,x0,x1]`. Both use absolute coordinates. Page indices start at zero. An `observe` action with `target_page` changes the next page for that builder. An optional `target_offset` indexes a coordinate or run within the chosen page. A page change resets the offset to zero unless an explicit offset is supplied. Encoding and decoding every page must recover the full set of targets before a run proceeds.

The runner starts a fresh Java 1.19.2 server on loopback. Test tasks use a pinned snapshot or newly generated terrain with the recorded world seed. They have a task-specific stone-brick platform at y = 102, survival builders and a spectator named `build_judge`. The eight-cell demo uses a flat world. Only setup commands go to the server console. Model output reaches the world through validated Mineflayer actions. The spectator never requests a model decision and never contributes a builder action.

## One team round

1. Read all builders' positions, inventories and nearby blocks. Each policy sees this shared snapshot, the previous round's public tool results, a blueprint page, its private notes and its own inbox.
2. Issue one independent request per builder concurrently. All use the same pre-action snapshot. A slow response can delay the team. In `mas --agents 2 --joint` mode, one request selects both actions from a shared state.
3. Validate one action per builder. The joint format requires exactly `agent_0` and `agent_1` in one JSON object. A malformed pair is rejected as a unit. Execute accepted actions in roster order from Alice through Henry. For example, if two builders claim one empty cell, the second sees an occupied destination. Malformed actions consume the builder's turn and receive feedback.
4. Deliver broadcasts to other builders and direct messages to the intended recipients at the next round. In the general interface a new memory replaces that builder’s notes. Paper profiles merge updated fields into the corresponding private memory. Mark the round complete after all builders' turns have been handled.

SAS has one builder, Alice, and no message channel. MAS uses the first 2, 4 or 8 names in [the roster](../masworld/tasks.py). `--no-messages` disables broadcasts and direct messages while preserving shared observations, tool results and physical handoffs. This distinction matters when interpreting a communication ablation.

## Actions

Return one JSON object from each Chat Completions request. The Python [validator](../masworld/actions.py) and [Mineflayer bridge](../masworld/bridge/client.cjs) define the accepted fields and game behavior.

| `type` | Required fields in addition to `type` | Effect |
| --- | --- | --- |
| `observe` | None | Optionally change `target_page` or `target_offset`. In Minecraft, `item_name`, `radius` and `item_num` request a nearby block scan |
| `move` | `x`, `y`, `z` | Attempt a path ending within three blocks of the destination |
| `place` | `x`, `y`, `z`, `item_name` | Place a held item on a support face. An optional `facing` requests orientation |
| `break` | `x`, `y`, `z` | Dig a reachable block |
| `withdraw`, `deposit` | `item_name`, `item_count` | Transfer items using a chest within four blocks |
| `handoff` | `item_name`, `item_count`, `target_player_name` | Toss items to a teammate within three blocks and check their inventory |
| `inspect_container` | `item_name` | Inspect `inventory`, or a nearby `chest` with optional `position` |
| `equip` | `item_name`, `slot` | Select a tool or equip armor. Slots are `hand`, `head`, `torso`, `legs` or `feet` |
| `use_item_on_block` | `item_name`, `x`, `y`, `z` | Apply an item to a block and check that cell and the one above. For example, use a hoe on dirt |
| `craft` | `item_name`, `count` | Apply an available recipe the requested number of times |
| `talk` | `entity_name`, `message` | Send a short message to one teammate for the next round |
| `wait`, `idle` | `wait` takes `entity_name` and optional `seconds`, `idle` takes no fields | Wait for 1–5 seconds in Minecraft or pass this turn |
| `submit` | None | End a timed run after the current team round. In fixed or matched runs this consumes one turn |

Positions are integer triples. Item and recipe counts are 1–64. Facing `A` accepts any orientation, `N`, `E`, `S` and `W` select directions, and `x`, `y` and `z` select axes. Placement, item use and digging require a destination at or above y = 103 within 4.5 blocks of the builder. Minecraft controls item pickup, collisions, support, tool effects and block state. Read the tool result before planning a repair.

A valid example for one member of the demo team is shown below.

```json
{
  "type": "place",
  "x": -2,
  "y": 103,
  "z": 1,
  "item_name": "stone_bricks",
  "facing": "A",
  "_message": "I am laying the west edge.",
  "_working_memory": {"next_checkpoint": "Check the first row."}
}
```

The optional `_message` is at most 480 characters and requires communication. Optional `_working_memory` replaces the builder's notes in general mode and updates the supplied fields in a paper profile. It accepts `objective`, `next_checkpoint` and `role_agreement` strings of up to 256 characters each, plus `open_issues` with at most four strings of 128 characters each.

## Budgets

| Selection | Termination | Appropriate comparison |
| --- | --- | --- |
| `--seconds T` | Wall time, task round limit, submission, full success or optional call cap | Same amount of elapsed time |
| `--rounds R` | Exactly R team rounds unless the run fails | Same prespecified number of decisions per builder |
| `--match DIR` | Exactly the completed rounds of a timed two-builder reference | Same decisions per builder for this model and blueprint |

Use [the archived campaign profiles](reproduction.md) to select `--paper-budget wall2h` (1, 4 or 8 builders), `wall6h` (2 builders) or `matched` (4 or 8 builders). The last profile reads an archived round count for each model and blueprint.

Without an explicit budget, the runner uses 7,200 seconds. The task's timed round ceiling is the next multiple of 32 at or above `max(256, scored_blocks + 64)`. Server setup and terminal scoring are outside the timer. The deadline prevents new requests and dispatches. An in-flight network call or game action may finish later. Actions already applied during a partial round remain in the terminal world. The trace marks such a round incomplete and excludes it from the reference count.

`--max-calls` caps logical requests for the entire team per task. It never starts a partial batch. A fixed or matched budget must fit within the cap. A round with N independent builders costs N requests, so 30 rounds mean 60, 120 and 240 requests for 2, 4 and 8 builders. `--request-timeout` bounds individual network operations and defaults to 600 seconds. A provider may bill failed requests or omit token usage. The reported token totals cover only responses with usage fields.

The general `--match` mode requires an evaluated, timed reference with two independent builders, the same world source and a positive round count. The runner checks the model identifier, task, seed, goal fingerprint, data revision, software version, world type, communication and output token limit. Keep the served weights and inference settings constant as well. The runner cannot detect a change behind a model alias.

## Benchmark runs

First follow [the installation and Minecraft steps](../README.md#run-minecraft-on-an-evaluation-server). Set `MASWORLD_SERVER_JAR`, `MASWORLD_BASE_URL` and `MODEL` in the same shell. Supply `MASWORLD_API_KEY` securely for an HTTPS service or `MASWORLD_LOCAL_KEY` if your loopback server needs authentication. Never put a credential into a URL. HTTPS providers receive the prompt, including task content, and may charge for each request.

The following commands are **plans**. Add `--execute` before the standalone `--` only when ready to run. The scripts check data and existing outputs before issuing the first request. Use a separate output root per model and condition.

```bash
# One builder and two builders on a small range
python examples/sweep.py --first 398 --last 400 --root runs/solo-6h -- \
  sas --model "$MODEL" --seconds 21600 --accept-eula
python examples/sweep.py --first 398 --last 400 --root runs/pair-6h -- \
  mas --agents 2 --model "$MODEL" --seconds 21600 --accept-eula

# Give four and eight builders the same two hours
for n in 4 8; do
  python examples/sweep.py --first 398 --last 400 --root "runs/time-$n" -- \
    mas --agents "$n" --model "$MODEL" --seconds 7200 --accept-eula
done

# Plan these runs once the corresponding two-builder references exist
for n in 4 8; do
  python examples/sweep.py --first 398 --last 400 --root "runs/rounds-$n" \
    --references runs/pair-6h -- \
    mas --agents "$n" --model "$MODEL" --accept-eula
done
```

Omit the range to use all 71 tasks. The script runs one task at a time. Each has its own directory and fresh world. Rerunning the same command reuses a completed task only after checking the recorded condition and rescoring its terminal snapshot. Preserve a failed directory outside the sweep root before retrying that task. Recovery operates at task boundaries.

## Scoring

The observer scans the entire inclusive build volume. A missing chunk is a runtime error. The checker scores the terminal snapshot independently of action acknowledgements.

- **BHR** is the number of target cells with the requested material and any required orientation, divided by the number of scored cells. Additional blocks outside the target set do not directly lower BHR.
- **VHR** uses five orthographic views from above, east, west, south and north. For each ray occupied in the goal, compare the first visible material in the goal and the world. Depth and orientation do not affect this comparison. A wrong material in front of a correct target can hide it. Average the hit rates of the five views equally.
- **Strict success** requires both scores to equal 1. Each evaluated blueprint contributes equal weight to the macro averages. Keep coverage and the number of evaluated tasks alongside the scores.

For a check independent of any controller, `python examples/visible_shell.py` retains only the frontmost targets of the five projections. On task 426 this keeps 1,693 of 2,795 cells. Across all 71 tasks, macro BHR is 44.96% and macro VHR is 100%.

```bash
masworld rescore runs/time-4/398
masworld summarize runs/time-4/* --expected 3
```

Use `--expected 71` for the full test split. Do not pool models or roster sizes. The summary rejects repeated task IDs and incompatible conditions. A failed server, transport or checker leaves an `unassessed` result with no score. Missing tasks lower coverage. A malformed model action during an otherwise valid run is part of the measured behavior.

## Runtime limits

The runtime verifies all inventories before the first model request. The [reproduction guide](reproduction.md) describes the two world sources, the exact reference files and the limits on numerical replication. Report the runtime you used when comparing scores.

- The runner restores 36 recorded slots per builder, including the selected hotbar slot. Alice retains her recorded share in SAS. Splitting the pair’s inventories for four or eight preserves the team’s total starter stock. A single empty chest is available for transfers. See [resources.py](../masworld/resources.py).
- Vanilla Java 1.19.2 lacks 14 block names used by 3,454 target positions in 16 tasks. These targets remain in the blueprint and denominator. Use `masworld data verify --split test` to list the affected cell count by task. The runner lists absent materials in `masworld inspect TASK` and `result.json`. No replacement blocks or artificial score credit are applied.
- Some in-game states require growth, activation, orientation or interaction beyond a direct item placement. The action set does not guarantee every target state can be produced. A drop can be collected by the wrong player. Some blocks may change after a successful action. Use the observer's final world for scoring.
- The Python grid is a small protocol fixture. It omits physical navigation, gravity, crafting, range and placement rules. Keep grid outputs separate from Minecraft results.
- Offline-mode game authentication is used only on loopback. Use a trusted local machine and a trusted server JAR. The runner starts a Java process with a maximum heap of 3 GiB plus a Node process for the builders.

## Training data

`masworld data fetch` downloads the three Parquet files. The SFT table contains 377 episodes, with separate training and validation episodes on the same set of 100 goals. The `messages` column ends in a JSON label for `agent_0` and `agent_1`. The `loss_weight` column balances tasks. The RL file contains task definitions with 2, 4, 8 or 12 connected blocks. It supplies no precomputed rollout rewards.

Use [training_data.py](../examples/training_data.py) for the pinned local files. If you prefer the optional Hugging Face `datasets` library, install it separately and use its named configurations.

```python
from datasets import load_dataset

repo = "YsTuT/MAS-World"
revision = "42148cd181846a01fc6655b837a23bcd4cc8d41a"
test = load_dataset(repo, "test", split="test", revision=revision)
sft = load_dataset(repo, "sft", split="examples", revision=revision)
rl = load_dataset(repo, "rl", split="train", revision=revision)
train = sft.filter(lambda row: row["split"] == "train")
valid = sft.filter(lambda row: row["split"] == "validation")
assert (len(test), len(train), len(valid), len(rl)) == (71, 2586, 954, 120)
```

Keep the evaluation tasks held out. A teacher's joint label requires an adapter for independent builders. Each evaluation policy returns only its own action.

## Writing a policy

A policy implements `decide(state, timeout)` and returns a `Reply` containing a JSON action. Calls to the same policy object may execute concurrently. Keep any extra state separate per builder. The runner handles the per-builder memory and inbox in [runner.py](../masworld/runner.py). Try this example in an empty output path.

```python
from pathlib import Path

from masworld.grid import Grid
from masworld.policies import Reply
from masworld.runner import Budget, run
from masworld.tasks import NAMES, demo


class InspectOnly:
    name = "inspect-only"

    def decide(self, state, timeout):
        assert state["self"] in state["observations"]
        return Reply('{"type":"observe"}')


task = demo()
result = run(task, Grid(task, NAMES[:2]), InspectOnly(), Budget(rounds=1), Path("runs/custom"))
assert result["calls"] == 2 and result["checks"]["matched_blocks"] == 0
```

To run in-game, replace `Grid` with `Minecraft` from [minecraft.py](../masworld/minecraft.py) and pass the local server JAR and EULA agreement. A custom policy can use [the default prompt](../masworld/policies.py) as a starting point.

## Verification

Run these commands from the repository root. The first group works without a game server or model service.

```bash
python -m pip install -e '.[reference,dev]'
python -m pytest -q -m 'not data and not live'
ruff check masworld examples tests
ruff format --check masworld examples tests
mypy masworld examples
node --check masworld/bridge/client.cjs
```

The next group uses the downloaded data and installed Node dependencies. It validates the full task table, registry, inventory totals, compression, SFT episode boundaries and RL joins.

```bash
masworld data fetch
masworld tokenizer fetch
npm ci --ignore-scripts --prefix masworld/bridge
export MASWORLD_DATA="$PWD/data"
export MASWORLD_TOKENIZER="$PWD/data/qwen-tokenizer"
python -m pytest -q -m 'not live'
```

The following opt-in tests start local Minecraft servers. Set `MASWORLD_SERVER_JAR` first and set `MASWORLD_EULA=accepted` only after accepting the [Minecraft EULA](https://www.minecraft.net/eula). The Chat Completions stub listens on loopback and uses no paid model.

```bash
MASWORLD_EULA=accepted MASWORLD_LIVE=1 python -m pytest -q -m live
```

For a longer release check, start each of the 71 goals once, cycling through the roster sizes. For all 284 task–roster combinations, replace `MASWORLD_ALL_TASKS=1` with `MASWORLD_ALL_ROSTERS=1`. Each case tests one observation round and terminal rescoring. These checks do not measure model performance.

```bash
MASWORLD_EULA=accepted MASWORLD_LIVE=1 MASWORLD_ALL_TASKS=1 \
  python -m pytest -q tests/test_minecraft.py -k real_spawn_and_chat
```
