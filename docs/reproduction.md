# Reproducing MAS-World

[Quick start](../README.md#quick-start) · [Evaluation protocol](protocol.md) · [Team size and accuracy](../README.md#team-size-and-accuracy) · [Hugging Face](https://huggingface.co/datasets/YsTuT/MAS-World)

There are three separate checks. The first recovers the reported means without a game or a model. The second verifies what each builder sees when the game starts. The third creates new trajectories. Use a server with enough memory for Java and Node for the last two.

## 1. Recompute archived scores

Run from the checkout with Python 3.10 or newer.

```bash
python3 -m masworld reproduce --table scaling
python3 -m masworld reproduce --table main
```

These commands work offline. Each archived record contains the completed round count, BHR in percent and VHR in percent. The [scaling archive](../masworld/assets/attribution.json) is indexed by model, task ID and condition. The [main archive](../masworld/assets/main.json) contains additional groups. The verifier checks file digests, score ranges, integer BHR numerators, task identities, and pairing of the two-, four- and eight-builder round counts. It computes means and paired differences before rounding.

The team-size analysis covers 3 models × 71 blueprints × 6 conditions, or 1,278 terminal records. Each row below averages 213 model–blueprint pairs.

| Condition | Builders | Budget | BHR (%) | VHR (%) |
| --- | ---: | --- | ---: | ---: |
| `time1` | 1 | 2 hours | 2.43 | 3.45 |
| `time4` | 4 | 2 hours | 0.97 | 2.23 |
| `time8` | 8 | 2 hours | 0.70 | 1.88 |
| `match2` | 2 | 6 hours, supplies the reference round count | 3.17 | 3.93 |
| `match4` | 4 | same completed rounds as the associated `match2` episode | 2.48 | 4.15 |
| `match8` | 8 | same completed rounds as the associated `match2` episode | 2.60 | 4.59 |

The two-builder reference averaged 82.93 rounds. The other teams use each episode's own round count. No team receives a fixed allowance of 83 rounds. The two-builder reference belongs to the six-hour study and cannot serve as a two-hour baseline. A fixed number of team rounds gives each builder the same number of action opportunities. Larger teams still make more model calls.

**Main results.** Inspect `original_n`, `hours`, `controller` and `full_two_hour_cohort` before comparing any pair. The available records include incomplete runs and six-hour groups. The six-hour Astra–Sol comparison uses the intersection of their task IDs. `unverified_table_3_groups` lists published rows for which a matching per-task archive could not be verified. These rows are never inferred from another time budget. An archived score can establish an aggregate without establishing who placed any particular block.

## 2. Verify the environment

Install the editable package and fetch the three pinned files from [Hugging Face](https://huggingface.co/datasets/YsTuT/MAS-World/tree/42148cd181846a01fc6655b837a23bcd4cc8d41a).

```bash
python -m pip install -e '.[reference]'
masworld data fetch
masworld data verify
masworld reproduce --data data
masworld plan --task 426 --agents 8 --model qwen4-max --paper-budget matched
```

`reproduce --data data` verifies all 71 goal fingerprints and seeds, the 284 task–roster inventory layouts, and all 1,278 staging selections. `plan` displays the requested budget and spawn points. Neither command starts a model or a game server.

**Server and world.** Supply the vanilla Minecraft Java Edition 1.19.2 server JAR. Before starting the server, the runner checks that the file matches the build used in the study. Use Java 17, Node.js 22 or later and the committed npm lockfile. The original game seed is `4213952144157480275`. Each task also carries its own evaluation seed. The two seeds have different purposes.

| World source in `result.json` | How to select it | What is restored |
| --- | --- | --- |
| `snapshot` | Set `MASWORLD_SNAPSHOT` or pass `--snapshot` pointing to the original world folder | A fresh copy of the [14 pinned map files](../masworld/assets/snapshot.json) after every hash matches |
| `seed` | Omit the snapshot option and unset `MASWORLD_SNAPSHOT` | A newly generated world from the original seed, with the same construction setup |
| `demo` | Use the built-in task | A flat, eight-cell example for checking the installation |

A seed cannot reconstruct arbitrary edits already present in a saved world. With a supplied snapshot the runner fails on missing or changed files, without falling back to regeneration. The server JAR and saved world must be obtained separately. The repository includes neither. Keep snapshot and seed runs separate.

After reading and accepting the [Minecraft EULA](https://www.minecraft.net/eula), use the following commands on the machine running the benchmark. They use zero model calls.

```bash
npm ci --ignore-scripts --prefix masworld/bridge
export MASWORLD_SERVER_JAR=/absolute/path/to/server-1.19.2.jar
# Optional for holders of the archived map
# export MASWORLD_SNAPSHOT=/absolute/path/to/original/world
masworld check-env --task 399 --agents 1 --accept-eula
masworld check-env --task 426 --agents 4 --accept-eula \
  --model qwen4-max --paper-budget matched
```

Each builder starts in survival mode with 36 inventory slots. SAS restores Alice's inventory. Two builders use the recorded inventories for Alice and Bob. Each doubling splits those stacks in place, alternating the extra item on odd stacks and preserving the team's total supplies. The central chest starts empty. The builder positions, selected slots, tools, platform, workstation blocks and live registry are checked before inference. The checker reads the initial region because some worlds already contain target materials. For instance, oak leaves can disappear between reads. The runner retains normal game updates on test tasks.

Save the observed cells in the scoring volume before the first action, then compare another start against them. Changing the roster or world source is allowed when the goal fingerprint stays the same. The comparison checks both block identity and orientation.

```bash
masworld check-env --task 468 --agents 2 --accept-eula --save-start start-468.json
masworld check-env --task 468 --agents 8 --accept-eula --compare-start start-468.json
```

`start_comparison` lists the number of changed cells and the material and facing transitions. A matching volume alone cannot establish identical terrain outside that region. Existing files are protected. Use a fresh output name or compare to an evaluated run's `initial_world.json`.

### The 16 affected blueprints

Fourteen names in the original targets have no block entry in the vanilla 1.19.2 registry. They occur at 3,454 of 334,350 scored positions across 16 blueprints. The game can start and the checker can still award partial credit. For example, task 399 retains all 1,766 targets, including 499 with absent names. The default score retains all 71 tasks and every original target. Names are never aliased to an easier material. VHR uses the original five projections, so the effect on VHR depends on visibility.

```bash
masworld inspect 399
masworld data verify --split test
masworld reproduce --table scaling --registry-only
```

The last command is a separate sensitivity analysis. It selects 55 entire tasks whose names are in the registry. It does not modify the targets, replay a policy or prove that every required block state is obtainable in survival mode.

## 3. Generate new trajectories

`--paper-budget` selects a recorded condition for `qwen4-max`, `deepseek-v4-pro-0813` or `glm-5.3`. The profile uses the archived role instructions, public blueprint windows, bounded recent actions, local block observations, private notes, and a one-round mailbox. It never includes historical scores or the terminal world in model inputs. The tokenizer is loaded from verified JSON files with no model weights or executable model code.

```bash
masworld tokenizer fetch
masworld tokenizer verify
export MASWORLD_BASE_URL="http://127.0.0.1:8000/v1"
export MODEL="qwen4-max"
# Inspect the complete plan without API calls
python examples/sweep.py --root runs/round8 -- \
  mas --agents 8 --model "$MODEL" --paper-budget matched --accept-eula
```

Use the URL of a compatible server you control. For a remote endpoint, use HTTPS and inject `MASWORLD_API_KEY` through the process environment. For local services use `MASWORLD_LOCAL_KEY` only when required. A model name alone cannot guarantee a particular set of weights or service version.

The following commands send requests. A remote endpoint can charge for every request. To try a small custom budget first, follow the [single-task example](../README.md#run-one-held-out-task). A paper profile disallows an additional call cap because it would truncate the episode.

```bash
masworld sas --model "$MODEL" --task 426 --paper-budget wall2h --accept-eula --out runs/time1
masworld mas --model "$MODEL" --task 426 --agents 4 --paper-budget wall2h --accept-eula --out runs/time4
masworld mas --model "$MODEL" --task 426 --agents 8 --paper-budget wall2h --accept-eula --out runs/time8
masworld mas --model "$MODEL" --task 426 --agents 2 --paper-budget wall6h --accept-eula --out runs/pair6h
masworld mas --model "$MODEL" --task 426 --agents 4 --paper-budget matched --accept-eula --out runs/matched4
masworld mas --model "$MODEL" --task 426 --agents 8 --paper-budget matched --accept-eula --out runs/matched8
masworld rescore runs/matched8
```

`matched` reads the archived two-builder round count for this exact task and model, even if you have also produced a new pair run. To anchor a separate comparison to your own timed run, omit `--paper-budget` on all three jobs and pass `--match DIR` to the four- and eight-builder jobs. To run a full paper cohort, add `--execute` before `--` in the sweep command and use a new output root per condition.

**Transport and context.** `standard` uses the selected Chat Completions service. `--transport bailian` opts into streaming and the campaign's provider options for compatible endpoints. The original two-builder reference used a different gateway. For that condition, standard is the portable option. The reference tokenizer counts up to 32,768 tokens per role input and 2,048 visible output tokens. The provider's internal allowance can differ. The runner discards reasoning fields, refuses truncated decisions and tracks provider usage separately. Keep the endpoint, served revision, transport and available runtime versions with the results.

**Limits on numerical replication.** These commands exercise a portable implementation of the protocol. Provider changes, inference randomness, server timing, game pathfinding, prompt packing and observation timing can change the trajectory. The reference records establish reported aggregates for covered groups. New runs are independent measurements. The repository does not include hosted model weights, internal gateways, original full traces or trained adapters. `--joint` is available for supplying a two-builder checkpoint on a compatible endpoint with a custom budget. Its action format alone does not recover the original training procedure.

## Audit files

For each evaluated Minecraft run, `initial_world.json` and `world.json` record the cells seen by the observer. `masworld rescore DIR` recomputes the scores of both states and checks them against `result.json`. An interrupted attempt with no terminal measurement stays unassessed. Store prompt traces privately if you opt into `--trace-prompts`. No live scores are sent back to the model.
