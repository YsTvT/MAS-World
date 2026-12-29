<p align="center">
  <a href="https://masbench-project.netlify.app/"><img src="docs/assets/mas-world.webp" width="100%" alt="MAS-World: Benchmarking Long-Horizon Multi-Agent Systems in a Shared Game World. The estate on the right is blueprint 468, with 31,626 target blocks."></a>
</p>

<p align="center">
  <a href="https://masbench-project.netlify.app/"><img src="docs/assets/project.svg" alt="Project page"></a>
  <a href="https://huggingface.co/datasets/YsTuT/MAS-World"><img src="docs/assets/dataset.svg" alt="Hugging Face dataset"></a>
  <a href="https://masbench-project.netlify.app/#leaderboard"><img src="docs/assets/leaderboard.svg" alt="Leaderboard"></a>
  <a href="https://masbench-project.netlify.app/#demos"><img src="docs/assets/demos.svg" alt="Watch demos"></a>
  <a href="docs/guide.zh-CN.md"><img src="docs/assets/guide.svg" alt="中文教程"></a>
</p>

**MAS-World** evaluates how language agents collaborate on long-horizon construction tasks in Minecraft. Builders share a blueprint and a limited supply of materials. One builder can seal off a route a teammate still needs, so teams must coordinate the order of construction, pass supplies and repair mistakes.

Run a **multi-agent system (MAS)** with 2, 4 or 8 builders, or a **single-agent system (SAS)** with one builder and no communication. Both use the same **71 held-out blueprints**. An independent observer scores the final structure, including blocks hidden behind walls.

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#scoring">Scoring</a> ·
  <a href="#team-size-and-accuracy">Results</a> ·
  <a href="#data">Data</a> ·
  <a href="#run-minecraft-on-an-evaluation-server">Minecraft</a> ·
  <a href="docs/reproduction.md">Reproduction</a> ·
  <a href="#citation">Citation</a>
</p>

## Quick start

With **Python 3.10+**, try both paths on an eight-block grid. The scripted builders need no packages, Minecraft server, model or API key.

```bash
git clone https://github.com/YsTvT/MAS-World.git
cd MAS-World
python3 -m masworld sas --rounds 8 --out runs/solo
python3 -m masworld mas --agents 2 --rounds 4 --out runs/pair
python3 -m masworld mas --agents 4 --rounds 2 --out runs/four
python3 -m masworld mas --agents 8 --rounds 1 --out runs/eight
python3 -m masworld rescore runs/pair
```

Each demo gives the team eight decisions in total. All four should match **8 of 8 blocks**, and the last command should return `"verified": true`. Use a fresh `--out` directory on each run. Grid scores only check the installation.

<details>
<summary><b>Controllers and communication</b></summary>

| Mode | Builders | Model calls per round | Communication |
| --- | ---: | ---: | --- |
| `sas` | 1 | 1 | Off |
| `mas --agents N` | 2, 4 or 8 | N | Teammates receive messages next round |
| `mas --agents N --no-messages` | 2, 4 or 8 | N | Messages off, handoffs enabled |
| `mas --agents 2 --joint` | 2 | 1 | One controller, no messages |

Independent builders decide in parallel. Minecraft executes their actions in roster order, so two builders can compete for the same position. The joint controller requires a model and a custom budget. See the [round protocol](docs/protocol.md#one-team-round) and [action reference](docs/protocol.md#actions).

</details>

## Scoring

**Block hit rate (BHR)** measures the fraction of target positions with the correct material and orientation where specified. **View hit rate (VHR)** measures how often the first visible material matches the blueprint, averaged equally over the top and four side views.

![Tower, task 463. The 11,284 target blocks consist of 3,272 blocks visible in at least one of the five views and 8,012 hidden blocks.](docs/assets/five-views.webp)

The tower (task 463) can match all five views with **8,012 blocks missing**. Keeping only its visible shell gives **100% VHR and 29.00% BHR**. Across all 71 blueprints, this [geometry check](examples/visible_shell.py) gives 100% VHR and 44.96% mean BHR. The tower and the estate in the banner are rendered from [test blueprints](#data), independent of any model run.

## Team size and accuracy

**With two hours to build**, teams of eight completed fewer rounds than teams of four and scored lower on both metrics. **With rounds matched**, doubling the team from four to eight raised VHR by 0.43 percentage points and BHR by 0.12 points, computed from the unrounded paired scores.

| Budget | Builders | Mean rounds | BHR (%) | VHR (%) |
| :--- | ---: | ---: | ---: | ---: |
| Two hours | 1 | 142.34 | **2.43** | **3.45** |
| Two hours | 4 | 26.75 | 0.97 | 2.23 |
| Two hours | 8 | 19.46 | 0.70 | 1.88 |
| Six-hour reference | 2 | 82.93 | **3.17** | 3.93 |
| Matched rounds | 4 | 82.93 | 2.48 | 4.15 |
| Matched rounds | 8 | 82.93 | 2.60 | **4.59** |

Each row averages the same **213 model–blueprint pairs** across Qwen4-Max, DeepSeek-V4-Pro and GLM-5.3. For each pair, the four- and eight-builder runs in the last two rows match the number of rounds completed by the two-builder reference. Matching rounds gives each builder the same number of decisions. An eight-builder team still makes twice as many model calls as a four-builder team.

Recompute these means offline from [1,278 archived records](masworld/assets/attribution.json). The [reproduction guide](docs/reproduction.md#1-recompute-archived-scores) explains coverage and time limits for the separate main-study report.

```bash
python3 -m masworld reproduce --table scaling
python3 -m masworld reproduce --table main
```

## Data

The [Hugging Face dataset](https://huggingface.co/datasets/YsTuT/MAS-World) includes **334,350 scored positions** across the evaluation tasks. The training tasks contain 2 to 12 blocks each.

| File | Rows | Contents |
| :--- | ---: | :--- |
| [test.parquet](https://huggingface.co/datasets/YsTuT/MAS-World/blob/main/test.parquet) | 71 | Blueprints 398–468, seeds, world offsets and round limits |
| [sft.parquet](https://huggingface.co/datasets/YsTuT/MAS-World/blob/main/sft.parquet) | 3,540 | Joint action examples for two builders, split into 2,586 training and 954 validation rows |
| [rl.parquet](https://huggingface.co/datasets/YsTuT/MAS-World/blob/main/rl.parquet) | 120 | Construction tasks for online reinforcement learning |

From the repository root on macOS or Linux, install the data reader and verify the [pinned revision](https://huggingface.co/datasets/YsTuT/MAS-World/tree/42148cd181846a01fc6655b837a23bcd4cc8d41a).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data]'
masworld data fetch
masworld data verify
masworld inspect 468
python examples/visible_shell.py
```

For evaluation only, add `--split test` to both `data fetch` and `data verify`. The downloader checks each file's SHA-256 digest. Run [`python examples/training_data.py`](examples/training_data.py) with all three files to read a teacher action and its [training task](docs/protocol.md#training-data). The repository provides evaluation runners and data readers. It excludes training jobs and model weights.

## Run Minecraft on an evaluation server

Complete the [data setup](#data) on the server. Install **Java 17**, **Node.js 22+** and npm. Supply your own **Minecraft Java Edition 1.19.2** server JAR. Review the [Minecraft EULA](https://www.minecraft.net/eula) and use `--accept-eula` only if you agree.

```bash
npm ci --ignore-scripts --prefix masworld/bridge
export MASWORLD_SERVER_JAR="/absolute/path/to/server-1.19.2.jar"
masworld mas --agents 2 --world minecraft --accept-eula \
  --rounds 4 --out runs/minecraft-demo
masworld rescore runs/minecraft-demo
```

This runs the eight-block demo in survival mode with Mineflayer. The server listens on `127.0.0.1`. The runner removes the temporary world on exit. Expect eight matches from the observer.

<details>
<summary><b>Check a test environment without calling a model</b></summary>

```bash
masworld plan --task 426 --agents 4 --paper-budget matched --model qwen4-max
masworld check-env --task 399 --agents 2 --accept-eula
```

The first command prints a plan. The second starts a disposable world and checks the inventory, spawn layout, workstations and platform. If you have the archived world, set `MASWORLD_SNAPSHOT` to its directory. The runner verifies the files before copying them. Otherwise it generates terrain from the original seed and records `world_source=seed`. [Keep these world sources separate](docs/reproduction.md#2-verify-the-environment).

</details>

**Version compatibility.** Vanilla 1.19.2 lacks 14 block names used by [16 of the 71 blueprints](docs/reproduction.md#the-16-affected-blueprints). These tasks still run. All 3,454 affected target positions remain in the denominator.

### Run one held-out task

Point the runner at an OpenAI-compatible Chat Completions endpoint. The commands below request one action per builder. For a remote service, use HTTPS and supply `MASWORLD_API_KEY` through the environment. Remote calls may incur charges.

```bash
export MASWORLD_BASE_URL="http://127.0.0.1:8000/v1"
export MODEL="your-served-model"

masworld sas --task 398 --model "$MODEL" --accept-eula \
  --rounds 1 --max-calls 1 --out runs/sas-398
masworld mas --agents 2 --task 398 --model "$MODEL" --accept-eula \
  --rounds 1 --max-calls 2 --out runs/mas-398
masworld rescore runs/mas-398
```

A test task defaults to Minecraft. Use `--world grid` for controller debugging. For full evaluations, follow the [benchmark sweep](docs/protocol.md#benchmark-runs) or the [archived budget profiles](docs/reproduction.md#3-generate-new-trajectories).

<details>
<summary><b>Compare time and round budgets on the scripted grid</b></summary>

```bash
# Equal wall time
masworld mas --agents 4 --seconds 7200 --out runs/time4
masworld mas --agents 8 --seconds 7200 --out runs/time8

# Equal rounds per builder, using your own two-builder reference
masworld mas --agents 2 --seconds 21600 --out runs/reference
masworld mas --agents 4 --match runs/reference --out runs/match4
masworld mas --agents 8 --match runs/reference --out runs/match8
```

One [team round](docs/protocol.md#budgets) gives each builder one decision. The scripted demo ends as soon as it completes the target in timed mode.

</details>

<details>
<summary><b>Inspect traces and verify a score</b></summary>

| Output | What to inspect |
| :--- | :--- |
| `result.json` | Condition, completed rounds, calls, reported tokens and final scores |
| `trace.jsonl` | Actions and feedback for each attempted round. Raw prompts and completions require `--trace-prompts` |
| `world.json` | Terminal block snapshot for rescoring. Minecraft also saves `initial_world.json` |

Use `masworld summarize runs/mas-398 --expected 71` to report coverage. Aggregate one condition at a time. Episodes without a terminal measurement stay out of the means. See the [scoring rules](docs/protocol.md#scoring).

</details>

<details>
<summary><b>Implement and test a policy</b></summary>

Start with the [policy interface](docs/protocol.md#writing-a-policy) and the [integration checks](docs/protocol.md#verification).

```bash
python -m pip install -e '.[reference,dev]'
python -m pytest -q -m 'not live and not data'
ruff check masworld tests examples
ruff format --check masworld tests examples
mypy masworld examples
```

</details>

## Citation

To cite the evaluation software, include the version or commit used for your results.

```bibtex
@misc{masworld2026,
  title  = {{MAS-World}: Benchmarking Long-Horizon Multi-Agent Systems in a Shared Game World},
  author = {{MAS-World contributors}},
  year   = {2026},
  note   = {Evaluation software, version 0.2.0},
  url    = {https://github.com/YsTvT/MAS-World}
}
```

## License

The code is available under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Dataset and third-party terms apply separately. This independent research project is unaffiliated with Mojang or Microsoft.
