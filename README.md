<p align="center">
  <a href="https://masbench-project.netlify.app/"><img src="docs/assets/mas-world.webp" width="100%" alt="MAS-World. Benchmarking Long-Horizon Multi-Agent Systems in a Shared Game World. Blueprint 468 is an estate with 31,626 target blocks."></a>
</p>

<p align="center">
  <a href="https://masbench-project.netlify.app/"><img src="docs/assets/project.svg" alt="Project page"></a>
  <a href="https://huggingface.co/datasets/YsTuT/MAS-World"><img src="docs/assets/dataset.svg" alt="Hugging Face dataset"></a>
  <a href="https://masbench-project.netlify.app/#leaderboard"><img src="docs/assets/leaderboard.svg" alt="Leaderboard"></a>
  <a href="https://masbench-project.netlify.app/#demos"><img src="docs/assets/demos.svg" alt="Watch demos"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#scoring">Scoring</a> &nbsp;·&nbsp;
  <a href="#team-size-and-accuracy">Results</a> &nbsp;·&nbsp;
  <a href="#data">Data</a> &nbsp;·&nbsp;
  <a href="#run-minecraft-on-an-evaluation-server">Minecraft</a> &nbsp;·&nbsp;
  <a href="docs/reproduction.md">Reproduction</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

**MAS-World** tests how well language agents build together in Minecraft. Builders share a blueprint, a limited stock of materials and a workspace. Closing a wall too early can block a teammate’s route to the interior, so builders must coordinate both the order of construction and the division of labor.

Compare a **multi-agent system (MAS)** of 2, 4 or 8 builders with a **single-agent system (SAS)** working alone on the same **71 held-out blueprints**. An [independent observer](docs/protocol.md#scoring) checks the final structure from five directions and block by block.

## Quick start

Try both controllers on an eight-block grid with **Python 3.10+**. The scripted demo runs offline with the standard library.

```bash
git clone https://github.com/YsTvT/MAS-World.git
cd MAS-World
python3 -m masworld sas --rounds 8 --out runs/solo
python3 -m masworld mas --agents 2 --rounds 4 --out runs/pair
python3 -m masworld rescore runs/pair
```

Both runs should match **8 of 8 blocks**. Rescoring returns `"verified": true`. Use a new `--out` directory for each run. The grid checks the installation. For benchmark scores, [run a held-out task in Minecraft](#run-one-held-out-task).

<details>
<summary><b>Try four or eight builders and compare communication modes</b></summary>

```bash
python3 -m masworld mas --agents 4 --rounds 2 --out runs/four
python3 -m masworld mas --agents 8 --rounds 1 --out runs/eight
```

Each demo gives the team eight decisions in total. When you attach a model, the controller determines how many requests each round uses.

| Controller | Builders | Calls per round | Communication |
| :--- | ---: | ---: | :--- |
| `sas` | 1 | 1 | Off |
| `mas --agents N` | 2, 4 or 8 | N | Messages arrive next round |
| `mas --agents N --no-messages` | 2, 4 or 8 | N | Messages off, handoffs enabled |
| `mas --agents 2 --joint` | 2 | 1 | One controller chooses both actions |

Independent builders decide in parallel. Minecraft executes their actions in roster order, so two builders can compete for the same position. The joint controller requires a model and a custom budget. See the [round protocol](docs/protocol.md#one-team-round) and [action reference](docs/protocol.md#actions).

</details>

## Scoring

The tower below looks complete from all five viewpoints even when **8,012 of its 11,284 blocks are missing**.

![Blueprint 463 split into 3,272 blocks visible from at least one viewpoint and 8,012 blocks hidden in all five views.](docs/assets/five-views.webp)

| Metric | What the observer checks | Tower shell alone |
| :--- | :--- | ---: |
| **Block hit rate (BHR)** | Correct material at each target position, including orientation when specified | **29.00%** |
| **View hit rate (VHR)** | First visible material along each view ray, averaged equally over the top and four sides | **100%** |

Keeping only the visible shell across all 71 blueprints gives **44.96% mean BHR** and **100% VHR**. This [geometry check](examples/visible_shell.py) uses the target blueprints directly. The tower (463) and the estate in the banner (468) both come from the [test split](#data).

## Team size and accuracy

**With two hours to build**, eight builders finished fewer rounds than four and scored lower on both metrics. **With rounds matched**, eight builders improved the exterior views more than the full structure.

![Moving from four to eight builders changes BHR and VHR by −0.27 and −0.35 percentage points in two hours, and by +0.12 and +0.43 points at matched rounds.](docs/assets/scaling.svg)

Each comparison covers **213 model–blueprint pairs** across Qwen4-Max, DeepSeek-V4-Pro and GLM-5.3. We compute paired differences before rounding. Matching rounds gives each builder the same number of turns, so eight builders still use twice as many model calls as four.

<details>
<summary><b>View all six conditions, mean rounds and scores</b></summary>

| Budget | Builders | Mean rounds | BHR (%) | VHR (%) |
| :--- | ---: | ---: | ---: | ---: |
| Two hours | 1 | 142.34 | **2.43** | **3.45** |
| Two hours | 4 | 26.75 | 0.97 | 2.23 |
| Two hours | 8 | 19.46 | 0.70 | 1.88 |
| Six-hour reference | 2 | 82.93 | **3.17** | 3.93 |
| Matched rounds | 4 | 82.93 | 2.48 | 4.15 |
| Matched rounds | 8 | 82.93 | 2.60 | **4.59** |

For each model and blueprint, the four- and eight-builder teams receive the round count of the corresponding two-builder reference. The references average 82.93 [team rounds](docs/protocol.md#budgets).

</details>

<details>
<summary><b>Recompute the results and regenerate the chart offline</b></summary>

From the repository root, use the [1,278 archived team-size records](masworld/assets/attribution.json) and the [plotting script](examples/plot_scaling.py). These commands use only Python.

```bash
python3 -m masworld reproduce --table scaling
python3 -m examples.plot_scaling > scaling.svg
python3 -m masworld reproduce --table main
```

The [reproduction guide](docs/reproduction.md#1-recompute-archived-scores) documents the separate main-study archive, including the time limits and task coverage of each group.

</details>

## Data

The [Hugging Face dataset](https://huggingface.co/datasets/YsTuT/MAS-World) contains **334,350 scored positions** across 71 test tasks. The separate training tasks involve 2 to 12 blocks each.

| File | Rows | Contents |
| :--- | ---: | :--- |
| [test.parquet](https://huggingface.co/datasets/YsTuT/MAS-World/blob/main/test.parquet) | 71 | Blueprints 398–468, seeds, world offsets and round limits |
| [sft.parquet](https://huggingface.co/datasets/YsTuT/MAS-World/blob/main/sft.parquet) | 3,540 | Two-builder demonstrations, with 2,586 training and 954 validation rows |
| [rl.parquet](https://huggingface.co/datasets/YsTuT/MAS-World/blob/main/rl.parquet) | 120 | Construction tasks for online reinforcement learning |

From the repository root on macOS or Linux, install the reader and verify the [pinned dataset](https://huggingface.co/datasets/YsTuT/MAS-World/tree/42148cd181846a01fc6655b837a23bcd4cc8d41a).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data]'
masworld data fetch
masworld data verify
masworld inspect 468
python examples/visible_shell.py
```

For evaluation only, add `--split test` to both `data fetch` and `data verify`. The downloader checks each file’s SHA-256 digest. With all three files, run [`python examples/training_data.py`](examples/training_data.py) to inspect a teacher action and its [training task](docs/protocol.md#training-data). This repository includes the evaluation runners and data readers. It excludes training jobs and model weights.

## Run Minecraft on an evaluation server

Complete the [data setup](#data) on the server. Install **Java 17**, **Node.js 22+** and npm. Supply your own **Minecraft Java Edition 1.19.2** server JAR. Review the [Minecraft EULA](https://www.minecraft.net/eula) and use `--accept-eula` only if you agree.

```bash
npm ci --ignore-scripts --prefix masworld/bridge
export MASWORLD_SERVER_JAR="/absolute/path/to/server-1.19.2.jar"
masworld mas --agents 2 --world minecraft --accept-eula \
  --rounds 4 --out runs/minecraft-demo
masworld rescore runs/minecraft-demo
```

Two Mineflayer clients build the eight-block demo in survival mode. The server listens on `127.0.0.1` and the runner removes its temporary world on exit.

<details>
<summary><b>Check the world and inventories without calling a model</b></summary>

```bash
masworld plan --task 426 --agents 4 --paper-budget matched --model qwen4-max
masworld check-env --task 399 --agents 2 --accept-eula
```

The first command prints a plan. The second starts a disposable world and checks the inventory, spawn layout, workstations and platform. If you have the archived world, set `MASWORLD_SNAPSHOT` to its directory. The runner verifies the files before copying them. Otherwise it generates terrain from the original seed and records `world_source=seed`. [Keep these world sources separate](docs/reproduction.md#2-verify-the-environment).

</details>

**Block availability.** Vanilla 1.19.2 lacks 14 block names used by [16 of the 71 blueprints](docs/reproduction.md#the-16-affected-blueprints). These tasks still run. All 3,454 affected target positions remain in the denominator.

### Run one held-out task

Connect an OpenAI-compatible Chat Completions endpoint. The example below uses a local server and requests one action per builder on task 398. Remote services require HTTPS and `MASWORLD_API_KEY` in the environment and may incur charges. Local authentication uses `MASWORLD_LOCAL_KEY`. Keep credentials out of URLs, scripts and logs.

```bash
export MASWORLD_BASE_URL="http://127.0.0.1:8000/v1"
export MODEL="your-served-model"

masworld sas --task 398 --model "$MODEL" --accept-eula \
  --rounds 1 --max-calls 1 --out runs/sas-398
masworld mas --agents 2 --task 398 --model "$MODEL" --accept-eula \
  --rounds 1 --max-calls 2 --out runs/mas-398
masworld rescore runs/mas-398
```

| Next step | Guide |
| :--- | :--- |
| Run all 71 tasks or match budgets to a two-builder run | [Benchmark runs](docs/protocol.md#benchmark-runs) |
| Recreate the settings used for the paper | [Environment checks](docs/reproduction.md#2-verify-the-environment) · [New trajectories](docs/reproduction.md#3-generate-new-trajectories) |
| Inspect actions, terminal blocks and coverage | [Audit files](docs/reproduction.md#audit-files) · [Scoring rules](docs/protocol.md#scoring) |
| Add a model or test a controller | [Policy interface](docs/protocol.md#writing-a-policy) · [Tests](docs/protocol.md#verification) |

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

The code is available under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Dataset and third-party terms apply separately. This independent project is unaffiliated with Mojang or Microsoft.
