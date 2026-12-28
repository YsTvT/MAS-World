# MAS-World

**Benchmarking long-horizon multi-agent systems in a shared game world**

[Project page](https://masbench-project.netlify.app/) · [Hugging Face dataset](https://huggingface.co/datasets/YsTuT/MAS-World) · [中文教程](docs/guide.zh-CN.md) · [Evaluation protocol](docs/protocol.md) · [Examples](examples/)

A team of builders must reconstruct a Minecraft structure from a blueprint. As the walls go up, builders may block each other's routes, run out of materials or cover work that still needs repair. MAS-World measures what they leave in the world, including blocks hidden behind the visible surface.

Run a **single agent (SAS)** or **2, 4 or 8 independent agents (MAS)** on the same 71 held-out blueprints. Each agent makes its own decisions. A separate observer reads the completed world for scoring.

| Command | Builders | Communication |
| --- | ---: | --- |
| `masworld sas` | 1 | Off |
| `masworld mas --agents 2` | 2 | Messages arrive next round |
| `masworld mas --agents 4` | 4 | Messages arrive next round |
| `masworld mas --agents 8` | 8 | Messages arrive next round |

Add `--no-messages` to a MAS run to disable messages while keeping all builders.

## Try both paths in a minute

With Python 3.10 or newer, run these commands from a fresh checkout. The built-in example uses a scripted controller and an eight-block grid. It requires no packages, server, model or API key.

```bash
git clone https://github.com/YsTvT/MAS-World.git
cd MAS-World
python3 -m masworld sas --rounds 8 --out runs/solo
python3 -m masworld mas --agents 2 --rounds 4 --out runs/pair
python3 -m masworld mas --agents 4 --rounds 2 --out runs/four
python3 -m masworld mas --agents 8 --rounds 1 --out runs/eight
python3 -m masworld rescore runs/pair
```

All four examples should match 8 of 8 blocks. Look for `"verified": true` in the last command. These runs check the software and have no place on the benchmark leaderboard. Pick a new `--out` path on each rerun.

## Get the data

Install the editable package so the CLI, examples and Minecraft bridge use the same checkout. Commands assume macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data]'
masworld data fetch
masworld data verify
masworld inspect 426
```

The downloader pins [one dataset revision](https://huggingface.co/datasets/YsTuT/MAS-World/tree/42148cd181846a01fc6655b837a23bcd4cc8d41a) and checks each file's SHA-256 digest. For evaluation alone, use `masworld data fetch --split test`.

| Use | Hugging Face file | Rows | Contents |
| --- | --- | ---: | --- |
| Evaluation | [test.parquet](https://huggingface.co/datasets/YsTuT/MAS-World/blob/main/test.parquet) | 71 | Full blueprints, seeds, offsets and round limits. Task IDs 398–468 |
| Supervised fine-tuning | [sft.parquet](https://huggingface.co/datasets/YsTuT/MAS-World/blob/main/sft.parquet) | 3,540 | 2,586 training and 954 validation examples with joint action labels |
| Reinforcement learning | [rl.parquet](https://huggingface.co/datasets/YsTuT/MAS-World/blob/main/rl.parquet) | 120 | Small construction tasks for online rollouts |

Try `python examples/training_data.py` to read a teacher action and its training task. The [data guide](docs/protocol.md#training-data) describes the split and label format. This release provides evaluation runners and training data readers. It does not include training jobs or model weights.

## Run Minecraft locally

Install **Java 17**, **Node.js 22+** and npm. Supply your own Minecraft Java Edition **1.19.2** server JAR. Review the [Minecraft EULA](https://www.minecraft.net/eula) and use `--accept-eula` only if you agree. The runner starts a fresh server on `127.0.0.1` and removes its temporary world on exit.

```bash
npm ci --ignore-scripts --prefix masworld/bridge
export MASWORLD_SERVER_JAR="/absolute/path/to/server-1.19.2.jar"
masworld mas --agents 2 --world minecraft --accept-eula \
  --rounds 4 --out runs/minecraft-demo
masworld rescore runs/minecraft-demo
```

This builds the same eight-block example using Mineflayer in survival mode. You should see eight matched blocks from the observer.

### Run one held-out task

Start an OpenAI-compatible Chat Completions endpoint, then set its base URL and model identifier below. The following commands send one request per builder to that endpoint. Point them at a local model first. For a remote service use HTTPS and provide `MASWORLD_API_KEY` through your environment. A remote service may charge for every call.

```bash
export MASWORLD_BASE_URL="http://127.0.0.1:8000/v1"
export MODEL="your-served-model"

masworld sas --task 398 --model "$MODEL" --accept-eula \
  --rounds 1 --max-calls 1 --out runs/sas-398
masworld mas --agents 2 --task 398 --model "$MODEL" --accept-eula \
  --rounds 1 --max-calls 2 --out runs/mas-398
masworld rescore runs/mas-398
```

A test task defaults to Minecraft. Use `--world grid` only to debug a controller. The public Minecraft runner rebuilds finite inventories and chests from the released blueprint. **16 of 71 tasks contain block names absent from vanilla 1.19.2.** Those targets stay in both the goal and the scoring logic. See [runtime limits](docs/protocol.md#runtime-limits) before comparing scores across implementations.

## Compare team sizes

Choose one budget per run. The commands below use the free demo. For a full experiment use the [benchmark instructions](docs/protocol.md#benchmark-runs).

```bash
# Same wall-clock limit
masworld mas --agents 4 --seconds 7200 --out runs/time4
masworld mas --agents 8 --seconds 7200 --out runs/time8

# Same number of completed team rounds as a timed two-builder run
masworld mas --agents 2 --seconds 21600 --out runs/reference
masworld mas --agents 4 --match runs/reference --out runs/match4
masworld mas --agents 8 --match runs/reference --out runs/match8
```

One round gives each builder one decision. An eight-builder team makes twice as many calls per round as a four-builder team. Matching rounds therefore answers a different question from matching elapsed time or total API calls.

## Read the results

- `result.json` records the condition, completed rounds, calls, reported token counts and final scores.
- `trace.jsonl` records the actions and tool feedback for each attempted round. Only `--trace-prompts` retains raw model inputs and completions.
- `world.json` stores the terminal block snapshot for independent rescoring.

**Block hit rate (BHR)** checks the material and required orientation at every target position. **View hit rate (VHR)** compares the first visible materials from above and four sides. Both are fractions. To see why they differ, run `python examples/visible_shell.py`. Keeping only the visible target blocks yields 100% VHR and 44.96% mean BHR across the 71 tasks. This is a geometric check, with no model involved.

Use `masworld summarize runs/mas-398 --expected 71` to see a partial report with coverage. Aggregate one condition at a time. Interrupted episodes without a terminal measurement do not enter the means.

## Develop

```bash
python -m pip install -e '.[data,dev]'
python -m pytest -q -m 'not live and not data'
ruff check masworld tests examples
ruff format --check masworld tests examples
mypy masworld examples
```

[Run the data and Minecraft integration tests](docs/protocol.md#verification) to check the registry, actual placements, inventory transfers and observer snapshots. [Implement a policy](docs/protocol.md#writing-a-policy) to replace the built-in model adapter.

## License

The source code is licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attribution. Dataset and third-party terms apply separately. This is an independent research project unaffiliated with Mojang or Microsoft.
