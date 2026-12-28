# MAS-World 中文使用教程

[项目首页](https://masbench-project.netlify.app/) · [Hugging Face 数据](https://huggingface.co/datasets/YsTuT/MAS-World) · [英文 README](../README.md) · [评测协议](protocol.md)

MAS-World 让智能体在同一个 Minecraft 世界里按蓝图建造。单智能体链路（SAS）只有一名建造者，关闭通信。多智能体链路（MAS）支持 2、4、8 名建造者，每名建造者拥有独立记忆，分别请求模型并执行自己的动作。独立观察者从游戏里读取最终世界并评分。

第一次使用，建议依次运行小例子、下载数据、验证真实游戏环境，最后再接入模型。下列命令适用于 macOS 和 Linux。每个 `--out` 目录只能创建一次，重复运行时请换一个目录名。

## 1. 先用 Python 验证两条链路

需要 Python 3.10 或更高版本。若已通过 ZIP 解压源码，直接进入含有 `pyproject.toml` 的目录，跳过克隆步骤。

```bash
git clone https://github.com/YsTvT/MAS-World.git
cd MAS-World
python3 -m masworld sas --rounds 8 --out runs/solo
python3 -m masworld mas --agents 2 --rounds 4 --out runs/pair
python3 -m masworld mas --agents 4 --rounds 2 --out runs/four
python3 -m masworld mas --agents 8 --rounds 1 --out runs/eight
python3 -m masworld rescore runs/pair
```

脚本策略会在简化网格里放好 8 块石砖。每局都应有 `matched_blocks = 8`，复算应返回 `"verified": true`。这里选 8、4、2、1 轮是为了让四组各做 8 次决策。这里的满分只用于检查安装，不能作为模型成绩。

## 2. 下载评测和训练数据

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[data]'
masworld data fetch
masworld data verify
masworld inspect 426
masworld inspect 426 --page 0
```

| 文件 | 用途 | 记录 |
| --- | --- | ---: |
| [test.parquet](https://huggingface.co/datasets/YsTuT/MAS-World/blob/main/test.parquet) | 完整评测蓝图、种子、坐标偏移和轮次上限 | 71 个任务 |
| [sft.parquet](https://huggingface.co/datasets/YsTuT/MAS-World/blob/main/sft.parquet) | 双智能体示范，按 `split` 列分为训练和验证 | 2,586 + 954 条 |
| [rl.parquet](https://huggingface.co/datasets/YsTuT/MAS-World/blob/main/rl.parquet) | 用于在线强化学习的任务定义 | 120 个任务 |

只做评测可以用 `masworld data fetch --split test`。数据默认存入 `data/`。自定义目录时，下载与校验用 `--dir`，查看、运行与复算用 `--data`。程序按固定版本校验 SHA-256，若同名文件不一致会停止并保留原文件。

测试任务的 `task_id` 是 398 到 468。以农场任务 426 为例，原始蓝图有 2,933 条记录，扣除 138 个水方块后，应显示 2,795 个计分位置。程序已将 `world_offset` 加到坐标上，策略直接使用绝对坐标。

```bash
python examples/training_data.py
python examples/visible_shell.py
```

第一个脚本展示如何读取 SFT 样本并用 `task_id` 关联 RL 任务。最后一条 assistant 消息是双人联合动作标签，前面的消息是输入。验证按完整轨迹划分，训练和验证可以包含相同任务。第二个脚本保留五个视角能看见的表层方块，演示两项指标为何不同。

## 3. 进入真实 Minecraft 世界

安装 Java 17、Node.js 22 或以上版本以及 npm。自行准备 Minecraft Java Edition 1.19.2 服务端 JAR，并确认你已阅读并接受 [Minecraft EULA](https://www.minecraft.net/eula) 后再使用 `--accept-eula`。以下命令需要替换 JAR 的实际路径。

```bash
java -version
node --version
npm ci --ignore-scripts --prefix masworld/bridge
export MASWORLD_SERVER_JAR="/absolute/path/to/server-1.19.2.jar"
masworld mas --agents 2 --world minecraft --accept-eula \
  --rounds 4 --out runs/live-demo
masworld rescore runs/live-demo
```

这次由两个 Mineflayer 客户端在真实游戏中建造同样的 8 块石砖，仍然不用 API Key。每局使用临时平坦世界和随机端口，服务端只监听本机 `127.0.0.1`，正常退出后自动清理。请保留 `runs/` 里的结果用于复算。

**复现范围**　公开运行器根据蓝图重建有限背包和补给箱。71 个任务中有 16 个包含原版 1.19.2 缺少的方块名，涉及 3,454 个计分位置。可在 `masworld data verify` 输出中的 `affected_cells_per_task` 逐项查看。运行器会提示缺失材料并保留目标和分母。即使工具返回成功，也要以观察者读到的方块和朝向为准。比较结果时请同时注明运行器版本、游戏环境、模型和预算。

## 4. 用自己的模型跑一个任务

运行器请求兼容 OpenAI Chat Completions 的 `/chat/completions` 接口。先启动自己的推理服务，替换模型名和地址。以下命令各跑一轮，分别请求模型 1 次和 2 次。

```bash
export MASWORLD_BASE_URL="http://127.0.0.1:8000/v1"
export MODEL="your-served-model"
masworld sas --task 398 --model "$MODEL" --accept-eula \
  --rounds 1 --max-calls 1 --out runs/sas-398
masworld mas --agents 2 --task 398 --model "$MODEL" --accept-eula \
  --rounds 1 --max-calls 2 --out runs/mas-398
masworld rescore runs/mas-398
```

- 远程模型必须使用 HTTPS，通过环境变量 `MASWORLD_API_KEY` 提供凭据。仅本机地址可以使用 HTTP，本机服务如需认证可单独设置 `MASWORLD_LOCAL_KEY`。不要把密钥写进仓库、命令参数或日志。
- 提交到模型端的内容包括蓝图页、队伍状态、上轮结果、自己的记忆和收件箱。默认不保存原始提示与回复。`--trace-prompts` 会将它们写入本地日志，分享前请检查。
- `--task` 选择真实测试任务时默认使用 Minecraft。`--world grid` 仅用于调试，不模拟寻路、重力、合成和方块支撑。
- `--no-messages` 可用于多智能体通信消融。它保留所有建造者和队伍观察，因此和只有一个人的 SAS 是不同条件。

## 5. 比较 2、4、8 名建造者

**固定时间**　给 4 人和 8 人相同的两小时。计时从世界准备完毕后开始。以下正式实验会持续调用模型，使用计费接口前请先按第 4 节完成小规模验证。

```bash
for n in 4 8; do
  masworld mas --agents "$n" --task 398 --model "$MODEL" \
    --seconds 7200 --accept-eula --out "runs/time-$n/398"
done
```

**对齐轮次**　先取得同一模型在同一任务上的双人参考结果，再让 4 人和 8 人各自运行相同的完整团队轮数。如果已经有本版本生成的对应双人结果，直接拿它的运行目录作为 `--match` 参数。

```bash
masworld mas --agents 2 --task 398 --model "$MODEL" \
  --seconds 21600 --accept-eula --out runs/reference/398
for n in 4 8; do
  masworld mas --agents "$n" --task 398 --model "$MODEL" \
    --match runs/reference/398 --accept-eula --out "runs/match-$n/398"
done
```

每轮每名建造者独立决策一次。例如双人完成 30 轮，4 人跑 30 轮会请求 120 次，8 人请求 240 次。轮次相同不代表费用相同。也可以用 `--rounds 30` 直接指定轮数。`--seconds`、`--rounds` 和 `--match` 三选一。固定轮数运行没有整局时间上限，仍保留单次请求超时。

## 6. 批量运行和断点检查

先打印计划。以下命令不启动游戏、不请求模型。

```bash
python examples/sweep.py --first 398 --last 400 --root runs/batch2 -- \
  mas --agents 2 --model "$MODEL" --seconds 21600 --accept-eula
```

计划无误后在 `--` 前加 `--execute`。省略 `--first` 和 `--last` 就会覆盖全部 71 个任务。脚本按任务顺序执行，单局内部并行请求各个智能体。要对齐轮次，给 4 或 8 人的计划指定双人结果根目录。

```bash
python examples/sweep.py --first 398 --last 400 --root runs/batch4 \
  --references runs/batch2 -- mas --agents 4 --model "$MODEL" --accept-eula
```

脚本会在发出第一个模型请求前检查整批参考结果。重复运行同一命令会核对已有条件并复算终局快照。遇到中断目录时会停止，请保留原目录并将它移出本批结果，再重跑。脚本从缺少的任务开始，不能恢复到某个 Minecraft 回合中间。批量跑 SAS 时，`--` 后改为 `sas --model "$MODEL" --seconds 7200 --accept-eula`。

## 7. 查看与复算结果

```bash
masworld rescore runs/mas-398
masworld summarize runs/mas-398 --expected 71
```

每个运行目录包含 `result.json` 和 `trace.jsonl`。前者记录实验条件、完整轮数、模型请求数、终止原因和分数，后者记录每次尝试的动作、消息和游戏反馈。终局成功读取后还会生成 `world.json`。一批全部完成后可用 `masworld summarize runs/batch4/* --expected 71` 汇总。

| 字段 | 含义 |
| --- | --- |
| `block_hit_rate` | BHR，所有目标位置中材料与要求的朝向均正确的比例 |
| `view_hit_rate` | VHR，俯视及四个侧视方向上最前方可见材料的命中率，五个方向等权平均 |
| `mean_rounds` | 已评测任务的平均完整团队轮数 |
| `coverage` | 已评测任务数占计划任务数的比例 |

分数范围为 0 到 1，换成百分数需要乘 100。跨任务汇总时，每张蓝图有相同权重。中断且没拿到有效终局的任务会标记为 `unassessed`，不按零分处理。检查 `coverage` 后再比较两组均值。

## 常见问题

| 现象 | 排查方式 |
| --- | --- |
| 找不到 `masworld` | 激活虚拟环境，回到源码根目录执行可编辑安装 |
| `Checksum mismatch` | 检查是否使用固定版本的 Parquet，把原文件另存后重新下载 |
| 无法进入游戏 | 确认服务端为 Java 版 1.19.2、Java 17、Node.js 22+，并已安装桥接依赖 |
| `Reference mismatch` | 核对模型、任务、种子、运行器版本、通信、每次输出上限和世界类型 |
| `invalid_actions` 持续增加 | 模型应只返回当前建造者的一条 JSON 动作，参见[动作表](protocol.md#actions) |
| 调用返回 401、429 或超时 | 检查环境变量、接口地址和额度。保留中断记录，解决后换新目录再运行 |

完整的协议和离线、在线测试命令见[评测协议](protocol.md)。
