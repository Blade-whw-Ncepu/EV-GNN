# benchmarks — 昇腾 910 真机评测与跨规模基准

本目录用于存放**可复核的真机评测证据**与**一键复现脚本**，不受根目录 `.gitignore` 中 `results/` 规则影响。

## 环境（11-24 真机）

| 项 | 值 |
|---|---|
| 平台 | CANNLab |
| 设备 | Ascend910_9362（`npu:0`） |
| 对比 CPU | 同机 40 vCPU |
| PyTorch | 2.7.1 |
| torch_npu | 2.7.1.post4 |
| CANN | 9.0.0 |

## 一键复现

```bash
# 全量：25/100/500 桩 × npu:0/cpu，batch_size=256
python benchmarks/bench_npu_vs_cpu.py

# 只跑 100 桩，先看将执行的命令
python benchmarks/bench_npu_vs_cpu.py --scales 100 --dry-run

# 无 NPU 机器上仅打印 11-24 历史实测表
python benchmarks/bench_npu_vs_cpu.py --reference
```

脚本会：

1. 对每个规模调用 `train_RL_GNN.py --policy TD3_ActionGNN --batch_size 256`；
2. 从日志 `Episode Num: N ... Time: T` 解析**稳态单回合耗时**（取最后一回合）；
3. 用 `time.monotonic()` 记录 `real`，用 `resource.RUSAGE_CHILDREN` 记录 `user` 核时；
4. 输出 `benchmarks/BENCH_npu_vs_cpu.md`（含本次结果 + 11-24 历史基线表）。

> 说明：训练脚本内 `DEVELOPMENT=True` 时 `--batch_size` 默认 3；脚本已显式传 `256` 覆盖，并用
> `--eval_freq 1000000 --eval_episodes 1` 避免中途评测污染计时。

## 11-24 昇腾 910 实测（TD3_ActionGNN, batch_size=256）

| 规模 | 配置 / 步数 | NPU 稳态单回合 | CPU 稳态单回合 | 稳态加速 | 宿主机 user 核时 |
|---|---|---|---|---|---|
| 25 桩 | `PublicPST.yaml` / 2000 步, start=10 | Ep16=14.95s (real 225.31s, user 285.16s) | Ep16=13.89s (real 204.59s, user 3320.77s) | 0.93x（不显优势） | 11.6x 下降 |
| 100 桩 | `PublicPST_100.yaml` / 400 步, start=150 | Ep2=17.67s (real 58.83s, user 69.64s) | Ep2=24.70s (real 67.94s, user 1152.78s) | **1.40x** | **16.6x 下降** |
| 500 桩 | `PublicPST_500.yaml` / 368 步, start=256 | Ep2=31.09s (real 80.18s, user 82.07s) | Ep2=62.88s (real 113.30s, user 1853.55s) | **2.02x** | **22.6x 下降** |

结论口径：25 桩仅 37 个节点，受 PCIe/搬运开销主导，NPU 单回合不占优；规模上到 100/500 桩后，
稳态单回合分别加速 **1.40x / 2.02x**，宿主机 `user` 核时分别下降 **16.6x / 22.6x**。

## 评测原件与快照

- 完整评测原件 `ascend_eval_25cs.json`（3 个 SAC 权重 + AFAP/RoundRobin/AFAP_DesiredCap/ALAP 的
  5-episode 均值）**未随本仓库提供**（原文件位于跑分机 `results/`，被 `.gitignore` 忽略）。
- 仓库内现有的派生快照：`webapp/data/eval_snapshot.json`（`meta.source = "ascend_eval_25cs.json"`，
  含 3 条策略曲线与 `eval_episodes=5`、`device="Ascend 910 (npu:0)"`）。
- 本目录另附 `eval_snapshot_25cs.json` 副本，便于证据归档；**若需要 4 种启发式基线的完整均值，
  请把原始 `ascend_eval_25cs.json` 放入本目录后再提交**，不要用派生快照替代原件。