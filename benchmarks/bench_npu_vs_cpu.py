#!/usr/bin/env python3
"""Ascend NPU vs CPU 跨规模训练基准（25 / 100 / 500 桩 × batch_size=256）。

设计目标
--------
1. 复用项目现有训练入口 `train_RL_GNN.py`，不另造训练循环，保证可复现。
2. 每个规模分别跑 `npu:0` 与 `cpu`，采集：
   - 稳态单回合耗时（解析训练日志 `Episode Num: N ... Time: T`，取最后一回合）；
   - wall-clock `real`（子进程墙钟）；
   - 进程 `user` 核时（resource.RUSAGE_CHILDREN.ru_utime 增量）。
3. 输出 Markdown 表格，并给出 稳态加速比 与 宿主机 user 核时下降倍数。

用法
----
    # 全量：25/100/500 桩，NPU 与 CPU 各一遍（需在 Ascend 机器上执行）
    python benchmarks/bench_npu_vs_cpu.py

    # 只跑 100 桩
    python benchmarks/bench_npu_vs_cpu.py --scales 100 --devices npu:0,cpu

    # 查看 11-24 昇腾 910 历史实测（不跑训练）
    python benchmarks/bench_npu_vs_cpu.py --reference

    # 只打印将执行的命令
    python benchmarks/bench_npu_vs_cpu.py --dry-run

注意
----
- 训练脚本里 `DEVELOPMENT=True` 会把 batch 默认成 3；本脚本显式传 `--batch_size 256` 覆盖。
- 为避免中途触发评测污染计时，传 `--eval_freq 1000000`，只保留最后 1 个 eval。
- 无 NPU 的机器上 `npu:0` 会被自动跳过（除非显式 `--require-npu`）。
"""
from __future__ import annotations

import argparse
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:  # POSIX 才有 resource；Windows 下退化为 None
    import resource
except ImportError:  # pragma: no cover
    resource = None

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN_SCRIPT = REPO_ROOT / "train_RL_GNN.py"
OUT_DIR = Path(__file__).resolve().parent

# 规模 -> (env 配置, 训练步数, start_timesteps)，与 11-24 真机口径一致
SCALES = {
    25: {"config": "PublicPST.yaml", "steps": 2000, "start": 10},
    100: {"config": "PublicPST_100.yaml", "steps": 400, "start": 150},
    500: {"config": "PublicPST_500.yaml", "steps": 368, "start": 256},
}

# 11-24 CANNLab Ascend910_9362 真机实测（供 --reference 直接引用）
REFERENCE = [
    {"scale": 25, "config": "PublicPST.yaml", "steps": 2000, "start": 10,
     "npu_ep": "Ep16", "npu_s": 14.95, "npu_real": 225.31, "npu_user": 285.16,
     "cpu_ep": "Ep16", "cpu_s": 13.89, "cpu_real": 204.59, "cpu_user": 3320.77},
    {"scale": 100, "config": "PublicPST_100.yaml", "steps": 400, "start": 150,
     "npu_ep": "Ep2", "npu_s": 17.67, "npu_real": 58.83, "npu_user": 69.64,
     "cpu_ep": "Ep2", "cpu_s": 24.70, "cpu_real": 67.94, "cpu_user": 1152.78},
    {"scale": 500, "config": "PublicPST_500.yaml", "steps": 368, "start": 256,
     "npu_ep": "Ep2", "npu_s": 31.09, "npu_real": 80.18, "npu_user": 82.07,
     "cpu_ep": "Ep2", "cpu_s": 62.88, "cpu_real": 113.30, "cpu_user": 1853.55},
]

EP_RE = re.compile(r"Episode Num:\s*(\d+).*?Time:\s*([0-9]+(?:\.[0-9]+)?)")


def parse_episodes(text: str):
    """从训练日志里提取 (episode_num, seconds) 列表。"""
    return [(int(n), float(t)) for n, t in EP_RE.findall(text or "")]


def npu_available() -> bool:
    try:
        import torch  # noqa: F401
        try:
            import torch_npu  # noqa: F401
        except Exception:
            pass
        return bool(getattr(torch, "npu", None)) and bool(torch.npu.is_available())
    except Exception:
        return False


def _user_cpu_since(before) -> float:
    if resource is None or before is None:
        return 0.0
    now = resource.getrusage(resource.RUSAGE_CHILDREN)
    return max(0.0, now.ru_utime - before.ru_utime)


def build_cmd(device: str, scale: int, batch: int, python: str):
    meta = SCALES[scale]
    return [
        python, str(TRAIN_SCRIPT),
        "--policy", "TD3_ActionGNN",
        "--config", meta["config"],
        "--device", device,
        "--batch_size", str(batch),
        "--start_timesteps", str(meta["start"]),
        "--max_timesteps", str(meta["steps"]),
        "--eval_freq", "1000000",
        "--eval_episodes", "1",
    ]


def run_case(device: str, scale: int, batch: int, timeout: int, python: str):
    meta = SCALES[scale]
    cmd = build_cmd(device, scale, batch, python)
    before = resource.getrusage(resource.RUSAGE_CHILDREN) if resource else None
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"scale": scale, "device": device, "config": meta["config"],
                "steps": meta["steps"], "start": meta["start"],
                "error": f"timeout > {timeout}s", "cmd": " ".join(cmd)}
    real = time.monotonic() - t0
    user = _user_cpu_since(before)
    merged = (proc.stdout or "") + "\n" + (proc.stderr or "")
    eps = parse_episodes(merged)
    steady = eps[-1][1] if eps else None
    err = None
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        err = (tail[-1] if tail else "training failed")[:220]
    return {
        "scale": scale, "device": device, "config": meta["config"],
        "steps": meta["steps"], "start": meta["start"],
        "episodes": len(eps),
        "steady_ep": eps[-1][0] if eps else None,
        "steady_s": steady,
        "series": [round(t, 3) for _, t in eps],
        "real_s": round(real, 2), "user_s": round(user, 2),
        "error": err, "cmd": " ".join(cmd),
    }


def _md_reference() -> str:
    head = ("| 规模 | 配置 / 步数 | NPU 稳态单回合 | CPU 稳态单回合 | 稳态加速 | 宿主机 user 核时 |\n"
            "|---|---|---|---|---|---|")
    rows = []
    for r in REFERENCE:
        speed = r["cpu_s"] / r["npu_s"]
        red = r["cpu_user"] / r["npu_user"]
        rows.append(
            f"| {r['scale']} 桩 | {r['config']} / {r['steps']} 步, start={r['start']} | "
            f"{r['npu_ep']}={r['npu_s']:.2f}s (real {r['npu_real']:.2f}s, user {r['npu_user']:.2f}s) | "
            f"{r['cpu_ep']}={r['cpu_s']:.2f}s (real {r['cpu_real']:.2f}s, user {r['cpu_user']:.2f}s) | "
            f"{speed:.2f}x | {red:.1f}x |"
        )
    return head + "\n" + "\n".join(rows)


def write_markdown(results, out_path: Path):
    lines = [
        "# Ascend NPU vs CPU 跨规模基准",
        "",
        f"- 生成时间：{datetime.now(timezone.utc).isoformat()}",
        f"- 主机：{platform.node()} / {platform.machine()} / {platform.platform()}",
        f"- 训练脚本：`train_RL_GNN.py`（TD3_ActionGNN，batch_size=256）",
        "",
        "## 本次运行",
        "",
        "| 规模 | 设备 | 配置 / 步数 | 回合数 | 稳态回合 | 稳态耗时(s) | real(s) | user 核时(s) | 状态 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    by_scale = {}
    for r in results:
        by_scale.setdefault(r["scale"], {})[r["device"]] = r
        status = "FAIL: " + str(r["error"]) if r.get("error") else "OK"
        lines.append(
            f"| {r['scale']} | {r['device']} | {r['config']} / {r['steps']} | "
            f"{r.get('episodes', 0)} | {r.get('steady_ep', '-')} | "
            f"{r.get('steady_s', '-')} | {r.get('real_s', '-')} | {r.get('user_s', '-')} | {status} |"
        )
    lines += ["", "## 对比（NPU vs CPU）", ""]
    if any(len(v) >= 2 for v in by_scale.values()):
        lines += ["| 规模 | 稳态加速 | user 核时下降 |", "|---|---|---|"]
        for scale, devs in sorted(by_scale.items()):
            npu, cpu = devs.get("npu:0"), devs.get("cpu")
            if npu and cpu and npu.get("steady_s") and cpu.get("steady_s"):
                lines.append(
                    f"| {scale} 桩 | {cpu['steady_s'] / npu['steady_s']:.2f}x | "
                    f"{cpu['user_s'] / npu['user_s']:.1f}x |"
                )
    else:
        lines.append("_本次仅跑单一设备，未产生 NPU/CPU 对比。_")
    lines += ["", "## 复现命令", "", "```bash"]
    for r in results:
        lines.append(r["cmd"])
    lines += ["```", "", "## 11-24 昇腾 910 历史实测（Ascend910_9362 vs 同机 40 vCPU）", "", _md_reference(), ""]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Ascend NPU vs CPU 跨规模训练基准")
    ap.add_argument("--scales", default="25,100,500", help="逗号分隔：25,100,500")
    ap.add_argument("--devices", default="cpu,npu:0", help="逗号分隔：cpu,npu:0")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--timeout", type=int, default=7200, help="单次训练超时秒数")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--require-npu", action="store_true", help="无 NPU 时直接报错退出")
    ap.add_argument("--dry-run", action="store_true", help="只打印命令，不执行")
    ap.add_argument("--reference", action="store_true", help="仅打印 11-24 历史实测表")
    ap.add_argument("--out", default=str(OUT_DIR / "BENCH_npu_vs_cpu.md"))
    args = ap.parse_args()

    if args.reference:
        print("## 11-24 Ascend 910 实测（TD3_ActionGNN, batch_size=256）")
        print(_md_reference())
        return 0

    scales = [int(x) for x in args.scales.split(",") if x.strip()]
    bad = [s for s in scales if s not in SCALES]
    if bad:
        print(f"未知规模 {bad}，可选 {sorted(SCALES)}", file=sys.stderr)
        return 2
    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if "npu:0" in devices and not npu_available():
        msg = "未检测到可用的 torch_npu/NPU，已跳过 npu:0。"
        if args.require_npu:
            print(msg, file=sys.stderr)
            return 3
        print("[warn] " + msg, file=sys.stderr)
        devices = [d for d in devices if d != "npu:0"]
    if not devices:
        print("没有可运行的设备。", file=sys.stderr)
        return 3

    if args.dry_run:
        for scale in scales:
            for dev in devices:
                print(" ".join(build_cmd(dev, scale, args.batch_size, args.python)))
        return 0

    results = []
    for scale in scales:
        for dev in devices:
            print(f"[run] {scale} 桩 @ {dev} ...", file=sys.stderr, flush=True)
            res = run_case(dev, scale, args.batch_size, args.timeout, args.python)
            results.append(res)
            tag = f"FAIL({res['error']})" if res.get("error") else "OK"
            print(f"      -> {tag} steady={res.get('steady_s')} real={res.get('real_s')} "
                  f"user={res.get('user_s')}", file=sys.stderr, flush=True)

    out = write_markdown(results, Path(args.out))
    print(f"\n已输出：{out}\n")
    print(_md_reference())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())