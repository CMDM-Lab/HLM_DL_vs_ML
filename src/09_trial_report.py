#!/usr/bin/env python
"""
Step 5b - Trial report, in the format google VM/CLAUDE.md section 8 requires.

Reads the GPU trial results written by vm/run_trial.sh (the per-fold timing CSVs
from 07_local_timing_trial.py) plus the nvidia-smi log, and emits the report
block to paste back to Cot.

WHAT THE TRIAL MEASURES, AND WHY THE EXTRAPOLATION IS NOT "mean fold x 50"
-------------------------------------------------------------------------
The full benchmark gives every family an identical wall-clock tuning budget
(default 120 s per family per fold). That term is bounded by the clock, so it
costs the same on any hardware - a faster GPU buys more hyperparameter trials
inside the budget, not a shorter budget. The only term the L4 can shorten is the
FINAL fit with the chosen configuration. So the trial skips tuning entirely,
measures final-fit cost per deep family on the GPU, and the full run is

    50 folds x [ 8 families x budget        <- fixed by the clock
                 + classical final fits     <- CPU, measured locally, tiny
                 + deep final fits ]        <- measured HERE on the L4

Usage (on the VM, called automatically by run_trial.sh):
    python3 09_trial_report.py --results results/trial_<id>.csv \
        --gpu-log logs/gpu_<id>.log --started <epoch> \
        --cpu-baseline data/step4_local_timing_v2_strict.csv
"""
from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

USD_PER_HOUR = 0.85          # g2-standard-8 in us-central1, per CLAUDE.md section 3
FULL_REGIMES = 2             # random + scaffold
FULL_REPEATS = 5
FULL_FOLDS = 5
FULL_FAMILIES = 8            # 4 classical + 4 deep
DEFAULT_BUDGET = 120.0       # s per family per fold in the full run

# Classical final-fit seconds at n_train ~ 1,665 (v2_strict), measured locally.
# They are CPU-bound and contribute ~1% of the full run, so they are carried as
# constants rather than re-measured on GPU time.
CLASSICAL_FIT_S = {"RF": 0.7, "LGBM": 10.0, "SVR": 4.5, "kNN": 0.7}


def mmss(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


def parse_gpu_log(path):
    """Return (mean_util, peak_util, peak_mem_GB) from an nvidia-smi csv log."""
    if not path or not Path(path).exists():
        return float("nan"), float("nan"), float("nan")
    try:
        G = pd.read_csv(path)
        G.columns = [c.strip() for c in G.columns]
        util = pd.to_numeric(
            G.filter(like="utilization.gpu").iloc[:, 0]
             .astype(str).str.replace("%", "", regex=False).str.strip(),
            errors="coerce").dropna()
        mem = pd.to_numeric(
            G.filter(like="memory.used").iloc[:, 0]
             .astype(str).str.replace("MiB", "", regex=False).str.strip(),
            errors="coerce").dropna()
        return (util.mean() if len(util) else float("nan"),
                util.max() if len(util) else float("nan"),
                mem.max() / 1024 if len(mem) else float("nan"))
    except Exception as e:                                   # pragma: no cover
        print(f"(could not parse GPU log: {type(e).__name__})", file=sys.stderr)
        return float("nan"), float("nan"), float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True,
                    help="merged per-fold trial CSV from run_trial.sh")
    ap.add_argument("--gpu-log", default=None)
    ap.add_argument("--started", type=float, default=None,
                    help="epoch seconds when the VM run began")
    ap.add_argument("--boot-minutes", type=float, default=None,
                    help="override total VM uptime in minutes")
    ap.add_argument("--cpu-baseline", default=None,
                    help="local CPU timing CSV, to report the L4 speed-up")
    ap.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    ap.add_argument("--run-id", default="<run-id>")
    ap.add_argument("--zone", default="us-central1-c",
                    help="zone actually used; reported as a deviation if not -a")
    args = ap.parse_args()

    R = pd.read_csv(args.results)
    if R.empty:
        print("no results to report")
        return 1

    per_fold = R.groupby("fold").wall_s.sum().sort_index()
    folds_done = len(per_fold)
    gpu_mean, gpu_peak, mem_peak_gb = parse_gpu_log(args.gpu_log)

    if args.boot_minutes is not None:
        boot_min = args.boot_minutes
    elif args.started is not None:
        import time
        boot_min = (time.time() - args.started) / 60
    else:
        boot_min = per_fold.sum() / 60
    trial_cost = boot_min / 60 * USD_PER_HOUR

    # ---- per-family GPU cost, and the speed-up over local CPU ---------------
    S = (R.groupby("family")
           .agg(fit_s=("fit_s", "mean"), fit_sd=("fit_s", "std"),
                pred_s=("predict_s", "mean"), epochs=("epochs", "mean"),
                r2=("r2", "mean"), n=("fit_s", "size"))
           .sort_values("fit_s", ascending=False))
    base = None
    if args.cpu_baseline and Path(args.cpu_baseline).exists():
        base = pd.read_csv(args.cpu_baseline).groupby("family").fit_s.mean()
        S["cpu_s"] = S.index.map(base)
        S["speedup"] = S.cpu_s / S.fit_s

    # ---- extrapolation to the full run --------------------------------------
    deep_fit_s = S.fit_s.sum() + S.pred_s.sum()
    clas_fit_s = sum(CLASSICAL_FIT_S.values())
    tune_s = FULL_FAMILIES * args.budget
    full_folds = FULL_REGIMES * FULL_REPEATS * FULL_FOLDS
    per_fold_full = tune_s + clas_fit_s + deep_fit_s
    full_h = full_folds * per_fold_full / 3600
    full_cost = full_h * USD_PER_HOUR

    # ---- report block, CLAUDE.md section 8 format ---------------------------
    print(f"試跑結果（{date.today().isoformat()}）")
    print(f"- fold 1–{folds_done} 耗時：" + " / ".join(mmss(v) for v in per_fold)
          + f"，平均 {mmss(per_fold.mean())}"
          + f"（每 fold 含 {R.family.nunique()} 個深度模型的最終訓練，不含調參）")
    if np.isfinite(gpu_mean):
        print(f"- GPU 使用率：平均 {gpu_mean:.0f}%，峰值 {gpu_peak:.0f}%；"
              f"GPU 記憶體峰值 {mem_peak_gb:.1f} GB")
    else:
        print("- GPU 使用率：未取得（nvidia-smi log 缺失或無法解析）")
    print(f"- VM 總開機時間：{boot_min:.0f} 分鐘")
    print(f"- 單次試跑成本：約 US${trial_cost:.2f}"
          f"（{boot_min:.0f} 分鐘 × US${USD_PER_HOUR}/小時）")
    print(f"- 結果路徑：gs://peihua-exp-2026-data/results/{args.run_id}/")
    print(f"- 外推完整實驗：{full_folds} 個 fold × {mmss(per_fold_full)} = "
          f"{full_h:.1f} 小時，約 US${full_cost:.2f}")
    print(f"    其中 調參 {full_folds*tune_s/3600:.1f} h（{args.budget:.0f} s × "
          f"{FULL_FAMILIES} 家族 × {full_folds} folds，受時鐘限制，換硬體不會變）")
    print(f"         深度模型最終訓練 {full_folds*deep_fit_s/3600:.1f} h（本次在 L4 量到）")
    print(f"         傳統模型最終訓練 {full_folds*clas_fit_s/3600:.1f} h（CPU，本機量到）")

    notes = []
    if folds_done < FULL_FOLDS:
        notes.append(f"只完成 {folds_done}/{FULL_FOLDS} 個 fold（未跑滿；若是時間用盡，"
                     f"依 CLAUDE.md 第 4 節第 6 點停止），外推以已完成的 fold 為準")
    if np.isfinite(gpu_mean) and gpu_mean < 30:
        notes.append(f"GPU 平均使用率只有 {gpu_mean:.0f}%：分子圖很小、batch 內的"
                     f"運算量不足以餵滿 L4，瓶頸在 Python 端。只有 ChemBERTa 真正"
                     f"吃得到 GPU")
    if base is not None and "speedup" in S and S.speedup.min() < 1.2:
        slow = ", ".join(S.index[S.speedup < 1.2])
        notes.append(f"{slow} 在 L4 上沒有明顯加速，這些家族可以留在 CPU 跑")
    if full_cost > 40:
        notes.append(f"完整實驗估計 US${full_cost:.2f}，接近 NT$1,600 預算上限，"
                     f"建議縮減 budget 或只跑 random 切分")
    print("- 問題與建議：" + ("；".join(notes) if notes else "無"))
    # handoff Step 8 requires declaring any deviation from the documented flow,
    # and CLAUDE.md section 5 requires noting a zone change specifically.
    if args.zone != "us-central1-a":
        print(f"- 偏離文件之處：zone 改用 {args.zone}，因為 us-central1-a 回"
              f" ZONE_RESOURCE_POOL_EXHAUSTED（當下無 g2-standard-8 + nvidia-l4 容量）。"
              f"此為 CLAUDE.md 第 5 節事先授權的例外；region 仍為 us-central1")

    # ---- per-family detail ---------------------------------------------------
    print("\n" + "=" * 78)
    print("PER-FAMILY FINAL-FIT COST ON THE L4 (mean over completed trial folds)")
    print("=" * 78)
    has_base = "speedup" in S.columns
    hdr = f"{'family':11s} {'folds':>5s} {'fit s':>9s} {'+/-':>7s} {'epochs':>7s} {'r2':>7s}"
    if has_base:
        hdr += f" {'CPU s':>9s} {'speed-up':>9s}"
    print(hdr)
    for fam, r in S.iterrows():
        line = (f"{fam:11s} {int(r.n):5d} {r.fit_s:9.1f} {r.fit_sd:7.1f} "
                f"{r.epochs:7.1f} {r.r2:7.3f}")
        if has_base:
            line += f" {r.cpu_s:9.1f} {r.speedup:8.1f}x"
        print(line)
    print(f"\nper fold, deep final fits only: {deep_fit_s:.1f} s on the L4")
    if has_base and np.isfinite(S.cpu_s.sum()):
        print(f"                 same on local CPU: {S.cpu_s.sum():.1f} s "
              f"-> overall {S.cpu_s.sum()/S.fit_s.sum():.1f}x")
    print("\nNOTE: the trial deliberately runs NO hyperparameter search. The tuning")
    print("      budget is bounded by wall clock, so it is identical on any machine;")
    print("      only the final fit can be accelerated, and that is what is measured.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
