#!/usr/bin/env python
"""
Step 4c - Local five-fold timing trial.

Purpose is BUDGET PLANNING, not publication. It measures what one tuned fit of
each family costs on this machine, over five folds, so that the GCP run can be
sized before the billing meter starts. The timings that go into the manuscript
must come from the VM, on one fixed machine, because CPU and GPU numbers are
only comparable when they come from the same host.

Each family is fitted once per fold with a fixed, reasonable configuration - no
hyperparameter search - so the number measured is the cost of a single fit.
Early stopping on the validation partition decides the epoch count for the deep
families, which is why epochs are reported alongside seconds.

Outputs: results/step4_local_timing.csv, results/step4_local_timing_summary.csv

Usage:  python 07_local_timing_trial.py [--families RF,LGBM,...] [--folds 5]
"""
from __future__ import annotations

import argparse
import pathlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RW = Path(os.environ.get("HLM_ROOT", "/Users/wangpeihua/Documents/HLM Claude Science"))
sys.path.insert(0, str(RW / "src"))
import hlm_models as M  # noqa: E402

# Fixed, reasonable configurations. Chosen to be representative of the middle of
# each search space, not tuned - tuning is the runner's job.
DEFAULTS = {
    "RF":    dict(n_estimators=300, max_depth=None, max_features="sqrt", min_samples_leaf=1),
    "LGBM":  dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                  subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0),
    "SVR":   dict(C=10.0, gamma=0.01, epsilon=0.1),
    "kNN":   dict(n_neighbors=5, weights="distance", metric="jaccard"),
    "MLP":   dict(width=512, n_layers=2, dropout=0.3, lr=1e-3, weight_decay=1e-5, batch_size=64),
    "GCN":   dict(conv_width=128, n_conv_layers=3, dense_size=128, dropout=0.1, lr=1e-3,
                  weight_decay=1e-5, batch_size=64),
    "DMPNN": dict(hidden=300, depth=3, ffn_hidden=300, dropout=0.1, lr=1e-3,
                  weight_decay=1e-5, batch_size=64),
    "ChemBERTa": dict(lr=3e-5, weight_decay=0.01, dropout=0.1, batch_size=32),
}
# generous per-fit ceiling so early stopping, not the clock, ends training
CEILING = {"ChemBERTa": 600.0}


def metrics(pred, obs):
    ss_res = float(((obs - pred) ** 2).sum())
    ss_tot = float(((obs - obs.mean()) ** 2).sum())
    return {"r2": 1 - ss_res / ss_tot,
            "rmse": float(np.sqrt(((obs - pred) ** 2).mean())),
            "mae": float(np.abs(obs - pred).mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default=",".join(M.ALL_FAMILIES))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold-start", type=int, default=0,
                    help="first fold index; --fold-start 2 --folds 1 runs fold 2 only")
    ap.add_argument("--out", default="",
                    help="output CSV path; default results/step4_local_timing<tag>.csv")
    ap.add_argument("--regime", default="random")
    ap.add_argument("--tag", default="", help="dataset variant, e.g. v2_strict")
    ap.add_argument("--ceiling", type=float, default=None,
                    help="override the per-fit ceiling, seconds")
    args = ap.parse_args()
    families = [f.strip() for f in args.families.split(",") if f.strip()]

    import torch
    env = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "(unset)"),
        "torch_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
    print("=" * 78)
    print("LOCAL TIMING TRIAL - for budget planning only")
    print("=" * 78)
    for k, v in env.items():
        print(f"  {k:18s} {v}")

    suf = f"_{args.tag}" if args.tag else ""
    D = M.load_data(args.tag)
    splits = json.loads((RW / "data" / f"cv_splits{suf}.json").read_text())["splits"]
    if args.ceiling:
        for k in list(CEILING): CEILING[k] = args.ceiling
        CEILING.setdefault("ChemBERTa", args.ceiling)
    print(f"   {'dataset':18s} {args.tag or '(default)'}  n={len(D.y)}")
    device = env["device"]

    out_csv = pathlib.Path(args.out) if args.out else (
        RW / "results" / f"step4_local_timing{suf}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    # Fold-major, not family-major: the GCP trial is capped at 1 hour, and if it
    # stops early we still want at least one measurement for EVERY family rather
    # than all five folds of the cheapest one.
    rows = []
    for k in range(args.fold_start, args.fold_start + args.folds):
        print(f"\n--- fold {k} ---")
        for fam in families:
            name = f"{args.regime}_r0_f{k}"
            s = splits[name]
            tr, va, te = (np.array(s["train"]), np.array(s["valid"]), np.array(s["test"]))
            t0 = time.perf_counter()
            out = M.fit_predict(fam, DEFAULTS[fam], D, tr, va, te, seed=0,
                                device=device, max_seconds=CEILING.get(fam))
            wall = time.perf_counter() - t0
            m = metrics(out["test"], D.y[te])
            rows.append({"family": fam, "kind": "deep" if fam in M.DEEP else "classical",
                         "representation": M.REPRESENTATION[fam], "fold": name,
                         "fit_s": out["fit_s"], "predict_s": out["predict_s"],
                         "wall_s": wall, "epochs": out["epochs"],
                         "hit_ceiling": bool(CEILING.get(fam) and out["fit_s"] >= CEILING[fam] - 1),
                         **m, **env})
            print(f"   {fam:10s} {name:16s} fit {out['fit_s']:7.1f}s  "
                  f"pred {out['predict_s']:5.2f}s  epochs {out['epochs']!s:>5}  "
                  f"r2 {m['r2']:.3f}", flush=True)
            # rewrite after EVERY fit: the VM is deleted with its boot disk at
            # --max-run-duration, so nothing may sit unwritten
            pd.DataFrame(rows).to_csv(out_csv, index=False)

    R = pd.DataFrame(rows)
    R.to_csv(out_csv, index=False)

    S = (R.groupby(["family", "kind", "representation"])
           .agg(fit_s_mean=("fit_s", "mean"), fit_s_sd=("fit_s", "std"),
                predict_s_mean=("predict_s", "mean"), epochs_mean=("epochs", "mean"),
                r2_mean=("r2", "mean"), r2_sd=("r2", "std"),
                rmse_mean=("rmse", "mean"), n_folds=("fit_s", "size"),
                hit_ceiling=("hit_ceiling", "sum"))
           .reset_index().sort_values("fit_s_mean"))
    S.to_csv(out_csv.with_name(out_csv.stem + "_summary.csv"), index=False)

    print("\n" + "=" * 78)
    print(f"SUMMARY over {args.folds} folds ({device.upper()})")
    print("=" * 78)
    print(f"{'family':10s} {'kind':9s} {'fit s':>9s} {'+/-':>7s} {'epochs':>7s} "
          f"{'r2':>7s} {'+/-':>6s}  ceiling-hit")
    for _, r in S.iterrows():
        ep = "-" if np.isnan(r.epochs_mean) else f"{r.epochs_mean:.0f}"
        print(f"{r.family:10s} {r['kind']:9s} {r.fit_s_mean:9.2f} {r.fit_s_sd:7.2f} {ep:>7s} "
              f"{r.r2_mean:7.3f} {r.r2_sd:6.3f}  {int(r.hit_ceiling)}/{int(r.n_folds)}")

    # Ratios use fit + predict, not fit alone. k-NN is a lazy learner: its fit is
    # essentially free and all of its cost sits in prediction, so a fit-only ratio
    # divides by ~0 and reports meaningless numbers.
    S["total_compute_s"] = S.fit_s_mean + S.predict_s_mean
    cheapest = S.total_compute_s.min()
    print(f"\ncompute per fold (fit + predict), relative to the cheapest family:")
    for _, r in S.sort_values("total_compute_s").iterrows():
        print(f"   {r.family:10s} {r.total_compute_s:8.2f} s   {r.total_compute_s/cheapest:7.0f}x")
    print(f"\n[written] {out_csv}")
    print(f"[written] {out_csv.with_name(out_csv.stem + '_summary.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
