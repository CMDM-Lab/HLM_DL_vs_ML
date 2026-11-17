#!/usr/bin/env python
"""
Step 6b - Learning curves: does deep learning catch up as the dataset grows?

This is the data-regime arm of the study and the reason the permissive dataset
(6,959 compounds) exists. "Deep learning needs more data" is the most plausible
reason a GNN might overtake gradient boosting on this endpoint, and it cannot be
tested on 1,400 compounds because the curve runs out before the interesting range.

Protocol
--------
For each fold, the validation and test partitions are held BYTE-IDENTICAL while
the training partition is subsampled to a series of fractions. Only the amount of
training data changes, so the curve isolates the data-regime effect from every
other source of variation.

Hyperparameters are NOT re-tuned at each point. Each family uses one
configuration, taken from the tuned result on the full training pool, and frozen
across all sizes. Re-tuning at every point would multiply the cost by the tuning
budget and would confound "more data helps" with "more data makes tuning easier".
This is declared rather than hidden: the curve measures the effect of training-set
size at a fixed model configuration.

Subsampling is stratified on the ln t1/2 decile, so each reduced training set
keeps the full target distribution.

Usage
-----
    python 11_learning_curve.py --tag v2_permissive --families RF,LGBM,MLP,GCN
    python 11_learning_curve.py --tag v2_permissive --params results/benchmark_classical_v2_strict.csv
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RW = Path(os.environ.get("HLM_ROOT", "/Users/wangpeihua/Documents/HLM Claude Science"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hlm_models as M  # noqa: E402

FRACTIONS = [0.1, 0.2, 0.4, 0.7, 1.0]

# Fallback configurations, used only when no tuned-parameter file is supplied.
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


def tuned_params(path: str | None, families: list[str], tag: str = "") -> dict:
    """Per family, the tuned configuration of the MEDIAN-performing benchmark fold.

    Not the best-performing fold: picking the minimum validation RMSE out of 25
    folds is a winner's-curse selection, and a learning curve that freezes the
    luckiest configuration overstates every point on it. Not the modal
    configuration either, despite what an earlier version of this docstring
    said - continuous hyperparameters sampled log-uniformly (lr, dropout,
    weight_decay) essentially never repeat, so a mode does not exist.

    Falls back to DEFAULTS, loudly, when no benchmark file is supplied.
    """
    if not path or not Path(path).exists():
        print("\n" + "!" * 74)
        print("!! NO --params GIVEN: falling back to hard-coded DEFAULTS.")
        print("!! Results then describe an ARBITRARY configuration, not a tuned")
        print("!! model, and belong in neither the manuscript nor a reviewer reply.")
        print("!! Pass --params <completed benchmark CSV> to freeze tuned settings.")
        print("!" * 74 + "\n")
        return {f: DEFAULTS[f] for f in families}
    B = pd.read_csv(path)
    # 08_benchmark.py does not record which dataset a row came from, so the
    # transfer is detected from n_train instead. The schema is NOT changed here:
    # a relay run already in flight appends to the same CSV, and adding a column
    # mid-run would misalign every later row.
    if tag and "n_train" in B.columns and len(B):
        src_n = int(B.n_train.median())
        try:
            import numpy as _np
            here_n = int(round(0.64 * len(_np.load(RW / "data" / f"features_{tag}.npz")["y_ln"])))
        except Exception:
            here_n = None
        if here_n and abs(src_n - here_n) > 0.15 * here_n:
            print(f"   NOTE: configurations were tuned at n_train about {src_n}, but this run "
                  f"uses about {here_n} ({tag}). State this transfer in Methods.")
    out = {}
    for f in families:
        sub = B[(B.family == f) & (B.regime == "random")]
        if len(sub) and "best_params" in sub and sub.best_valid_rmse.notna().any():
            sub = sub.dropna(subset=["best_valid_rmse"]).sort_values("best_valid_rmse")
            med = sub.iloc[len(sub) // 2]
            out[f] = json.loads(med["best_params"])
            print(f"   {f:10s} median-fold config from {Path(path).name} "
                  f"(valid RMSE {med.best_valid_rmse:.3f} of {len(sub)} folds)")
        else:
            out[f] = DEFAULTS[f]
            print(f"   {f:10s} FALLBACK DEFAULT - no tuned record found")
    return out


def metrics(pred, obs) -> dict:
    ss_res = float(((obs - pred) ** 2).sum())
    ss_tot = float(((obs - obs.mean()) ** 2).sum())
    return {"r2": 1 - ss_res / ss_tot,
            "rmse": float(np.sqrt(((obs - pred) ** 2).mean())),
            "mae": float(np.abs(obs - pred).mean())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2_permissive")
    ap.add_argument("--families", default="RF,LGBM,MLP,GCN")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--regime", default="random")
    ap.add_argument("--params", default=None,
                    help="benchmark CSV to take frozen tuned configurations from")
    ap.add_argument("--fractions", default=",".join(str(f) for f in FRACTIONS))
    ap.add_argument("--trial-ceiling", type=float, default=1800.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    fracs = [float(x) for x in args.fractions.split(",")]
    suf = f"_{args.tag}" if args.tag else ""
    out_path = Path(args.out) if args.out else RW / "results" / f"learning_curve{suf}.csv"

    D = M.load_data(args.tag)
    splits = json.loads((RW / "data" / f"cv_splits{suf}.json").read_text())["splits"]
    print("=" * 78)
    print(f"LEARNING CURVES  |  dataset {args.tag} (n={len(D.y)})  |  device {device}")
    print("=" * 78)
    print("frozen configurations:")
    params = tuned_params(args.params, families, args.tag)

    # stratification on the target decile, computed once on the whole dataset
    decile = pd.qcut(D.y, q=10, labels=False, duplicates="drop")

    rows, t0 = [], time.perf_counter()
    for k in range(args.folds):
        fold = f"{args.regime}_r0_f{k}"
        s = splits[fold]
        tr_all = np.array(s["train"]); va = np.array(s["valid"]); te = np.array(s["test"])
        for frac in fracs:
            if frac >= 1.0:
                tr = tr_all
            else:
                rng = np.random.default_rng(1000 * k + int(frac * 1000))
                # stratified subsample: take the same fraction from each target decile
                parts = []
                for dv in np.unique(decile[tr_all]):
                    idx = tr_all[decile[tr_all] == dv]
                    n = max(1, int(round(frac * len(idx))))
                    parts.append(rng.choice(idx, size=n, replace=False))
                tr = np.concatenate(parts)
            for fam in families:
                try:
                    o = M.fit_predict(fam, params[fam], D, tr, va, te, seed=k,
                                      device=device, max_seconds=args.trial_ceiling)
                except Exception as e:
                    print(f"   {fold} {frac:4.2f} {fam:10s} FAILED {type(e).__name__}: {e}")
                    continue
                m = metrics(o["test"], D.y[te])
                rows.append({"dataset": args.tag, "fold": fold, "fraction": frac,
                             "n_train": len(tr), "family": fam,
                             "kind": "deep" if fam in M.DEEP else "classical",
                             "fit_s": o["fit_s"], "predict_s": o["predict_s"],
                             "epochs": o["epochs"], "device": device, **m})
                print(f"   {fold} frac {frac:4.2f} n={len(tr):5d} {fam:10s} "
                      f"r2 {m['r2']:.3f}  fit {o['fit_s']:7.1f}s  "
                      f"[{(time.perf_counter()-t0)/60:.1f} min]", flush=True)
                pd.DataFrame(rows).to_csv(out_path, index=False)

    R = pd.DataFrame(rows)
    print("\n" + "=" * 78)
    print("MEAN TEST r2 BY TRAINING-SET SIZE")
    print("=" * 78)
    piv = R.pivot_table(index="n_train", columns="family", values="r2", aggfunc="mean")
    print(piv.round(3).to_string())
    print("\nslope of r2 against log2(n_train), by family "
          "(a steeper slope means the family gains more from extra data):")
    for fam, g in R.groupby("family"):
        gg = g.groupby("n_train").r2.mean()
        if len(gg) > 1:
            sl = np.polyfit(np.log2(gg.index.to_numpy(dtype=float)), gg.to_numpy(), 1)[0]
            print(f"   {fam:10s} {sl:+.4f} r2 per doubling")
    print(f"\n[written] {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
