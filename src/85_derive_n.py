#!/usr/bin/env python3
"""Derive an equal-evaluation budget sweep from a completed N=50 campaign.

WHY THIS IS NOT A RELABELLING. src/80 stores every trial's parameters in the
`trial_history` column, so the best configuration among the first N
evaluations of a finished search can be recovered exactly. Optuna's TPE
sampler is seeded per family and fold (seed = 1000*repeat + 10*fold + family
index), so for a family with a deterministic objective the first N trials of
the N=50 search ARE the N trials a standalone N=N run would perform: the
sampler cannot know the budget it was given. Selecting the best of those N and
refitting therefore reproduces the standalone run, at the cost of one final
fit instead of a whole search - about 9 s per combination against 1,200 s for
a D-MPNN search.

The two GPU families (GCN, D-MPNN) are not bit-deterministic, so for them this
is a very close approximation rather than an identity; that is stated with the
results.

VALIDATION. Pass the campaign's own N (50) among the budgets: the derived row
must reproduce the recorded r2 of the original run, because it selects the
same winning trial and refits it with the same seed. A mismatch there means
the derivation is wrong and nothing else in the output should be believed.

    HLM_ROOT=... python3 src/85_derive_n.py --in results/e1-n50.csv \\
        --budgets 10,20,30,40,50 --out results/e1-sweep.csv
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RW = Path(os.environ.get("HLM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(RW / "src"))
import hlm_models as M  # noqa: E402

TRIAL_CEILING_DEFAULT = 900.0          # matches src/80


def metrics(pred, obs) -> dict:
    ss_res = float(((obs - pred) ** 2).sum())
    ss_tot = float(((obs - obs.mean()) ** 2).sum())
    return {"r2": 1 - ss_res / ss_tot,
            "rmse": float(np.sqrt(((obs - pred) ** 2).mean())),
            "mae": float(np.abs(obs - pred).mean()),
            "spearman": float(pd.Series(pred).corr(pd.Series(obs), method="spearman"))}


# NOTE: every column is read with brackets, never as an attribute. `repeat`
# and `mode` are pandas Series methods, so row.repeat returns a bound method
# instead of the value and fails only at use. Brackets are immune to that.
def best_of_first(history_json: str, n: int):
    """The best COMPLETED trial among the first `n` completed ones.

    `n` counts completed trials, matching the stopping rule in src/80, which
    counts TrialState.COMPLETE rather than attempts.
    """
    done = [e for e in json.loads(history_json) if e.get("rmse") is not None]
    if not done:
        return None, 0
    take = done[:n]
    return min(take, key=lambda e: e["rmse"]), len(take)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", default="results/e1-n50.csv")
    ap.add_argument("--out", default="results/e1-sweep.csv")
    ap.add_argument("--budgets", default="10,20,30,40,50")
    ap.add_argument("--tag", default="strict")
    ap.add_argument("--skip-families", default="ChemBERTa",
                    help="families whose search never reached the budgets")
    ap.add_argument("--device", default=None)
    ap.add_argument("--trial-ceiling", type=float, default=TRIAL_CEILING_DEFAULT)
    ap.add_argument("--resume", action="store_true")
    # accepted so this script can be driven by vm/run_revision_leg.sh, which
    # passes the same flags to every benchmark entry point
    ap.add_argument("--max-wall-seconds", type=float, default=None)
    ap.add_argument("--preds-dir", default=None)
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    budgets = [int(b) for b in args.budgets.split(",") if b.strip()]
    skip = {f.strip() for f in args.skip_families.split(",") if f.strip()}

    src = RW / args.src if not Path(args.src).is_absolute() else Path(args.src)
    out_path = RW / args.out if not Path(args.out).is_absolute() else Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(src)
    d = d[~d["family"].isin(skip)]

    env = {"python": platform.python_version(), "device": device,
           "source_csv": Path(args.src).name, "trial_ceiling": args.trial_ceiling}
    print("=" * 78)
    print(" E1 budget sweep derived from stored trial parameters")
    print("=" * 78)
    for k, v in env.items():
        print(f"  {k:16s} {v}")
    print(f"  budgets          {budgets}")
    print(f"  combinations     {len(d)} ({d['family'].nunique()} families x "
          f"{d['fold'].nunique()} folds), skipping {sorted(skip) or 'nothing'}")

    done_keys = set()
    if args.resume and out_path.exists():
        prev = pd.read_csv(out_path)
        done_keys = set(zip(prev["family"], prev["fold"], prev["n_budget"]))
        print(f"  resuming, {len(done_keys)} rows already present")

    suf = f"_{args.tag}" if args.tag else ""
    D = M.load_data(args.tag)
    splits = json.loads((RW / "data" / f"cv_splits{suf}.json").read_text())["splits"]
    print(f"  dataset          {args.tag}  n={len(D.y)}\n")

    preds_dir = None
    if args.preds_dir:
        preds_dir = (RW / args.preds_dir if not Path(args.preds_dir).is_absolute()
                     else Path(args.preds_dir))
        preds_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    todo = [(r, n) for _, r in d.iterrows() for n in budgets
            if (r["family"], r["fold"], n) not in done_keys]
    for i, (row, n) in enumerate(todo, 1):
        if args.max_wall_seconds is not None:
            el = time.perf_counter() - t_start
            if el >= args.max_wall_seconds:
                print(f"\n[wall limit] {el:.0f}s >= {args.max_wall_seconds:.0f}s; "
                      f"stopping with {len(todo) - i + 1} refits still to do")
                break
        fam, fold, seed = row["family"], row["fold"], int(row["seed"])
        best, n_used = best_of_first(row["trial_history"], n)
        if best is None:
            print(f"[{i}/{len(todo)}] {fold:20s} {fam:10s} N={n:<3d} "
                  f"SKIPPED: no completed trial")
            continue
        s = splits[fold]
        tr, va, te = np.array(s["train"]), np.array(s["valid"]), np.array(s["test"])
        t0 = time.perf_counter()
        out = M.fit_predict(fam, best["params"], D, tr, va, te, seed=seed,
                            device=device, max_seconds=args.trial_ceiling)
        rec = {"family": fam, "kind": "deep" if fam in M.DEEP else "classical",
               "fold": fold, "repeat": int(row["repeat"]),
               "fold_index": int(row["fold_index"]),
               "seed": seed, "n_budget": n, "n_available": n_used,
               "best_trial": best["n"], "best_valid_rmse": best["rmse"],
               "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
               "final_fit_s": out["fit_s"], "epochs": out["epochs"],
               "refit_s": time.perf_counter() - t0,
               "best_params": json.dumps(best["params"]),
               **metrics(out["test"], D.y[te]), **env}
        if preds_dir is not None:
            np.save(preds_dir / f"{fam}__{fold}__N{n}.npy", out["test"])
        pd.DataFrame([rec]).to_csv(out_path, mode="a",
                                   header=not out_path.exists(), index=False)
        el = time.perf_counter() - t_start
        print(f"[{i}/{len(todo)}] {fold:20s} {fam:10s} N={n:<3d} "
              f"trial #{best['n']:<3d} valid {best['rmse']:.4f}  "
              f"r2 {rec['r2']:.3f}  [{el/60:.1f} min, eta "
              f"{el/i*(len(todo)-i)/60:.1f} min]")

    n_now = len(pd.read_csv(out_path)) if out_path.exists() else 0
    n_total = len(d) * len(budgets)
    print(f"\nprogress: {n_now}/{n_total} refits complete "
          f"({100*n_now/n_total:.1f}%)")
    print("ALL COMBINATIONS COMPLETE - no further VM required" if n_now >= n_total
          else f"REMAINING: {n_total - n_now} refits - another relay VM is needed")
    print(f"\n[written] {out_path}")
    print(f"total wall time: {(time.perf_counter()-t_start)/60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
