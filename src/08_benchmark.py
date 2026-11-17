#!/usr/bin/env python
"""
Step 5 - The benchmark runner.

Protocol
--------
For every (regime, repeat, fold, family) combination:

  1. Hyperparameter search with Optuna TPE, bounded by an EQUAL WALL-CLOCK
     BUDGET that is identical for every family. The search scores candidates on
     the fold's `valid` partition only. A cheap family completes many trials in
     the budget and an expensive one completes few; that asymmetry is the
     measurement, not a flaw in it.
  2. Refit with the best configuration found and score once on `test`.
  3. Record accuracy, the cost of the search, the cost of the single final fit,
     epochs run, and peak memory.

`test` is never seen during search or early stopping, so the protocol is
leakage-free by construction. Seeds are fixed in advance and never tuned,
answering the two procedural errors Reviewer 1 identified.

Results are appended to the output CSV after every completed combination, so an
interrupted run (or a VM that reaches its --max-run-duration) loses at most one
fit, and --resume picks up where it stopped.

Usage
-----
    python 08_benchmark.py --budget 120 --regimes random,scaffold
    python 08_benchmark.py --budget 120 --folds 5 --families GCN --resume   # trial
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

RW = Path(os.environ.get("HLM_ROOT", "/Users/wangpeihua/Documents/HLM Claude Science"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hlm_models as M  # noqa: E402


def metrics(pred, obs) -> dict:
    ss_res = float(((obs - pred) ** 2).sum())
    ss_tot = float(((obs - obs.mean()) ** 2).sum())
    return {"r2": 1 - ss_res / ss_tot,
            "rmse": float(np.sqrt(((obs - pred) ** 2).mean())),
            "mae": float(np.abs(obs - pred).mean()),
            "spearman": float(pd.Series(pred).corr(pd.Series(obs), method="spearman"))}


def peak_rss_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except Exception:
        return float("nan")


def run_one(fam, D, tr, va, te, budget, seed, device, trial_ceiling,
            budget_marks=None):
    """Equal-budget search on `valid`, then one scored fit on `test`.

    With `budget_marks`, also reconstruct what this family would have produced
    at smaller tuning budgets. No model checkpoints are kept: the search
    already records when each trial finished and what it scored, so the best
    configuration as of time t is recoverable afterwards, and only the refit
    at each mark costs anything.
    """
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    t_start = time.perf_counter()
    deadline = t_start + budget
    history = []

    def objective(trial):
        params = M.suggest(fam, trial)
        remaining = max(5.0, deadline - time.perf_counter())
        out = M.fit_predict(fam, params, D, tr, va, te, seed=seed, device=device,
                            max_seconds=min(trial_ceiling, remaining))
        rmse = float(np.sqrt(((D.y[va] - out["valid"]) ** 2).mean()))
        history.append({"rmse": rmse, "fit_s": out["fit_s"], "params": params,
                        "elapsed_s": time.perf_counter() - t_start})
        return rmse

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=5))
    t0 = time.perf_counter()
    study.optimize(objective, timeout=budget, n_trials=None, catch=(Exception,))
    search_s = time.perf_counter() - t0
    n_trials = len(study.trials)

    if n_trials == 0 or study.best_trial is None:
        raise RuntimeError(f"{fam}: no trial completed inside the {budget}s budget")

    # refit with the winning configuration and score once on test
    best = study.best_trial.params
    out = M.fit_predict(fam, best, D, tr, va, te, seed=seed, device=device,
                        max_seconds=trial_ceiling)

    # ---- what a smaller budget would have bought ---------------------------
    # The mark at t == budget is the run above, so it is reused rather than
    # refitted; only the marks below the budget cost an extra fit.
    curve = []
    for t in sorted(budget_marks or []):
        done = [h for h in history if h["elapsed_s"] <= t]
        if not done:
            continue
        bh = min(done, key=lambda h: h["rmse"])
        if t >= budget:
            o, fit_s = out, out["fit_s"]
        else:
            o = M.fit_predict(fam, bh["params"], D, tr, va, te, seed=seed,
                              device=device, max_seconds=trial_ceiling)
            fit_s = o["fit_s"]
        curve.append({"budget_s": t, "n_trials_by_then": len(done),
                      "valid_rmse": bh["rmse"], "refit_s": fit_s,
                      "params": json.dumps(bh["params"]),
                      **metrics(o["test"], D.y[te])})

    return {
        "search_s": search_s, "n_trials": n_trials,
        "best_valid_rmse": study.best_value,
        "final_fit_s": out["fit_s"], "final_predict_s": out["predict_s"],
        "epochs": out["epochs"], "best_params": json.dumps(best),
        "test_pred": out["test"], "curve": curve, **metrics(out["test"], D.y[te]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=120.0,
                    help="equal wall-clock tuning budget per family per fold, seconds")
    ap.add_argument("--families", default=",".join(M.ALL_FAMILIES))
    ap.add_argument("--regimes", default="random,scaffold")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--trial-ceiling", type=float, default=900.0,
                    help="hard ceiling on any single fit, seconds")
    ap.add_argument("--out", default=None)
    ap.add_argument("--preds-dir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-wall-seconds", type=float, default=None,
                    help="stop cleanly after the combination that crosses this "
                         "elapsed time; for 2-hour GCP VMs run as a relay")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="", help="dataset variant, e.g. v2_strict")
    ap.add_argument("--budget-marks", default="",
                    help="comma-separated tuning budgets in seconds at which to "
                         "also score the best-so-far configuration, e.g. "
                         "'120,240,360'. Each mark below --budget costs one "
                         "extra refit per combination.")
    ap.add_argument("--curve-out", default=None,
                    help="CSV for the budget-curve rows; required with "
                         "--budget-marks")
    args = ap.parse_args()

    import torch
    marks = [float(x) for x in args.budget_marks.split(",") if x.strip()]
    curve_path = Path(args.curve_out) if args.curve_out else None
    if marks and curve_path is None:
        raise SystemExit("--budget-marks needs --curve-out")
    if marks:
        print(f"budget curve at {len(marks)} marks: "
              f"{', '.join(f'{m:g}' for m in marks)} s")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(args.out) if args.out else RW / "results" / "benchmark_results.csv"
    preds_dir = Path(args.preds_dir) if args.preds_dir else RW / "results" / "predictions"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    env = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "(unset)"),
        "torch_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "budget_s": args.budget,
    }
    print("=" * 78)
    print("BENCHMARK RUN")
    print("=" * 78)
    for k, v in env.items():
        print(f"  {k:18s} {v}")

    suf = f"_{args.tag}" if args.tag else ""
    D = M.load_data(args.tag)
    splits = json.loads((RW / "data" / f"cv_splits{suf}.json").read_text())["splits"]
    print(f"  {'dataset':18s} {args.tag or '(default)'}  n={len(D.y)}")
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]

    done = set()
    if args.resume and out_path.exists():
        prev = pd.read_csv(out_path)
        done = set(zip(prev.family, prev.fold))
        print(f"\nresuming: {len(done)} combinations already complete")

    todo = [(reg, rep, f, fam)
            for reg in regimes for rep in range(args.repeats)
            for f in range(args.folds) for fam in families
            if (fam, f"{reg}_r{rep}_f{f}") not in done]
    print(f"to run: {len(todo)} combinations "
          f"({len(regimes)} regimes x {args.repeats} repeats x {args.folds} folds "
          f"x {len(families)} families)")

    t_start = time.perf_counter()
    stopped_early = False
    for i, (reg, rep, f, fam) in enumerate(todo, 1):
        # Relay guard: a GCP VM is deleted WITH ITS BOOT DISK at
        # --max-run-duration, so stop in time for the caller to push results.
        # Checked before starting work, never mid-fit, so every row is complete.
        if args.max_wall_seconds is not None:
            el = time.perf_counter() - t_start
            if el >= args.max_wall_seconds:
                print(f"\n[wall limit] {el:.0f}s >= {args.max_wall_seconds:.0f}s; "
                      f"stopping with {len(todo) - i + 1} combinations still to do")
                stopped_early = True
                break
        fold = f"{reg}_r{rep}_f{f}"
        s = splits[fold]
        tr, va, te = np.array(s["train"]), np.array(s["valid"]), np.array(s["test"])
        seed = 1000 * rep + 10 * f + M.ALL_FAMILIES.index(fam)
        t0 = time.perf_counter()
        try:
            r = run_one(fam, D, tr, va, te, args.budget, seed, device,
                        args.trial_ceiling, budget_marks=marks)
        except Exception as e:
            print(f"[{i}/{len(todo)}] {fold:20s} {fam:10s} FAILED {type(e).__name__}: {e}")
            continue
        pred = r.pop("test_pred")
        np.save(preds_dir / f"{fam}__{fold}.npy", pred)
        # Curve rows go out BEFORE the main row. --resume decides what to skip
        # from the main table, so writing the main row last means that whenever
        # a combination counts as done its curve rows are already on disk; a
        # leg killed in between redoes the combination and writes its curve
        # rows again, which the analysis de-duplicates on (family, fold,
        # budget_s).
        curve = r.pop("curve", [])
        if curve and curve_path is not None:
            pd.DataFrame([{"family": fam, "fold": fold, "regime": reg,
                           "repeat": rep, "fold_index": f, "seed": seed, **c}
                          for c in curve]).to_csv(
                curve_path, mode="a", header=not curve_path.exists(), index=False)
        row = {"family": fam, "kind": "deep" if fam in M.DEEP else "classical",
               "representation": M.REPRESENTATION[fam], "regime": reg, "repeat": rep,
               "fold_index": f, "fold": fold, "seed": seed,
               "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
               "total_s": time.perf_counter() - t0, "peak_rss_mb": peak_rss_mb(),
               **r, **env}
        pd.DataFrame([row]).to_csv(out_path, mode="a", header=not out_path.exists(),
                                   index=False)
        el = time.perf_counter() - t_start
        print(f"[{i}/{len(todo)}] {fold:20s} {fam:10s} "
              f"trials {r['n_trials']:3d}  search {r['search_s']:6.1f}s  "
              f"fit {r['final_fit_s']:6.1f}s  r2 {r['r2']:.3f}   "
              f"[elapsed {el/60:.1f} min, eta {el/i*(len(todo)-i)/60:.1f} min]")

    n_done_now = len(pd.read_csv(out_path)) if out_path.exists() else 0
    n_total = len(regimes) * args.repeats * args.folds * len(families)
    print(f"\nprogress: {n_done_now}/{n_total} combinations complete "
          f"({100*n_done_now/n_total:.1f}%)")
    if stopped_early or n_done_now < n_total:
        print(f"REMAINING: {n_total - n_done_now} combinations - another relay VM is needed")
    else:
        print("ALL COMBINATIONS COMPLETE - no further VM required")
    print(f"\ntotal wall time: {(time.perf_counter()-t_start)/60:.1f} min")
    print(f"[written] {out_path}")
    print(f"[written] {preds_dir}/  ({len(list(preds_dir.glob('*.npy')))} prediction files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
