#!/usr/bin/env python
"""Revision experiment E3 - nested cross-validation with an inner k-fold.

Answers Reviewer 1 comment 3.

The submitted protocol is already nested: an outer 5x5 cross-validation for
assessment, and inside each outer training partition a 20% holdout used for
hyperparameter selection and for early stopping, with the outer test fold never
touched. What it is not is an inner *k-fold*. The reviewer asked whether a more
rigorous inner resampling scheme changes the reported performance differences,
and this script answers that directly rather than by argument.

Design
------
Only the SELECTION changes. The published protocol picks hyperparameters on a
single 20% holdout (the fold's validation partition) carved out of the outer
training pool; this script picks them by k-fold cross-validation over that same
pool, stratified on deciles of the target. Each Optuna trial fits on k-1 parts
and scores on the held-out part, and the objective is the mean validation RMSE
over the k inner folds.

The final model is then built EXACTLY as the published one is: trained on the
outer training partition, early-stopped on the outer validation partition, and
scored once on the outer test fold. It is not refitted on the pool. That keeps
the training-set size identical to the published run (1,665 against 2,082), so
the only thing that differs between this experiment and the main benchmark is
how the hyperparameters were chosen - which is the question asked.

Note for anyone reading the manuscript alongside this file: the submitted text
said the final model was "refitted on train plus validation". It was not; that
describes the external-validation refit in src/13, not the internal benchmark,
whose final fit trains on the training partition alone (n_train = 1,665 in
results/full-strict.csv). The error is in the wording, not in the numbers.

Budget
------
Each trial now costs k fits instead of one, so a 120 s search would evaluate
roughly a third as many configurations and would confound the inner scheme
with the size of the search. The budget is therefore scaled: --budget defaults
to k x 120 s, which holds the number of configurations a family can evaluate
at the published level and isolates the inner resampling scheme as the only
thing that changed.

For the deep families the held-out inner fold serves both for early stopping
and for scoring that trial, which is the same arrangement the published
protocol uses for its single inner holdout.

Usage
-----
    python 81_nested_cv.py --inner-folds 3 --tag strict \
        --regimes random --repeats 1 --folds 5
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hlm_models as M  # noqa: E402


def metrics(pred, obs) -> dict:
    ss_res = float(((obs - pred) ** 2).sum())
    ss_tot = float(((obs - obs.mean()) ** 2).sum())
    return {"r2": 1 - ss_res / ss_tot,
            "rmse": float(np.sqrt(((obs - pred) ** 2).mean())),
            "mae": float(np.abs(obs - pred).mean()),
            "spearman": float(pd.Series(pred).corr(pd.Series(obs), method="spearman"))}


def inner_folds(pool: np.ndarray, y: np.ndarray, k: int, seed: int) -> list:
    """Stratified k-fold over the outer training pool.

    Stratification is on deciles of the target, matching how the outer splits
    were built (10 equal-frequency bins of ln t1/2, see Methods 5.2).
    """
    from sklearn.model_selection import StratifiedKFold
    vals = y[pool]
    edges = np.quantile(vals, np.linspace(0, 1, 11)[1:-1])
    strata = np.digitize(vals, edges)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(pool[tr], pool[va]) for tr, va in skf.split(pool, strata)]


def run_one(fam, D, tr, va, te, k, budget, seed, device, trial_ceiling):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    pool = np.concatenate([tr, va])
    folds = inner_folds(pool, D.y, k, seed)
    t_start = time.perf_counter()
    deadline = t_start + budget

    def objective(trial):
        params = M.suggest(fam, trial)
        rmses = []
        for itr, iva in folds:
            remaining = max(5.0, deadline - time.perf_counter())
            out = M.fit_predict(fam, params, D, itr, iva, iva, seed=seed,
                                device=device,
                                max_seconds=min(trial_ceiling, remaining))
            rmses.append(float(np.sqrt(((D.y[iva] - out["valid"]) ** 2).mean())))
        return float(np.mean(rmses))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=5))
    t0 = time.perf_counter()
    study.optimize(objective, timeout=budget, n_trials=None, catch=(Exception,))
    search_s = time.perf_counter() - t0
    n_trials = len(study.trials)
    if n_trials == 0 or study.best_trial is None:
        raise RuntimeError(f"{fam}: no trial completed inside the {budget}s budget")

    # Build the final model exactly as src/08 does: train on the outer training
    # partition, early-stop on the outer validation partition, score once on the
    # outer test fold. Refitting on the pool would both enlarge the training set
    # relative to the published run and leave the deep families early-stopping on
    # data they are fitting, which would confound two things with the one under
    # test.
    best = study.best_trial.params
    out = M.fit_predict(fam, best, D, tr, va, te, seed=seed,
                        device=device, max_seconds=trial_ceiling)
    return {"search_s": search_s, "n_trials": n_trials,
            "n_inner_fits": n_trials * k,
            "best_valid_rmse": study.best_value,
            "final_fit_s": out["fit_s"], "final_predict_s": out["predict_s"],
            "epochs": out["epochs"], "best_params": json.dumps(best),
            "test_pred": out["test"], **metrics(out["test"], D.y[te])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--budget", type=float, default=None,
                    help="tuning seconds per family per outer fold; "
                         "default inner-folds x 120 s")
    ap.add_argument("--families", default=",".join(M.ALL_FAMILIES))
    ap.add_argument("--regimes", default="random")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--trial-ceiling", type=float, default=900.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--preds-dir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-wall-seconds", type=float, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="strict")
    args = ap.parse_args()
    budget = args.budget if args.budget is not None else 120.0 * args.inner_folds

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(args.out) if args.out else \
        RW / "results" / f"nested{args.inner_folds}_{args.tag}.csv"
    preds_dir = Path(args.preds_dir) if args.preds_dir else \
        RW / "results" / f"predictions_nested{args.inner_folds}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    env = {"device": device,
           "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
           "platform": platform.platform(), "cpu_count": os.cpu_count(),
           "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "(unset)"),
           "torch_threads": torch.get_num_threads(), "torch_version": torch.__version__,
           "inner_folds": args.inner_folds, "budget_s": budget}
    print("=" * 78)
    print(f"NESTED CROSS-VALIDATION - inner {args.inner_folds}-fold")
    print("=" * 78)
    for k, v in env.items():
        print(f"  {k:20s} {v}")

    suf = f"_{args.tag}" if args.tag else ""
    D = M.load_data(args.tag)
    splits = json.loads((RW / "data" / f"cv_splits{suf}.json").read_text())["splits"]
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]

    done = set()
    if args.resume and out_path.exists():
        prev = pd.read_csv(out_path)
        done = set(zip(prev["family"], prev["fold"]))
        print(f"\nresuming: {len(done)} combinations already complete")
    todo = [(reg, rep, f, fam)
            for reg in regimes for rep in range(args.repeats)
            for f in range(args.folds) for fam in families
            if (fam, f"{reg}_r{rep}_f{f}") not in done]
    print(f"to run: {len(todo)} combinations "
          f"(budget {budget:.0f}s per family per outer fold)")

    t_start = time.perf_counter()
    for i, (reg, rep, f, fam) in enumerate(todo, 1):
        if args.max_wall_seconds is not None and \
                time.perf_counter() - t_start >= args.max_wall_seconds:
            print(f"\n[wall limit] stopping with {len(todo) - i + 1} to do")
            break
        fold = f"{reg}_r{rep}_f{f}"
        s = splits[fold]
        tr, va = np.array(s["train"]), np.array(s["valid"])
        te = np.array(s["test"])
        seed = 1000 * rep + 10 * f + M.ALL_FAMILIES.index(fam)
        t0 = time.perf_counter()
        try:
            r = run_one(fam, D, tr, va, te, args.inner_folds, budget, seed,
                        device, args.trial_ceiling)
        except Exception as e:
            print(f"[{i}/{len(todo)}] {fold:20s} {fam:10s} FAILED "
                  f"{type(e).__name__}: {e}")
            continue
        pred = r.pop("test_pred")
        np.save(preds_dir / f"{fam}__{fold}.npy", pred)
        row = {"family": fam, "kind": "deep" if fam in M.DEEP else "classical",
               "representation": M.REPRESENTATION[fam], "regime": reg, "repeat": rep,
               "fold_index": f, "fold": fold, "seed": seed,
               "n_train": len(tr), "n_valid": len(va),
               "n_pool": len(tr) + len(va), "n_test": len(te),
               "total_s": time.perf_counter() - t0, **r, **env}
        pd.DataFrame([row]).to_csv(out_path, mode="a",
                                   header=not out_path.exists(), index=False)
        el = time.perf_counter() - t_start
        print(f"[{i}/{len(todo)}] {fold:20s} {fam:10s} "
              f"trials {r['n_trials']:3d} ({r['n_inner_fits']:4d} inner fits)  "
              f"r2 {r['r2']:.3f}   [elapsed {el/60:.1f} min, "
              f"eta {el/i*(len(todo)-i)/60:.1f} min]")

    n_now = len(pd.read_csv(out_path)) if out_path.exists() else 0
    n_total = len(regimes) * args.repeats * args.folds * len(families)
    print(f"\nprogress: {n_now}/{n_total} combinations complete")
    print("ALL COMBINATIONS COMPLETE - no further VM required" if n_now >= n_total
          else f"REMAINING: {n_total - n_now} combinations - another relay VM is needed")
    print(f"[written] {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
