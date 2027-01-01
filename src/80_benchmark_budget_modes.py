#!/usr/bin/env python
"""Revision experiments E1 and E2 - budgets defined by evaluations, not by time.

Answers Reviewer 1 comment 2.

The submitted benchmark gave every family an identical 120 s wall-clock tuning
budget, which bought k-NN 341 configurations and ChemBERTa 4.8. The reviewer
accepts that equal time is a defensible definition of fairness but asks
whether the ranking survives a different one. This script implements the two
alternatives the reviewer named, as modes of the same runner so that nothing
but the stopping rule differs from the published protocol.

  --mode trials       E1. Every family completes exactly --n-trials
                      configurations, whatever that costs in time. This is the
                      budget the reviewer proposed; it hands the slow families
                      an unbounded compute advantage, which is why it was not
                      the primary design, but it is the direct test.

  --mode convergence  E2. The search stops when the best validation RMSE has
                      not improved for --patience consecutive trials, capped at
                      --cap-seconds so the cost stays bounded.

Everything else is held at the published values: the same TPE sampler, the same
seeds, the same search spaces, the same fold indices, the same validation
partition, the same single scored fit on the held-out test fold.

Mirrors src/08_benchmark.py in its CSV schema, --resume behaviour and
--max-wall-seconds relay guard, so vm/run_revision_leg.sh can drive it the way
vm/run_full.sh drives the main benchmark.

Usage
-----
    python 80_benchmark_budget_modes.py --mode trials --n-trials 50 \
        --tag strict --regimes random --repeats 1 --folds 5
    python 80_benchmark_budget_modes.py --mode convergence --patience 25 \
        --cap-seconds 1800 --tag strict --regimes random --repeats 1 --folds 5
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

# A single fit must never be allowed to eat a whole leg. 900 s matches the main
# benchmark's default and is far above any observed single fit on an L4.
TRIAL_CEILING_DEFAULT = 900.0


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


def trial_history(study) -> str:
    """The per-trial trajectory of one search, as a compact JSON string.

    Taken from Optuna's own records rather than from a list appended inside
    the objective: study.trials also carries each trial's params and its
    FAILED or PRUNED state, which such a list cannot see, because its append
    never runs when a trial raises and the search runs under
    catch=(Exception,).

    Kept because the obvious follow-up to an N=50 benchmark is "and at N=10?",
    and nothing later can recover it - the search would have to be run again,
    which for ChemBERTa is 80 minutes a fold. With this, the best-so-far curve
    against trial index is a plot, and a best-of-first-k refit costs one final
    fit instead of a whole search. About 10 KB a row at 50 trials.

    elapsed_s is measured from the START of the first trial, so it is
    comparable with search_s. A trial with no completion time (still running
    when the study stopped, or failed) gets None rather than a guess.
    """
    t0 = min((t.datetime_start for t in study.trials
              if t.datetime_start is not None), default=None)

    def elapsed(t):
        if t0 is None or t.datetime_complete is None:
            return None
        return round((t.datetime_complete - t0).total_seconds(), 2)

    hist = [{"n": t.number,
             "state": t.state.name,
             "rmse": None if t.value is None else round(float(t.value), 6),
             "elapsed_s": elapsed(t),
             "params": t.params}
            for t in study.trials]
    # default=str so a numpy scalar or an enum in params cannot abort a search
    # that has already been paid for
    return json.dumps(hist, separators=(",", ":"), default=str)


def run_one(fam, D, tr, va, te, seed, device, mode, n_trials, patience,
            cap_seconds, trial_ceiling):
    """Search under the chosen stopping rule, then one scored fit on `test`."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    t_start = time.perf_counter()
    deadline = t_start + cap_seconds
    history = []

    def objective(trial):
        params = M.suggest(fam, trial)
        remaining = max(5.0, deadline - time.perf_counter())
        out = M.fit_predict(fam, params, D, tr, va, te, seed=seed, device=device,
                            max_seconds=min(trial_ceiling, remaining))
        rmse = float(np.sqrt(((D.y[va] - out["valid"]) ** 2).mean()))
        history.append({"rmse": rmse, "elapsed_s": time.perf_counter() - t_start})
        return rmse

    stop_reason = {"value": "completed"}

    def n_complete(study) -> int:
        """Trials that actually produced a score.

        optuna counts a failed trial towards n_trials, and the search runs
        under catch=(Exception,), so asking for `n_trials=N` would hand a
        family with one flaky configuration fewer than N real evaluations.
        E1's whole premise is that every family gets the SAME number of
        evaluations, so the stopping rule counts COMPLETE trials instead.
        """
        return sum(1 for t in study.trials
                   if t.state == optuna.trial.TrialState.COMPLETE)

    def trials_stop(study, trial):
        if n_complete(study) >= n_trials:
            stop_reason["value"] = "completed"
            study.stop()

    def patience_stop(study, trial):
        """Stop once `patience` consecutive trials have failed to improve."""
        done = [t for t in study.trials if t.value is not None]
        if len(done) <= patience:
            return
        best_at = int(np.argmin([t.value for t in done]))
        if len(done) - 1 - best_at >= patience:
            stop_reason["value"] = "patience"
            study.stop()

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=5))
    t0 = time.perf_counter()
    if mode == "trials":
        # the cap is a safety net only; it must not bind in a healthy run
        study.optimize(objective, n_trials=None, timeout=cap_seconds,
                       callbacks=[trials_stop], catch=(Exception,))
        if n_complete(study) < n_trials:
            stop_reason["value"] = "cap_seconds"
    else:
        study.optimize(objective, n_trials=None, timeout=cap_seconds,
                       callbacks=[patience_stop], catch=(Exception,))
        if stop_reason["value"] == "completed":
            stop_reason["value"] = "cap_seconds"
    search_s = time.perf_counter() - t0
    n_done = len(study.trials)
    n_ok = n_complete(study)

    if n_ok == 0 or study.best_trial is None:
        raise RuntimeError(f"{fam}: no trial completed")

    best = study.best_trial.params
    out = M.fit_predict(fam, best, D, tr, va, te, seed=seed, device=device,
                        max_seconds=trial_ceiling)
    return {
        "search_s": search_s, "n_trials": n_done, "n_complete": n_ok,
        "stop_reason": stop_reason["value"],
        "trial_history": trial_history(study),
        "best_valid_rmse": study.best_value,
        "final_fit_s": out["fit_s"], "final_predict_s": out["predict_s"],
        "epochs": out["epochs"], "best_params": json.dumps(best),
        "test_pred": out["test"], **metrics(out["test"], D.y[te]),
    }


def append_row(out_path, row):
    """Append one row to the results CSV with its columns kept aligned.

    `to_csv(mode="a", header=False)` writes the dict's values in the dict's
    own order and never looks at the file, so one row with a different key
    set silently shifts every column from there on. Failed combinations carry
    far fewer keys than successful ones, so that is not hypothetical.
    """
    df = pd.DataFrame([row])
    if not out_path.exists():
        df.to_csv(out_path, index=False)
        return
    header = list(pd.read_csv(out_path, nrows=0).columns)
    extra = [c for c in df.columns if c not in header]
    if extra:                       # new keys: rewrite with the union
        full = pd.read_csv(out_path)
        for c in extra:
            full[c] = pd.NA
        full = pd.concat([full, df.reindex(columns=header + extra)],
                         ignore_index=True)
        full.to_csv(out_path, index=False)
        return
    df.reindex(columns=header).to_csv(out_path, mode="a", header=False,
                                      index=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["trials", "convergence"], required=True)
    ap.add_argument("--n-trials", type=int, default=50,
                    help="E1: configurations every family must complete")
    ap.add_argument("--patience", type=int, default=25,
                    help="E2: stop once this many consecutive trials after the "
                         "best one have failed to improve on it, so a search "
                         "whose first trial is the best runs patience + 1 "
                         "trials in total. Checked by vm/check_budget_modes.py")
    ap.add_argument("--cap-seconds", type=float, default=1800.0,
                    help="hard ceiling on the search, per family per fold")
    ap.add_argument("--families", default=",".join(M.ALL_FAMILIES))
    ap.add_argument("--regimes", default="random")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--trial-ceiling", type=float, default=TRIAL_CEILING_DEFAULT)
    ap.add_argument("--out", default=None)
    ap.add_argument("--preds-dir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-wall-seconds", type=float, default=None)
    ap.add_argument("--retry-failed", action="store_true",
                    help="reattempt combinations recorded as failed "
                         "(default: skip them, so --resume makes progress)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="strict")
    args = ap.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    label = (f"trials{args.n_trials}" if args.mode == "trials"
             else f"patience{args.patience}")
    out_path = Path(args.out) if args.out else \
        RW / "results" / f"budgetmode_{label}_{args.tag}.csv"
    preds_dir = Path(args.preds_dir) if args.preds_dir else \
        RW / "results" / f"predictions_budgetmode_{label}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    env = {"device": device,
           "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
           "platform": platform.platform(), "cpu_count": os.cpu_count(),
           "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "(unset)"),
           "torch_threads": torch.get_num_threads(), "torch_version": torch.__version__,
           "mode": args.mode, "n_trials_requested": args.n_trials,
           "patience": args.patience, "cap_seconds": args.cap_seconds}
    print("=" * 78)
    print(f"BUDGET-MODE RUN - {args.mode}")
    print("=" * 78)
    for k, v in env.items():
        print(f"  {k:20s} {v}")

    suf = f"_{args.tag}" if args.tag else ""
    D = M.load_data(args.tag)
    splits = json.loads((RW / "data" / f"cv_splits{suf}.json").read_text())["splits"]
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    regimes = [r.strip() for r in args.regimes.split(",") if r.strip()]
    print(f"  {'dataset':20s} {args.tag}  n={len(D.y)}")

    done, failed = set(), set()
    if args.resume and out_path.exists():
        prev = pd.read_csv(out_path)
        if "status" not in prev.columns:        # written before 2026-12-26
            prev["status"] = "ok"
            prev.to_csv(out_path, index=False)
            print(f"\n  migrated {out_path.name}: added `status`, "
                  f"{len(prev)} existing rows marked ok")
        done = set(zip(prev.loc[prev.status == "ok", "family"],
                       prev.loc[prev.status == "ok", "fold"]))
        failed = set(zip(prev.loc[prev.status == "failed", "family"],
                         prev.loc[prev.status == "failed", "fold"]))
        print(f"\nresuming: {len(done)} complete, {len(failed)} recorded failed")
        if failed and not args.retry_failed:
            print("  failed combinations are SKIPPED "
                  "(pass --retry-failed to attempt them again)")

    skip = done if args.retry_failed else (done | failed)
    # Family-major, not fold-major. A family that kills the interpreter takes
    # the whole leg with it, and under the old fold-major order GCN dying at
    # fold 0 also cost the 15 classical combinations of folds 1-4 that would
    # have succeeded. Grouped by family, a fatal family costs only its own
    # folds and every earlier family is already banked in the bucket.
    todo = [(reg, rep, f, fam)
            for fam in families for reg in regimes
            for rep in range(args.repeats) for f in range(args.folds)
            if (fam, f"{reg}_r{rep}_f{f}") not in skip]
    print(f"to run: {len(todo)} combinations (family-major order)")

    t_start = time.perf_counter()
    for i, (reg, rep, f, fam) in enumerate(todo, 1):
        if args.max_wall_seconds is not None:
            el = time.perf_counter() - t_start
            if el >= args.max_wall_seconds:
                print(f"\n[wall limit] {el:.0f}s >= {args.max_wall_seconds:.0f}s; "
                      f"stopping with {len(todo) - i + 1} combinations still to do")
                break
        fold = f"{reg}_r{rep}_f{f}"
        s = splits[fold]
        tr, va, te = np.array(s["train"]), np.array(s["valid"]), np.array(s["test"])
        # identical to the main benchmark, so the two runs are paired by seed
        seed = 1000 * rep + 10 * f + M.ALL_FAMILIES.index(fam)
        t0 = time.perf_counter()
        try:
            r = run_one(fam, D, tr, va, te, seed, device, args.mode,
                        args.n_trials, args.patience, args.cap_seconds,
                        args.trial_ceiling)
        except Exception as e:
            print(f"[{i}/{len(todo)}] {fold:20s} {fam:10s} FAILED "
                  f"{type(e).__name__}: {e}")
            # A failure that writes nothing is invisible to --resume, so every
            # later leg reattempts it, fails the same way and banks no new
            # rows: the campaign can never reach n_total. Record it instead.
            append_row(out_path, {
                "family": fam, "kind": "deep" if fam in M.DEEP else "classical",
                "representation": M.REPRESENTATION[fam], "regime": reg,
                "repeat": rep, "fold_index": f, "fold": fold, "seed": seed,
                "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
                "total_s": time.perf_counter() - t0,
                "peak_rss_mb": peak_rss_mb(), "status": "failed",
                "error_type": type(e).__name__, "error_msg": str(e)[:300],
                **env})
            continue
        pred = r.pop("test_pred")
        np.save(preds_dir / f"{fam}__{fold}.npy", pred)
        row = {"family": fam, "kind": "deep" if fam in M.DEEP else "classical",
               "representation": M.REPRESENTATION[fam], "regime": reg, "repeat": rep,
               "fold_index": f, "fold": fold, "seed": seed,
               "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
               "total_s": time.perf_counter() - t0, "peak_rss_mb": peak_rss_mb(),
               "status": "ok", **r, **env}
        append_row(out_path, row)
        el = time.perf_counter() - t_start
        print(f"[{i}/{len(todo)}] {fold:20s} {fam:10s} "
              f"trials {r['n_complete']:4d}/{r['n_trials']:<4d} "
              f"search {r['search_s']:7.1f}s  "
              f"stop {r['stop_reason']:11s} r2 {r['r2']:.3f}   "
              f"[elapsed {el/60:.1f} min, eta {el/i*(len(todo)-i)/60:.1f} min]")

    # Count against THIS run's grid, not the whole file. A restricted run
    # (--families GCN --folds 1, as vm/run_gcn_probe.sh uses) shares its CSV
    # with the full campaign, so counting every row against the restricted
    # n_total printed "6/1 combinations complete (600.0%)".
    grid = {(fam, f"{reg}_r{rep}_f{f}")
            for fam in families for reg in regimes
            for rep in range(args.repeats) for f in range(args.folds)}
    n_total = len(grid)
    n_ok = n_bad = 0
    if out_path.exists():
        fin = pd.read_csv(out_path)
        if "status" not in fin.columns:
            fin["status"] = "ok"
        mine = fin[[(r.family, r.fold) in grid for r in fin.itertuples()]]
        n_ok = int((mine.status == "ok").sum())
        n_bad = int((mine.status == "failed").sum())
    print(f"\nprogress: {n_ok}/{n_total} combinations complete "
          f"({100*n_ok/n_total:.1f}%)")
    if n_bad:
        print(f"          {n_bad} recorded FAILED. vm/poll_and_run.sh counts "
              f"CSV rows, so it will treat these as done and stop; that is "
              f"deliberate (a deterministic failure retried for ever banks "
              f"nothing). Fix the cause, then rerun with --retry-failed.")
    print("ALL COMBINATIONS COMPLETE - no further VM required" if n_ok >= n_total
          else f"REMAINING: {n_total - n_ok} combinations - another relay VM is needed")
    print(f"\ntotal wall time: {(time.perf_counter()-t_start)/60:.1f} min")
    print(f"[written] {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
