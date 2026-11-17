#!/usr/bin/env python
"""
Step 7b - External validation on the NCATS set (PubChem AID 1963597).

WHAT IS MEASURED, AND WHY NOT r2
--------------------------------
The external set is out of domain (median nearest-neighbour Tanimoto 0.288,
90% below 0.4) and 37.6% of its values are right-censored at the 120 min assay
ceiling. Two consequences decide the metrics:

  * Censoring creates a third of the set as ties at one value. Rank statistics
    absorb that; squared error does not.
  * The distribution is shifted (NCATS median 54 min, training 29 min), so a
    systematic offset would destroy r2 while leaving ranking intact. Reporting
    both separates "ranks compounds correctly" from "predicts the right
    number", and that separation is itself a result.

PRIMARY    Spearman rho over all compounds; AUC for "reaches the ceiling",
           which uses the censoring as a label instead of fighting it.
SECONDARY  r2 and RMSE on the uncensored subset only, reported WITH the
           selection bias stated: discarding the censored block discards every
           stable compound, so that subset probes only the unstable half.

PROTOCOL
Each family is refitted ONCE on the whole training set using the configuration
frozen from the benchmark (median-performing fold, not the best - picking the
minimum of 25 validation RMSEs is a winner's-curse selection). Deep families
need a validation signal for early stopping, so a fixed 20% stratified slice of
the training set is held out for that purpose only; it is identical across
families so no family gets more data than another.

Usage:
    python 13_external_validation.py --train-tag v2_strict \
        --params results/full-v2-strict.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RW = Path(os.environ.get("HLM_ROOT", "/Users/wangpeihua/Documents/HLM Claude Science"))
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import hlm_models as M  # noqa: E402


def _load(stem: str):
    spec = importlib.util.spec_from_file_location(stem.replace(".py", ""), SRC / stem)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def concat_data(A, B):
    """One Data object with A first, B second, so fit_predict can train on A and
    predict on B by index alone - no new prediction path to get wrong."""
    from dataclasses import replace
    return replace(A,
                   y=np.concatenate([A.y, B.y]),
                   ecfp4=np.concatenate([A.ecfp4, B.ecfp4]),
                   rdkit2d=np.concatenate([A.rdkit2d[:, :0], B.rdkit2d[:, :0]]),
                   graphs=list(A.graphs) + list(B.graphs),
                   smiles=list(A.smiles) + list(B.smiles))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tag", default="v2_strict")
    ap.add_argument("--ext-tag", default="ncats")
    ap.add_argument("--params", default=None,
                    help="completed benchmark CSV supplying the frozen configurations")
    ap.add_argument("--families", default=",".join(M.ALL_FAMILIES))
    ap.add_argument("--valid-fraction", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=20261027,
                    help="model/training seed")
    ap.add_argument("--split-seed", type=int, default=None,
                    help="seed for the early-stopping validation slice; defaults "
                         "to --seed, so the published behaviour is unchanged. Fix "
                         "it and vary --seed to isolate training stochasticity "
                         "from the choice of validation partition.")
    ap.add_argument("--require-params", action="store_true",
                    help="abort instead of silently falling back to hard-coded "
                         "DEFAULTS when --params is missing or unusable. Any run "
                         "whose results are meant to describe the published "
                         "models must set this.")
    ap.add_argument("--preds-dir", default=None,
                    help="directory for ext_pred_<family>.npy; defaults to results/")
    ap.add_argument("--trial-ceiling", type=float, default=3600.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    families = [f.strip() for f in args.families.split(",") if f.strip()]

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    lc = _load("11_learning_curve.py")
    if args.require_params:
        if not args.params or not Path(args.params).exists():
            raise SystemExit(f"FATAL --require-params: no params file at {args.params!r}.\n"
                             "Tuned configurations are unavailable, so this run "
                             "would describe arbitrary defaults.")
    params = lc.tuned_params(args.params, families, args.train_tag)
    if args.require_params:
        default_like = [f for f in families if params[f] == lc.DEFAULTS.get(f)]
        if len(default_like) == len(families):
            raise SystemExit("FATAL --require-params: every family resolved to the "
                             "hard-coded DEFAULTS, so --params was not used.")

    A = M.load_data(args.train_tag)
    B = M.load_data(args.ext_tag)
    ext = pd.read_csv(RW / "data" / f"HLM_{args.ext_tag}.csv")
    assert len(ext) == len(B.y), "external CSV and features disagree in length"
    D = concat_data(A, B)
    nA = len(A.y)

    print("=" * 78)
    print(f"EXTERNAL VALIDATION  |  train {args.train_tag} (n={nA})  "
          f"-> {args.ext_tag} (n={len(B.y)})  |  device {device}")
    print("=" * 78)
    cens = ext.censored.to_numpy().astype(bool)
    print(f"  censored at the assay ceiling: {cens.sum()} ({100*cens.mean():.1f}%)")
    print(f"  nearest-neighbour Tanimoto median {ext.nn_tanimoto.median():.3f}  "
          f"({100*(ext.nn_tanimoto < 0.4).mean():.0f}% below 0.4 - out of domain)")

    # one stratified internal validation slice, shared by every family
    split_seed = args.seed if args.split_seed is None else args.split_seed
    rng = np.random.default_rng(split_seed)
    dec = pd.qcut(A.y, q=10, labels=False, duplicates="drop")
    va = np.concatenate([rng.permutation(np.where(dec == d)[0])[
        :max(1, int(round(args.valid_fraction * (dec == d).sum())))]
        for d in np.unique(dec)])
    tr = np.setdiff1d(np.arange(nA), va)
    te = np.arange(nA, nA + len(B.y))
    print(f"  fit on {len(tr)} compounds, {len(va)} held for early stopping only")
    print(f"  model seed {args.seed}, validation-split seed {split_seed}\n")

    preds_dir = Path(args.preds_dir) if args.preds_dir else RW / "results"
    preds_dir.mkdir(parents=True, exist_ok=True)

    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    rows = []
    for fam in families:
        t0 = time.perf_counter()
        try:
            o = M.fit_predict(fam, params[fam], D, tr, va, te, seed=args.seed,
                              device=device, max_seconds=args.trial_ceiling)
        except Exception as e:
            print(f"  {fam:10s} FAILED {type(e).__name__}: {e}")
            continue
        wall = time.perf_counter() - t0
        p, obs = np.asarray(o["test"]), D.y[te]

        rho_all = spearmanr(p, obs).statistic
        # AUC: can the model rank the censored (ceiling-reaching) compounds highest?
        auc = roc_auc_score(cens.astype(int), p) if 0 < cens.sum() < len(cens) else np.nan
        u = ~cens
        ss_res = float(((obs[u] - p[u]) ** 2).sum())
        ss_tot = float(((obs[u] - obs[u].mean()) ** 2).sum())
        rows.append(dict(
            family=fam, kind="deep" if fam in M.DEEP else "classical",
            model_seed=args.seed, split_seed=split_seed,
            representation=M.REPRESENTATION[fam], n_train=len(tr), n_ext=len(obs),
            spearman_all=rho_all,
            auc_ceiling=auc,
            spearman_uncensored=spearmanr(p[u], obs[u]).statistic,
            r2_uncensored=1 - ss_res / ss_tot,
            rmse_uncensored=float(np.sqrt(((obs[u] - p[u]) ** 2).mean())),
            bias_ln=float((p - obs).mean()),
            fit_s=o["fit_s"], wall_s=wall, device=device))
        np.save(preds_dir / f"ext_pred_{fam}.npy", p)
        print(f"  {fam:10s} rho_all {rho_all:+.3f}  AUC {auc:.3f}  "
              f"r2_unc {rows[-1]['r2_uncensored']:+.3f}  "
              f"bias {rows[-1]['bias_ln']:+.2f} ln  [{wall:.0f}s]")

    R = pd.DataFrame(rows)
    out = Path(args.out) if args.out else RW / "results" / "external_validation_ncats.csv"
    R.to_csv(out, index=False)
    print(f"\n[written] {out}")
    if len(R):
        print("\nranking by Spearman over all compounds (the primary metric):")
        for _, r in R.sort_values("spearman_all", ascending=False).iterrows():
            print(f"   {r.family:10s} {r['kind']:9s} rho {r.spearman_all:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
