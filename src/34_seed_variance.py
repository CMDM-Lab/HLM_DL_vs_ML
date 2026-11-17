#!/usr/bin/env python3
"""Seed robustness of the external ranking inversion.

Answers the review point that the published external refit used one seed, so
its bootstrap intervals cover resampling of the 894 test compounds but not the
stochasticity of training. Five model seeds share one fixed validation split,
so the only varying term is initialisation and batch order.

Input   results/seeds/seeds2-v2-strict.csv     (8 families x 5 seeds)
        or a path given as argv[1]
        results/external_validation_ncats.csv  (the published single refit)
Output  results/seed_variance_summary.csv
        results/seed_variance_contrast.csv
"""
from __future__ import annotations
import pathlib

import numpy as np
import pandas as pd

RW = pathlib.Path(__file__).resolve().parents[1]
R = RW / "results"
import sys
SRC = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else \
    R / "seeds" / "seeds2-v2-strict.csv"
PUB_SEED = 20261027

S = pd.read_csv(SRC)
PUB = pd.read_csv(R / "external_validation_ncats.csv").set_index("family")
XB = pd.read_csv(R / "leg10_external_bootstrap.csv").set_index("family") \
    if (R / "leg10_external_bootstrap.csv").exists() else None

n_seeds = S.model_seed.nunique()
print(f"{len(S)} refits = {S.family.nunique()} families x {n_seeds} seeds; "
      f"validation split seed fixed at {sorted(S.split_seed.unique())}")

# ------------------------------------------------- 1 reproduction control
rep = S[S.model_seed == PUB_SEED].set_index("family")
if len(rep):
    c = pd.DataFrame({"published": PUB.spearman_all, "rerun": rep.spearman_all})
    c["delta"] = c.rerun - c.published
    print(f"\n=== 1. re-running the published seed {PUB_SEED} on the same VM image ===")
    print(c.round(4).to_string())
    print(f"  max |delta| {c.delta.abs().max():.4f} "
          f"(0 would mean the refit is bit-reproducible on this hardware)")

# ------------------------------------------------- 2 per-family spread
g = S.groupby(["family", "kind"]).agg(
    rho_mean=("spearman_all", "mean"), rho_sd=("spearman_all", "std"),
    rho_min=("spearman_all", "min"), rho_max=("spearman_all", "max"),
    auc_mean=("auc_ceiling", "mean"), auc_sd=("auc_ceiling", "std"),
    n=("spearman_all", "size")).reset_index().sort_values("rho_mean", ascending=False)
g["published"] = g.family.map(PUB.spearman_all)
if XB is not None and {"lo95", "hi95"} <= set(XB.columns):
    g["boot_halfwidth"] = g.family.map((XB.hi95 - XB.lo95) / 2)
    g["sd_vs_boot"] = g.rho_sd / g.boot_halfwidth
g.round(4).to_csv(R / "seed_variance_summary.csv", index=False)
print(f"\n=== 2. external Spearman rho over {n_seeds} model seeds ===")
print(g.round(4).to_string(index=False))

# ------------------------------------------------- 3 does the inversion hold?
rows = []
for s, d in S.groupby("model_seed"):
    dp = d[d.kind == "deep"].spearman_all.mean()
    cl = d[d.kind == "classical"].spearman_all.mean()
    best = d.sort_values("spearman_all", ascending=False).family.iloc[0]
    cb = d[d.family == "ChemBERTa"]
    rows.append(dict(model_seed=s, deep_mean=dp, classical_mean=cl,
                     contrast=dp - cl, top_family=best,
                     chemberta_rho=float(cb.spearman_all.iloc[0]) if len(cb) else np.nan,
                     chemberta_rank=int(d.spearman_all.rank(ascending=False)
                                        [d.family == "ChemBERTa"].iloc[0]) if len(cb) else -1))
K = pd.DataFrame(rows)
K.round(4).to_csv(R / "seed_variance_contrast.csv", index=False)
print(f"\n=== 3. deep minus classical, one row per seed ===")
print(K.round(4).to_string(index=False))
print(f"\n  contrast mean {K.contrast.mean():+.4f}  sd {K.contrast.std():.4f}  "
      f"range {K.contrast.min():+.4f} to {K.contrast.max():+.4f}")
print(f"  seeds in which the contrast is positive : {(K.contrast > 0).sum()}/{len(K)}")
print(f"  seeds in which a deep family ranks first: "
      f"{K.top_family.isin(['ChemBERTa', 'DMPNN', 'GCN', 'MLP']).sum()}/{len(K)}")
print(f"  ChemBERTa rank across seeds             : "
      f"{sorted(K.chemberta_rank.tolist())}")

det = g[g.rho_sd.fillna(0) < 1e-9].family.tolist()
print(f"\n  seed-invariant families (sd < 1e-9): {det or 'none'}")
print(f"\n[written] results/seed_variance_summary.csv, seed_variance_contrast.csv")
