#!/usr/bin/env python3
"""
46_consensus_errors.py

The manuscript reports that the eight families mispredict the same compounds
(mean off-diagonal residual correlation 0.91) but never says which compounds
those are.  This characterizes them.

Per-family signed residuals are rebuilt from the saved prediction arrays
exactly as src/21_residuals.py does: each compound sits in one test fold per
repeat, so averaging its residual over the five repeats of the random split
gives one value per compound per family.

  consensus-hard = worst decile by mean absolute residual over the 8 families

Reported: how many families independently rank each hard compound in their own
worst decile, the signed direction of the error, and how the subset differs
from the rest in target value, applicability-domain proximity, replicate
support and twelve physicochemical properties.  Differences are quoted as
Cohen's d with a 10,000-sample bootstrap interval.

    python src/46_consensus_errors.py

Writes results/consensus_error_subset_v2_strict.csv (one row per compound) and
results/consensus_error_contrasts_v2_strict.csv (one row per variable).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
PRED = R / "predictions_full_v2_strict"
TAG = "v2_strict"
REPEATS, FOLDS = 5, 5
DECILE = 0.90
N_BOOT = 10_000
SEED = 20261114

PROPS = ["MW", "cLogP", "TPSA", "HBD", "HBA", "RotB", "AromaticRings",
         "FractionCsp3", "HeavyAtoms", "QED"]


def cohen_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / sp if sp > 0 else np.nan


def boot_d(a, b, rng):
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        out[i] = cohen_d(rng.choice(a, len(a), replace=True),
                         rng.choice(b, len(b), replace=True))
    return np.nanpercentile(out, [2.5, 97.5])


def main():
    D = pd.read_csv(ROOT / "data" / "recurated_v2" / f"HLM_{TAG}.csv")
    y = D.ln_t_half.to_numpy()
    splits = json.loads((ROOT / "data" / f"cv_splits_{TAG}.json").read_text())["splits"]
    families = sorted({f.name.split("__")[0] for f in PRED.glob("*.npy")})

    res = {f: np.full((len(y), REPEATS), np.nan) for f in families}
    for fam in families:
        for rep in range(REPEATS):
            for k in range(FOLDS):
                fold = f"random_r{rep}_f{k}"
                path = PRED / f"{fam}__{fold}.npy"
                if not path.exists():
                    continue
                te = np.array(splits[fold]["test"])
                res[fam][te, rep] = np.load(path) - y[te]

    M = pd.DataFrame({f: np.nanmean(v, axis=1) for f, v in res.items()})
    M["mol_id"] = np.arange(len(y))
    M = M.dropna().reset_index(drop=True)
    fams = [c for c in M.columns if c != "mol_id"]

    A = M[fams].abs()
    M["mean_abs_err"] = A.mean(axis=1)
    M["mean_signed"] = M[fams].mean(axis=1)

    cut = M.mean_abs_err.quantile(DECILE)
    M["hard"] = M.mean_abs_err >= cut

    # how many families independently put the compound in their own worst decile
    own = pd.DataFrame({f: A[f] >= A[f].quantile(DECILE) for f in fams})
    M["n_families_worst_decile"] = own.sum(axis=1)

    # ---------------------------------------------------------------- joins
    props = pd.read_csv(R / f"step6_properties_{TAG}.csv")
    err = pd.read_csv(R / f"benchmark_per_compound_error_{TAG}.csv")
    M = (M.merge(props[["mol_id"] + PROPS], on="mol_id", how="left")
           .merge(err[["mol_id", "nn_tanimoto"]], on="mol_id", how="left")
           .merge(D[["mol_id", "ln_t_half", "n_records", "murcko_scaffold",
                     "class_3", "canonical_smiles"]], on="mol_id", how="left"))

    H = M[M.hard]
    Rst = M[~M.hard]
    rng = np.random.default_rng(SEED)

    rows = []
    for var in ["ln_t_half", "nn_tanimoto", "n_records"] + PROPS:
        a = H[var].dropna().to_numpy(float)
        b = Rst[var].dropna().to_numpy(float)
        lo, hi = boot_d(a, b, rng)
        rows.append({"variable": var, "hard_mean": a.mean(), "rest_mean": b.mean(),
                     "difference": a.mean() - b.mean(), "cohen_d": cohen_d(a, b),
                     "d_lo95": lo, "d_hi95": hi})
    C = pd.DataFrame(rows).sort_values("cohen_d", key=abs, ascending=False)

    # ----------------------------------------------------------- scaffolds
    sc_hard = H.murcko_scaffold.value_counts()
    rep_sc = int((sc_hard >= 2).sum())
    in_rep = int(sc_hard[sc_hard >= 2].sum())

    # ---------------------------------------- decile profiles and classes
    # The mean shift in ln t-half understates the structure: the subset piles
    # up at BOTH ends of the target range, so the decile profile is the honest
    # summary and is written out rather than quoted from a mean.
    prof = []
    for var, lab in [("ln_t_half", "target"), ("nn_tanimoto", "ad")]:
        dec = pd.qcut(M[var], 10, labels=False, duplicates="drop")
        for k, v in M.groupby(dec).hard.mean().items():
            prof.append({"variable": lab, "decile": int(k) + 1,
                         "pct_consensus_hard": 100 * v,
                         "n": int((dec == k).sum())})
    P = pd.DataFrame(prof)

    # class_3 comes from the dataset so the shares match the rest of the paper
    cls = pd.DataFrame({
        "hard": M[M.hard].class_3.value_counts(normalize=True),
        "all": M.class_3.value_counts(normalize=True)}).mul(100).round(1)

    M.round(4).to_csv(R / f"consensus_error_subset_{TAG}.csv", index=False)
    C.round(4).to_csv(R / f"consensus_error_contrasts_{TAG}.csv", index=False)
    P.round(2).to_csv(R / f"consensus_error_deciles_{TAG}.csv", index=False)

    print("\nshare of each decile that is consensus-hard (%)")
    for lab in ("target", "ad"):
        g = P[P.variable == lab]
        print(f"  {lab:7s} " + "  ".join(
            f"D{int(r.decile)}:{r.pct_consensus_hard:.0f}" for _, r in g.iterrows()))
    print("\nstability class (%)")
    print(cls.to_string())

    off = M[fams].corr().values
    print(f"families: {', '.join(fams)}")
    print(f"compounds with predictions: {len(M):,}")
    print(f"mean off-diagonal residual correlation: "
          f"{off[np.triu_indices_from(off, 1)].mean():.3f}")
    print(f"\nconsensus-hard subset: {len(H)} compounds "
          f"(mean |error| >= {cut:.3f} ln-units, worst decile)")
    print(f"  mean |error| hard {H.mean_abs_err.mean():.3f} vs "
          f"rest {Rst.mean_abs_err.mean():.3f} ln-units")
    print(f"  families placing them in their OWN worst decile: "
          f"median {H.n_families_worst_decile.median():.0f} of {len(fams)}, "
          f"mean {H.n_families_worst_decile.mean():.2f}")
    print(f"  at least 6 of 8 families: "
          f"{100 * (H.n_families_worst_decile >= 6).mean():.1f}% of the subset")
    print(f"  mean signed residual hard {H.mean_signed.mean():+.3f} vs "
          f"rest {Rst.mean_signed.mean():+.3f} ln-units "
          f"({(H.mean_signed > 0).mean() * 100:.0f}% over-predicted)")
    print(f"\n  scaffolds: {H.murcko_scaffold.nunique()} distinct among "
          f"{len(H)} hard compounds; {rep_sc} scaffolds carry 2 or more "
          f"({in_rep} compounds, {100 * in_rep / len(H):.1f}%)")

    print("\nhard vs rest, ranked by |Cohen's d|")
    print(f"{'variable':16s} {'hard':>9s} {'rest':>9s} {'d':>7s}  95% CI")
    for _, r in C.iterrows():
        print(f"{r.variable:16s} {r.hard_mean:9.3f} {r.rest_mean:9.3f} "
              f"{r.cohen_d:7.3f}  [{r.d_lo95:+.3f}, {r.d_hi95:+.3f}]")

    print(f"\n[written] consensus_error_subset_{TAG}.csv")
    print(f"[written] consensus_error_contrasts_{TAG}.csv")


if __name__ == "__main__":
    main()
