#!/usr/bin/env python
"""Derive the per-compound residual tables from the saved predictions.

These two tables carry the paper's strongest claim - that every model family
mispredicts the same compounds - and they were originally produced in an
interactive session, leaving no script a reader could run. Everything here is
recomputed from the released prediction arrays, the fold indices and the
dataset.

    results/benchmark_residual_correlation_v2_strict.csv   8 x 8 matrix
    results/benchmark_per_compound_error_v2_strict.csv     one row per compound

    python src/21_residuals.py
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

RW = Path(Path(__file__).resolve().parents[1])
R = RW / "results"
PRED = R / "predictions_full_v2_strict"
TAG = "v2_strict"
REPEATS, FOLDS = 5, 5


def main() -> int:
    D = pd.read_csv(RW / "data" / "recurated_v2" / f"HLM_{TAG}.csv")
    y = D.ln_t_half.to_numpy()
    splits = json.loads((RW / "data" / f"cv_splits_{TAG}.json").read_text())["splits"]
    families = sorted({f.name.split("__")[0] for f in PRED.glob("*.npy")})
    if not families:
        print(f"no prediction arrays in {PRED.relative_to(RW)}")
        return 1

    # Each compound is in exactly one test fold per repeat, so averaging its
    # residual over the five repeats gives one value per compound per family.
    res = {f: np.full((len(y), REPEATS), np.nan) for f in families}
    acc = np.zeros(len(y))
    cnt = np.zeros(len(y))
    for fam in families:
        for rep in range(REPEATS):
            for k in range(FOLDS):
                fold = f"random_r{rep}_f{k}"
                path = PRED / f"{fam}__{fold}.npy"
                if not path.exists():
                    continue
                te = np.array(splits[fold]["test"])
                p = np.load(path)
                res[fam][te, rep] = p - y[te]
                acc[te] += np.abs(p - y[te])
                cnt[te] += 1

    M = pd.DataFrame({f: np.nanmean(v, axis=1) for f, v in res.items()}).dropna()
    order = list(M.mean().index)
    M[order].corr().round(4).to_csv(
        R / f"benchmark_residual_correlation_{TAG}.csv")

    ad = pd.read_csv(R / f"step6_applicability_domain_{TAG}.csv")
    nn = ad[ad.regime == "random"].groupby("mol_id").nn_tanimoto.mean()
    out = pd.DataFrame({
        "mol_id": np.arange(len(y)),
        "ln_t_half": y,
        "mean_abs_err": np.divide(acc, cnt, out=np.full_like(acc, np.nan), where=cnt > 0),
    })
    out["nn_tanimoto"] = out.mol_id.map(nn)
    out.round(4).to_csv(R / f"benchmark_per_compound_error_{TAG}.csv", index=False)

    v = M[order].corr().values
    off = v[np.triu_indices_from(v, 1)]
    print(f"[written] benchmark_residual_correlation_{TAG}.csv "
          f"({len(order)} families, mean off-diagonal r = {off.mean():.3f})")
    print(f"[written] benchmark_per_compound_error_{TAG}.csv "
          f"({len(out):,} compounds, {int((cnt > 0).sum()):,} with predictions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
