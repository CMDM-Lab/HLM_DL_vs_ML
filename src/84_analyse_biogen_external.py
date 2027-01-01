#!/usr/bin/env python
"""Revision experiment E4, step 2 - rank metrics on the Biogen external set.

Run after vm/run_e4_biogen_external.sh has produced
results/external_validation_biogen.csv and results/predictions_ext_biogen/.

Reports Spearman, Kendall and AUC only. r2, RMSE, MAE and bias are dropped:
the target in data/HLM_biogen.csv is a rank surrogate with an arbitrary
offset (see src/82), so those four are not interpretable and quoting them
would be an error. The same restriction is why the comparison with NCATS is
made on Spearman and AUC rather than on r2.

The question this answers: NCATS and Biogen sit at the same chemical distance
from the training set (nearest-neighbour Tanimoto median 0.288 and 0.287) but
come from different laboratories under different protocols. If the deep
families lead on both, chemical distance is what the inversion tracks. If they
lead on one only, the laboratory is doing part of the work, and the submitted
manuscript's reading has to be qualified.

Outputs
    results/revision/revision_biogen_external.csv
    results/revision/revision_two_external_sets.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revision_common import (CLASSICAL, DEEP, FAMILIES, RW, banner, out_dir,
                             provenance)

N_BOOT, SEED = 2000, 20261225


def main() -> int:
    banner("REVISION E4 step 2 - the Biogen external set, rank metrics only")
    provenance()

    ext = pd.read_csv(RW / "data" / "HLM_biogen.csv")
    pdir = RW / "results" / "predictions_ext_biogen"
    if not pdir.exists():
        raise SystemExit(f"missing {pdir}; run vm/run_e4_biogen_external.sh first")
    y = ext.ln_t_half.to_numpy()                 # rank surrogate, see src/82
    cens = ext.censored.to_numpy().astype(bool)
    unc = ~cens
    print(f"\n{len(ext)} compounds, {int(cens.sum())} censored "
          f"({100*cens.mean():.1f}%) at the assay limit")

    auc_oracle = float(roc_auc_score(cens.astype(int), y))
    if auc_oracle < 0.999:
        raise SystemExit(
            f"auc_limit sign check failed: scoring the true target gives "
            f"{auc_oracle:.4f}, expected 1.0. `censored` must mark the long-t_half "
            f"end and the score must be the predicted ln t_half, matching "
            f"roc_auc_score(label, p) in src/71 and src/72.")
    print(f"auc_limit sign check: true target scores {auc_oracle:.4f} (expect 1.0)")

    P = {f: np.load(pdir / f"ext_pred_{f}.npy") for f in FAMILIES}
    rows = []
    for f in FAMILIES:
        p = P[f]
        rows.append({
            "family": f,
            "kind": "deep" if f in DEEP else "classical",
            "spearman_all": float(st.spearmanr(y, p).statistic),
            "kendall_all": float(st.kendalltau(y, p, variant="b").statistic),
            "auc_limit": float(roc_auc_score(cens.astype(int), p)),
            "spearman_uncensored": float(st.spearmanr(y[unc], p[unc]).statistic),
            "kendall_uncensored": float(st.kendalltau(y[unc], p[unc], variant="b").statistic),
        })
    B = pd.DataFrame(rows).set_index("family").sort_values("spearman_all",
                                                           ascending=False)
    print("\n--- Biogen external set (rank metrics only) ---")
    print(B.round(4).to_string())

    # paired bootstrap over compounds, one resample index shared by all families
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(y), (N_BOOT, len(y)))
    def contrast(a, b):
        d = []
        for r in idx:
            ya = y[r]
            d.append(np.mean([st.spearmanr(ya, P[f][r]).statistic for f in a])
                     - np.mean([st.spearmanr(ya, P[f][r]).statistic for f in b]))
        d = np.array(d)
        return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    m, lo, hi = contrast(DEEP, CLASSICAL)
    print(f"\ndeep - classical, Spearman: {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")
    print("  (NCATS, for comparison: +0.129, 95% CI +0.090 to +0.166)")

    B.reset_index().to_csv(out_dir() / "revision_biogen_external.csv", index=False)

    # side by side with NCATS
    nc = pd.read_csv(RW / "results" / "external_validation_ncats.csv").set_index("family")
    both = pd.DataFrame({
        "spearman_ncats": nc.spearman_all,
        "spearman_biogen": B.spearman_all,
    })
    both["rank_ncats"] = both.spearman_ncats.rank(ascending=False).astype(int)
    both["rank_biogen"] = both.spearman_biogen.rank(ascending=False).astype(int)
    r, p = st.spearmanr(both.spearman_ncats, both.spearman_biogen)
    print("\n--- the two external sets side by side ---")
    print(both.round(4).to_string())
    print(f"agreement between the two external orderings: rho = {r:+.3f}, p = {p:.3f}")
    both.reset_index().to_csv(out_dir() / "revision_two_external_sets.csv", index=False)
    print(f"\n[written] {out_dir() / 'revision_biogen_external.csv'}")
    print(f"[written] {out_dir() / 'revision_two_external_sets.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
