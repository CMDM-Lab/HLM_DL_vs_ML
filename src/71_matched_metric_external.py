#!/usr/bin/env python
"""Revision analysis 2 - internal against external on one metric and one scale.

Answers Reviewer 2 comment 1.

The submitted Table 4 compared internal r2 with external Spearman rho, which is
not a like-for-like comparison and so cannot by itself establish a reordering.
Two corrections are applied here.

1. MATCHED METRIC. Per-fold Spearman correlations were computed by the
   benchmark and stored in results/full-strict.csv but never reported. They
   are reported here, so internal and external performance are compared on the
   same rank statistic.

2. MATCHED CENSORING. The NCATS screen right-censors 37.5% of its values at a
   120-minute assay ceiling. The internal data are re-scored with the same
   ceiling imposed - observed values clipped at ln(2 h), and an AUC computed
   for the censored-versus-uncensored contrast at that threshold - so that both
   settings carry the same censoring.

The question the script answers is whether the internal-to-external reordering
survives both corrections, or whether it was an artifact of the mismatch.

Outputs
    results/revision/revision_internal_vs_external_matched.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revision_common import (CEILING_LN, FAMILIES, banner, dataset, external,
                             fold_prediction, out_dir, per_fold, provenance,
                             splits)


def main() -> int:
    banner("REVISION 2 - internal vs external on a matched metric and scale")
    provenance()

    df = per_fold()
    dat = dataset()
    sp = splits()
    y = dat["ln_t_half"].to_numpy()

    frac = float(np.mean(y >= CEILING_LN))
    print(f"\ninternal compounds at or above the 120-minute ceiling: "
          f"{frac*100:.1f}% of {len(y)}")

    rows = []
    for fam in FAMILIES:
        raw, cens, aucs = [], [], []
        for rep in range(5):
            for f in range(5):
                key = f"random_r{rep}_f{f}"
                te = np.asarray(sp[key]["test"], dtype=int)
                p = fold_prediction(fam, key)
                yt = y[te]
                if len(p) != len(yt):
                    raise SystemExit(f"{fam} {key}: {len(p)} predictions "
                                     f"for {len(yt)} test compounds")
                raw.append(st.spearmanr(yt, p).statistic)
                # impose the external set's ceiling on the internal observations
                cens.append(st.spearmanr(np.minimum(yt, CEILING_LN), p).statistic)
                lab = (yt >= CEILING_LN).astype(int)
                if 0 < lab.sum() < len(lab):
                    aucs.append(roc_auc_score(lab, p))
        rows.append({"family": fam,
                     "sp_internal": float(np.mean(raw)),
                     "sp_internal_sd": float(np.std(raw, ddof=1)),
                     "sp_internal_censored": float(np.mean(cens)),
                     "auc_internal_120min": float(np.mean(aucs))})
    I = pd.DataFrame(rows).set_index("family")
    I["r2_internal"] = df.query("regime == 'random'").groupby("family").r2.mean()

    E = pd.read_csv(Path(__file__).resolve().parents[1] /
                    "results" / "external_validation_ncats.csv").set_index("family")
    M = I.join(E[["spearman_all", "auc_ceiling", "spearman_uncensored",
                  "r2_uncensored"]])

    for col, name in [("r2_internal", "rank_int_r2"),
                      ("sp_internal", "rank_int_sp"),
                      ("sp_internal_censored", "rank_int_sp_cens"),
                      ("auc_internal_120min", "rank_int_auc"),
                      ("spearman_all", "rank_ext_sp"),
                      ("auc_ceiling", "rank_ext_auc")]:
        M[name] = M[col].rank(ascending=False).astype(int)
    M["shift_sp"] = M.rank_int_sp - M.rank_ext_sp

    print("\n--- matched metric (Spearman) and matched censoring (120-min ceiling) ---")
    cols = ["r2_internal", "sp_internal", "sp_internal_censored",
            "auc_internal_120min", "spearman_all", "auc_ceiling",
            "rank_int_sp", "rank_ext_sp", "shift_sp"]
    print(M.sort_values("rank_int_sp")[cols].round(4).to_string())

    print("\n--- rank correlation between the internal and external orderings ---")
    tests = [("r2_internal", "spearman_all", "internal r2   vs external rho (as submitted)"),
             ("sp_internal", "spearman_all", "internal rho  vs external rho (matched metric)"),
             ("sp_internal_censored", "spearman_all",
              "internal rho  vs external rho (matched metric + censoring)"),
             ("auc_internal_120min", "auc_ceiling",
              "internal AUC  vs external AUC (matched metric + censoring)"),
             ("sp_internal", "spearman_uncensored",
              "internal rho  vs external rho, uncensored subset only")]
    cors = []
    for a, b, lab in tests:
        r, p = st.spearmanr(M[a], M[b])
        cors.append({"comparison": lab, "rho": float(r), "p": float(p), "n": len(M)})
        print(f"  {lab:<58} rho = {r:+.3f}  p = {p:.3f}")

    o = out_dir()
    M.reset_index().to_csv(o / "revision_internal_vs_external_matched.csv", index=False)
    pd.DataFrame(cors).to_csv(o / "revision_internal_external_rank_correlations.csv",
                              index=False)
    print(f"\n[written] {o / 'revision_internal_vs_external_matched.csv'}")
    print(f"[written] {o / 'revision_internal_external_rank_correlations.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
