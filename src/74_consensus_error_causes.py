#!/usr/bin/env python
"""Revision analysis 5 - what the eight families get wrong together, and why.

Answers Reviewer 1 comment 5, and the part of Reviewer 2 comment 3 that asks
whether the correlated residuals reflect measurement noise or shared omission
of assay conditions.

The submitted manuscript showed that the 261 consensus-hard compounds differ
from the rest only in distance to the training data and in sitting at the
extremes of the target range, and that no physicochemical property separates
them. Reviewer 1 asked us to go further and distinguish four candidate causes:
descriptor limitation, missing mechanism, experimental variability, missing
biological information. Three testable consequences are examined here.

1. STRUCTURAL ALERTS. Every MACCS key present in at least 25 compounds is
   tested for enrichment in the consensus-hard subset with Fisher's exact test
   under Benjamini-Hochberg control. A negative result is reported as such: it
   is informative, because it is what rules out a chemotype explanation.

2. ASSAY CLUSTERING. If the shared error came mainly from unreported protocol
   differences, compounds from the same source assay would be wrong together.
   The intraclass correlation of the consensus residual across source assays
   measures that directly, with a permutation null.

3. MISSING PROTOCOL FIELDS. Whether consensus-hard compounds are enriched
   among assays that do not report incubation time or substrate concentration.

Outputs
    results/revision/revision_structural_alerts.csv
    results/revision/revision_assay_clustering.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revision_common import RW, banner, dataset, out_dir, provenance

MIN_COUNT, N_PERM, SEED = 25, 10000, 20261225


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p values."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    run = 1.0
    for rank, idx in enumerate(order[::-1]):
        run = min(run, p[idx] * n / (n - rank))
        adj[idx] = run
    return adj


def main() -> int:
    banner("REVISION 5 - causes of the shared error")
    provenance()

    sub = pd.read_csv(RW / "results" / "consensus_error_subset_strict.csv")
    hard = sub.hard.astype(bool)
    print(f"\n{len(sub)} compounds, {int(hard.sum())} consensus-hard "
          f"({100*hard.mean():.1f}%)")
    print(f"mean |error|: hard {sub.loc[hard,'mean_abs_err'].mean():.3f} "
          f"vs rest {sub.loc[~hard,'mean_abs_err'].mean():.3f} ln-units")

    # ---- 1. structural alerts ---------------------------------------------
    from rdkit import Chem, RDLogger
    from rdkit.Chem import MACCSkeys
    RDLogger.DisableLog("rdApp.*")

    keys = []
    ok = []
    for smi in sub.canonical_smiles:
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        ok.append(m is not None)
        keys.append(np.array(MACCSkeys.GenMACCSKeys(m), dtype=bool) if m is not None
                    else np.zeros(167, dtype=bool))
    K = np.vstack(keys)
    ok = np.array(ok)
    print(f"MACCS keys computed for {int(ok.sum())} of {len(sub)} structures")

    rows = []
    for j in range(K.shape[1]):
        col = K[:, j] & ok
        n = int(col.sum())
        if n < MIN_COUNT or n > int(ok.sum()) - MIN_COUNT:
            continue
        a = int((col & hard.to_numpy()).sum())           # key present, hard
        b = int((col & ~hard.to_numpy()).sum())          # key present, not hard
        c = int((~col & ok & hard.to_numpy()).sum())     # key absent, hard
        d = int((~col & ok & ~hard.to_numpy()).sum())    # key absent, not hard
        odds, p = st.fisher_exact([[a, b], [c, d]])
        rows.append({"maccs_key": j, "n_present": n, "n_hard_with_key": a,
                     "pct_hard_with_key": 100 * a / n,
                     "pct_hard_overall": 100 * hard.mean(),
                     "odds_ratio": float(odds), "p": float(p)})
    A = pd.DataFrame(rows)
    A["p_bh"] = bh(A.p.to_numpy())
    A = A.sort_values("p")
    n_sig = int((A.p_bh < 0.05).sum())
    print(f"\n--- structural alerts: {len(A)} MACCS keys tested "
          f"(present in >= {MIN_COUNT} compounds) ---")
    print(f"significant after Benjamini-Hochberg at 0.05: {n_sig}")
    print(A.head(8).round(4).to_string(index=False))
    if n_sig == 0:
        print("\nNo substructure is enriched in the consensus-hard subset once "
              "multiplicity is controlled. The shared error is not a chemotype.")
    A.to_csv(out_dir() / "revision_structural_alerts.csv", index=False)

    # ---- 2. does the shared error cluster by source assay? -----------------
    dat = dataset()[["mol_id", "assay_chembl_id", "document_chembl_id"]]
    m = sub.merge(dat, on="mol_id", how="left")
    m = m.dropna(subset=["assay_chembl_id"])
    g = m.groupby("assay_chembl_id").mean_abs_err
    sizes = g.size()
    big = sizes[sizes >= 5].index
    mm = m[m.assay_chembl_id.isin(big)]
    print(f"\n--- clustering of the consensus error by source assay ---")
    print(f"{len(big)} assays contribute at least 5 compounds "
          f"({len(mm)} of {len(m)} compounds)")

    def anova(frame: pd.DataFrame) -> tuple[float, float]:
        """One-way ANOVA of the per-compound error across source assays.

        Returns (F, ICC). The clamped variance-components form of the ICC is
        degenerate here - between-assay variance sits below within-assay
        variance, so a max(0, .) estimate pins both the observed value and
        every permutation at zero and the test says nothing. F is reported
        instead, with an unclamped ICC alongside it, so that a null result is
        distinguishable from a broken statistic.
        """
        grand = frame.mean_abs_err.mean()
        gm = frame.groupby("assay_chembl_id").mean_abs_err
        n = gm.size()
        k = len(n)
        ss_b = float((n * (gm.mean() - grand) ** 2).sum())
        ss_w = float(((frame.mean_abs_err
                       - frame.groupby("assay_chembl_id").mean_abs_err.transform("mean"))
                      ** 2).sum())
        ms_b = ss_b / (k - 1)
        ms_w = ss_w / (len(frame) - k)
        n0 = (len(frame) - (n ** 2).sum() / len(frame)) / (k - 1)
        var_b = (ms_b - ms_w) / n0            # unclamped, may be negative
        return ms_b / ms_w, var_b / (var_b + ms_w)

    f_obs, icc_obs = anova(mm)
    rng = np.random.default_rng(SEED)
    vals = mm.mean_abs_err.to_numpy()
    lab = mm.assay_chembl_id.to_numpy()
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        null[i] = anova(pd.DataFrame({"assay_chembl_id": lab,
                                      "mean_abs_err": rng.permutation(vals)}))[0]
    p_f = float((null >= f_obs).mean())
    print(f"one-way ANOVA of mean |error| across assays: F = {f_obs:.3f}")
    print(f"  unclamped intraclass correlation: {icc_obs:+.4f}")
    print(f"  permutation null for F: mean {null.mean():.3f}, "
          f"95th pct {np.percentile(null,95):.3f}, p = {p_f:.4f}")
    if p_f > 0.05:
        print("  The consensus error does not cluster by source assay. Unreported")
        print("  protocol differences between assays are therefore not the main")
        print("  carrier of the shared residual, though this does not rule out")
        print("  variation WITHIN an assay.")

    # ---- 3. are consensus-hard compounds enriched where protocol is unreported?
    prov = pd.read_csv(RW / "results" / "step6_assay_provenance_strict.csv")
    mp = m.merge(prov[["assay_chembl_id", "incubation_min", "substrate_uM"]],
                 on="assay_chembl_id", how="left")
    rows = []
    for field in ["incubation_min", "substrate_uM"]:
        miss = mp[field].isna()
        a = int((miss & mp.hard.astype(bool)).sum())
        b = int((miss & ~mp.hard.astype(bool)).sum())
        c = int((~miss & mp.hard.astype(bool)).sum())
        d = int((~miss & ~mp.hard.astype(bool)).sum())
        if min(a + b, c + d) == 0:
            rows.append({"field": field, "note": "no variation in this dataset",
                         "n_missing": int(miss.sum())})
            print(f"\n{field}: reported for every assay in the strict set "
                  f"({int(miss.sum())} missing) - no contrast available")
            continue
        odds, p = st.fisher_exact([[a, b], [c, d]])
        rows.append({"field": field, "n_missing": int(miss.sum()),
                     "n_reported": int((~miss).sum()),
                     "pct_hard_when_missing": 100 * a / max(a + b, 1),
                     "pct_hard_when_reported": 100 * c / max(c + d, 1),
                     "odds_ratio": float(odds), "p": float(p)})
        print(f"\n{field} unreported: hard {100*a/max(a+b,1):.1f}% vs "
              f"reported {100*c/max(c+d,1):.1f}%  (OR {odds:.2f}, p = {p:.3f})")

    pd.DataFrame([{"statistic": "anova_F_mean_abs_err_by_assay", "value": f_obs,
                   "icc_unclamped": icc_obs, "p_permutation": p_f,
                   "n_assays": len(big), "n_compounds": len(mm),
                   "n_permutations": N_PERM, "seed": SEED}]
                 + rows).to_csv(out_dir() / "revision_assay_clustering.csv", index=False)

    o = out_dir()
    print(f"\n[written] {o / 'revision_structural_alerts.csv'}")
    print(f"[written] {o / 'revision_assay_clustering.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
