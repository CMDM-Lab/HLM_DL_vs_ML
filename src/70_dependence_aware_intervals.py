#!/usr/bin/env python
"""Revision analysis 1 - dependence-aware intervals for the in-domain contrasts.

Answers Reviewer 1 comment 6 and Reviewer 2 comment 2.

Both reviewers observed that the submitted intervals treated the 25 paired fold
differences of a 5x5 cross-validation as independent. They are not: the
training partitions overlap heavily and every compound recurs once per repeat.
A paired t interval on 24 degrees of freedom therefore understates the spread.

This script recomputes every in-domain contrast with the Nadeau-Bengio
correction for dependent resampling, which replaces the naive variance

    s^2 / J            (J = number of folds)

with

    (1/J + n_test/n_train) * s^2

Nadeau C, Bengio Y. Inference for the generalization error.
Machine Learning 2003, 52, 239-281. doi 10.1023/A:1024068626366

The same correction is applied to all 28 pairwise family comparisons within a
split regime, with and without Holm's step-down adjustment, so that the
manuscript can state how many survive each stage.

Outputs
    results/revision/revision_nb_contrasts.csv
    results/revision/revision_pairwise_nb_holm.csv
"""
from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revision_common import (nb_interval, CLASSICAL, DEEP, FAMILIES, banner, out_dir,
                             per_fold, provenance)


def holm(p: pd.Series) -> pd.Series:
    """Holm's step-down adjusted p values, preserving the input order."""
    order = p.sort_values()
    k = len(order)
    run = 0.0
    adj = {}
    for i, (idx, pv) in enumerate(order.items()):
        run = max(run, (k - i) * pv)
        adj[idx] = min(run, 1.0)
    return pd.Series(adj).reindex(p.index)


def contrast(df: pd.DataFrame, regime: str, a: list[str], b: list[str],
             metric: str = "r2") -> tuple[dict, float]:
    sub = df[df.regime == regime]
    piv = sub.pivot_table(index="fold", columns="family", values=metric)
    d = (piv[a].mean(axis=1) - piv[b].mean(axis=1)).values
    # CORRECTED 2026-12-31. This used to divide by n_train + n_valid, on the
    # stated grounds that "benchmark refits on train + valid". That premise is
    # false: src/08 passes `tr` to M.fit_predict, which fits on `tr` alone, and
    # every row of results/full-strict.csv records n_train = 1665, not 2082.
    # The validation partition is used for selection and early stopping, never
    # fitted on. Nadeau-Bengio's ratio is test size over the size of the set the
    # model is actually trained on, so the denominator is n_train. The old form
    # understated the variance: rho fell from 0.313 to 0.250 and the standard
    # error from 1.60x the naive value to 1.50x, giving intervals that were too
    # narrow and p values that were too small.
    rho = float(sub.n_test.mean() / sub.n_train.mean())
    return nb_interval(d, rho), rho


def main() -> int:
    banner("REVISION 1 - dependence-aware intervals (Nadeau-Bengio)")
    provenance()
    df = per_fold()
    print(f"\nper-fold results: {len(df)} rows, "
          f"{df.regime.nunique()} regimes x {df.family.nunique()} families")

    cases = [
        ("classical mean - deep mean", "random", CLASSICAL, DEEP),
        ("classical mean - deep mean", "scaffold", CLASSICAL, DEEP),
        ("best classical (SVR) - best deep (MLP)", "random", ["SVR"], ["MLP"]),
        ("best classical (SVR) - best deep (MLP)", "scaffold", ["SVR"], ["MLP"]),
        ("SVR - ChemBERTa", "random", ["SVR"], ["ChemBERTa"]),
        ("SVR - ChemBERTa", "scaffold", ["SVR"], ["ChemBERTa"]),
    ]
    rows = []
    print(f"\n{'contrast':<42}{'diff':>8}{'  naive 95% CI':>22}"
          f"{'  NB 95% CI':>22}{'p_NB':>10}")
    for label, reg, a, b in cases:
        r, rho = contrast(df, reg, a, b)
        rows.append({"contrast": label, "regime": reg,
                     "n_test_over_n_train": rho, **r})
        print(f"{label + ', ' + reg:<42}{r['mean']:+8.4f}"
              f"  [{r['lo95_naive']:+.4f},{r['hi95_naive']:+.4f}]"
              f"  [{r['lo95_nb']:+.4f},{r['hi95_nb']:+.4f}]{r['p_nb']:10.2e}")
    C = pd.DataFrame(rows)
    print(f"\nSE inflation factor: {C.se_inflation.iloc[0]:.2f}x")

    # ---- all 28 pairwise comparisons, per regime ---------------------------
    pair_rows = []
    for reg in ["random", "scaffold"]:
        sub = df[df.regime == reg]
        piv = sub.pivot_table(index="fold", columns="family", values="r2")
        rho = float(sub.n_test.mean() / sub.n_train.mean())
        recs = []
        for x, y in combinations(FAMILIES, 2):
            r = nb_interval((piv[x] - piv[y]).values, rho)
            recs.append({"regime": reg, "pair": f"{x}-{y}", "a": x, "b": y, **r})
        P = pd.DataFrame(recs)
        P["p_naive_holm"] = holm(P.p_naive)
        P["p_nb_holm"] = holm(P.p_nb)
        pair_rows.append(P)
        print(f"\n--- {reg} split, {len(P)} pairwise comparisons, significant at 0.05 ---")
        for col, lab in [("p_naive", "paired t (as submitted)"),
                         ("p_naive_holm", "  + Holm"),
                         ("p_nb", "dependence-aware"),
                         ("p_nb_holm", "  + Holm")]:
            print(f"    {lab:<28}{int((P[col] < 0.05).sum()):>3}/{len(P)}")
    PW = pd.concat(pair_rows, ignore_index=True)

    o = out_dir()
    C.to_csv(o / "revision_nb_contrasts.csv", index=False)
    PW.to_csv(o / "revision_pairwise_nb_holm.csv", index=False)
    print(f"\n[written] {o / 'revision_nb_contrasts.csv'}")
    print(f"[written] {o / 'revision_pairwise_nb_holm.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
