#!/usr/bin/env python
"""Revision analysis 6 - near-duplicate analogues across the splits.

Answers Reviewer 1 comment 3.

The submitted manuscript reported the median nearest-neighbor Tanimoto from
each test compound to its training pool (0.769 random, 0.672 scaffold), which
describes the centre of the distribution but not the near-duplicate tail the
reviewer asked about: whether close analogues of test compounds sit in the
training partition, and what the error looks like when they do.

This script reports, per split regime, the share of test compounds whose
closest training analogue exceeds a series of thresholds up to near-identity,
and the mean consensus error within each stratum. Similarity is the same ECFP4
Tanimoto the fingerprint models use, as in Methods 5.6.

Note that no leakage is possible by construction - a compound appears in
exactly one test fold per repeat and the fold indices ship as Data S4 - so the
question here is not whether the partitions overlap but how much of the test
chemistry has a close training analogue, which is a property of the dataset
rather than of the protocol.

Outputs
    results/revision/revision_analogue_overlap.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revision_common import RW, banner, out_dir, provenance

THRESHOLDS = [0.4, 0.6, 0.8, 0.9, 0.95, 0.99]


def main() -> int:
    banner("REVISION 6 - near-duplicate analogues across the splits")
    provenance()

    ad = pd.read_csv(RW / "results" / "step6_applicability_domain_strict.csv")
    err = pd.read_csv(RW / "results" / "benchmark_per_compound_error_strict.csv")
    print(f"\n{len(ad)} (fold, compound) pairs over "
          f"{ad.regime.nunique()} regimes and {ad.fold.nunique()} folds")

    rows = []
    for reg, g in ad.groupby("regime"):
        print(f"\n--- {reg} split ---")
        print(f"  nearest-neighbor Tanimoto: median {g.nn_tanimoto.median():.3f}, "
              f"mean {g.nn_tanimoto.mean():.3f}")
        for t in THRESHOLDS:
            share = float((g.nn_tanimoto >= t).mean())
            rows.append({"regime": reg, "threshold": t,
                         "share_of_test_compounds": share,
                         "n_test_compound_folds": int((g.nn_tanimoto >= t).sum()),
                         "n_total": len(g)})
            print(f"  share with a training analogue at Tanimoto >= {t:<4}: "
                  f"{100*share:5.1f}%  ({int((g.nn_tanimoto >= t).sum())} of {len(g)})")

    # error against proximity, using the per-compound consensus error
    m = err.merge(ad[ad.regime == "random"][["mol_id", "nn_tanimoto"]]
                  .groupby("mol_id").nn_tanimoto.max().rename("nn_random"),
                  on="mol_id", how="left")
    bins = [0, 0.3, 0.5, 0.7, 0.8, 0.9, 1.01]
    m["stratum"] = pd.cut(m.nn_random, bins=bins, right=False)
    strat = (m.groupby("stratum", observed=True)
             .agg(n=("mean_abs_err", "size"), mean_abs_err=("mean_abs_err", "mean")))
    print("\n--- consensus error by proximity to the training pool (random split) ---")
    print(strat.round(4).to_string())

    o = out_dir()
    pd.DataFrame(rows).to_csv(o / "revision_analogue_overlap.csv", index=False)
    strat.reset_index().astype({"stratum": str}).to_csv(
        o / "revision_error_by_proximity.csv", index=False)
    print(f"\n[written] {o / 'revision_analogue_overlap.csv'}")
    print(f"[written] {o / 'revision_error_by_proximity.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
