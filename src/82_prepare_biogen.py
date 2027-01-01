#!/usr/bin/env python
"""Revision experiment E4, step 1 - prepare the Biogen set for external validation.

Turns data/HLM_biogen_candidate.csv (written by src/76) into the exact layout
src/13_external_validation.py expects, so that the second external evaluation
runs through the published code path rather than a new one.

THE TARGET COLUMN IS A RANK SURROGATE, NOT A HALF-LIFE.
----------------------------------------------------------------------------
Biogen reports LOG HLM_CLint in mL/min/kg; this study models ln half-life in
hours. Converting one to the other needs the microsomal protein concentration
and the liver weight scaling that Biogen does not publish and ChEMBL does not
record, so no conversion is attempted. Instead the column `ln_t_half` carries

    ln_t_half := -ln(10) x LOG HLM_CLint

which is a strictly decreasing function of clearance and therefore orders the
compounds exactly as half-life would, on a per-ln-unit scale but with an
ARBITRARY OFFSET. Consequences, which src/84 enforces:

  * Spearman, Kendall and AUC are valid and are the reported metrics.
  * r2, RMSE, MAE and bias are NOT valid and must not be quoted. They will
    appear in the output of 13_external_validation.py because that script
    computes them unconditionally; src/84 drops them.

CENSORING. 31.0% of the released HLM values sit on a single number at the
bottom of the reported range, which is the assay's limit rather than a
measurement. Those compounds are flagged `censored`, mirroring how the 37.5%
of NCATS values at the 120-minute ceiling are handled. Both sets censor the
stable end of the range.

Usage
-----
    python 82_prepare_biogen.py
    python 05_featurize.py --dataset data/HLM_biogen.csv --tag biogen
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revision_common import RW, banner, provenance


def main() -> int:
    banner("REVISION E4 step 1 - prepare the Biogen external set")
    provenance()

    src = RW / "data" / "HLM_biogen_candidate.csv"
    if not src.exists():
        raise SystemExit(f"missing {src}; run src/76_biogen_external_candidate.py first")
    b = pd.read_csv(src)
    print(f"\ncandidate set: {len(b)} compounds")

    lo = b.log_hlm_clint.min()
    b["censored"] = np.isclose(b.log_hlm_clint, lo, atol=1e-6)
    print(f"flagged censored at the assay limit ({lo:.4f}): "
          f"{int(b.censored.sum())} ({100*b.censored.mean():.1f}%)")

    # rank surrogate; see the module docstring for why no conversion is attempted
    b["ln_t_half"] = -np.log(10.0) * b.log_hlm_clint
    b["n_raw"] = 1
    b["spread_min"] = np.nan

    cols = ["mol_id", "canonical_smiles", "inchikey", "log_hlm_clint",
            "ln_t_half", "censored", "n_raw", "spread_min", "nn_tanimoto",
            "collection", "mw"]
    out = RW / "data" / "HLM_biogen.csv"
    b[cols].to_csv(out, index=False)
    print(f"\nln_t_half is a RANK SURROGATE (-ln(10) x log CLint), offset arbitrary;")
    print("only Spearman, Kendall and AUC may be quoted from this set.")
    print(f"nearest-neighbour Tanimoto median {b.nn_tanimoto.median():.3f}  "
          f"({100*(b.nn_tanimoto < 0.4).mean():.0f}% below 0.4)")
    print(f"[written] {out}  ({len(b)} compounds)")
    print("\nnext:  python src/05_featurize.py --dataset data/HLM_biogen.csv --tag biogen")
    return 0


if __name__ == "__main__":
    sys.exit(main())
