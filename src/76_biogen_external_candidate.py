#!/usr/bin/env python
"""Revision analysis 7 - is the public Biogen ADME set usable as a second
external test set?

Answers Reviewer 2 comment 1, which asks us to separate the change in source
and assay protocol from the change in chemistry. One external set cannot do
that. A second one, measured in a different laboratory again, bounds how much
of the inversion travels with the laboratory.

The candidate is the public release that accompanies

  Fang C, Wang Y, Grater R, Kapadnis S, Black C, Trapa P, Sciabola S.
  Prospective validation of machine learning algorithms for absorption,
  distribution, metabolism, and excretion prediction: an industrial
  perspective. J Chem Inf Model 2023, 63, 3263-3274.
  doi 10.1021/acs.jcim.3c00160
  https://github.com/molecularinformatics/Computational-ADME  (MIT)

3,521 compounds drawn from commercial libraries and measured in Biogen's own
six ADME assays under one set of conditions. It is attractive because it is
NOT ChEMBL-derived, it is single-laboratory, and its HLM readout is continuous.

Three things decide whether it can be used, and this script measures all three
before any model is refitted:

  1. ENDPOINT. Biogen reports LOG HLM_CLint in mL/min/kg; this study models
     ln half-life in hours. The two are monotonically inverse, so rank metrics
     transfer with a sign flip and r2 does not transfer at all. That is
     consistent with what the external comparison claims - ordering, not
     quantitative accuracy - but it has to be stated, not assumed.

  2. CENSORING. A pile-up of identical values at the extremes of the reported
     range means the assay's limits, not the chemistry. NCATS carries 37.5%
     right-censoring; if Biogen carries more, the comparison is weaker.

  3. INDEPENDENCE. Exact structural overlap with the training set, and the
     distribution of nearest-neighbor Tanimoto, which says whether this is a
     genuinely different region of chemical space or the same one relabelled.

Outputs
    results/revision/revision_biogen_assessment.csv
    results/revision/revision_biogen_value_counts.csv
    data/HLM_biogen_candidate.csv        (standardised, if the set passes)
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revision_common import RW, banner, dataset, out_dir, provenance

URL = ("https://raw.githubusercontent.com/molecularinformatics/"
       "Computational-ADME/main/ADME_public_set_3521.csv")
HLM_COL = "LOG HLM_CLint (mL/min/kg)"
ORGANIC = {"C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H", "B", "Si", "Se"}


def fetch(dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"using cached copy: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, dest)
    return dest


def standardise(smiles: str):
    """Cleanup -> LargestFragmentChooser -> Uncharger, as in Methods 5.1."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    clean = rdMolStandardize.Cleanup(mol)
    parent = rdMolStandardize.LargestFragmentChooser().choose(clean)
    if any(a.GetSymbol() not in ORGANIC for a in parent.GetAtoms()):
        return None
    neutral = rdMolStandardize.Uncharger().uncharge(parent)
    if Chem.GetFormalCharge(neutral) != 0:
        return None
    try:
        key = Chem.MolToInchiKey(neutral)
    except Exception:
        key = None
    return {"canonical_smiles": Chem.MolToSmiles(neutral, isomericSmiles=True,
                                                 canonical=True),
            "inchikey": key, "mw": Descriptors.MolWt(neutral)}


def main() -> int:
    banner("REVISION 7 - the public Biogen ADME set as a second external set")
    provenance()

    cache = Path(os.environ.get("CS_WORKDIR", str(RW / "data"))) / ".cache"
    src = fetch(cache / "ADME_public_set_3521.csv")
    b = pd.read_csv(src)
    print(f"\nraw release: {len(b)} compounds, {b.shape[1]} columns")
    b = b[["SMILES", "CollectionName", HLM_COL]].dropna(subset=[HLM_COL])
    print(f"with an HLM value: {len(b)}")
    print(f"vendor collections: {b.CollectionName.value_counts().to_dict()}")

    # ---- 2. censoring ------------------------------------------------------
    vc = b[HLM_COL].round(6).value_counts()
    print(f"\n--- distribution of {HLM_COL} ---")
    print(f"min {b[HLM_COL].min():.4f}  max {b[HLM_COL].max():.4f}  "
          f"sd {b[HLM_COL].std():.4f}  distinct {b[HLM_COL].round(6).nunique()}")
    print("five most frequent values:")
    for v, n in vc.head(5).items():
        print(f"  {v:+.6f}  {n:5d}  ({100*n/len(b):5.1f}%)")
    lo_pile = int((b[HLM_COL].round(6) == round(b[HLM_COL].min(), 6)).sum())
    hi_pile = int((b[HLM_COL].round(6) == round(b[HLM_COL].max(), 6)).sum())
    print(f"at the reported minimum: {lo_pile} ({100*lo_pile/len(b):.1f}%)")
    print(f"at the reported maximum: {hi_pile} ({100*hi_pile/len(b):.1f}%)")
    vc.rename_axis("log_hlm_clint").reset_index(name="n").to_csv(
        out_dir() / "revision_biogen_value_counts.csv", index=False)

    # ---- 3. independence ---------------------------------------------------
    print("\n--- standardising through the same pipeline as Methods 5.1 ---")
    recs, failed = [], 0
    for smi, coll, val in b.itertuples(index=False):
        s = standardise(smi)
        if s is None:
            failed += 1
            continue
        recs.append({**s, "collection": coll, "log_hlm_clint": val})
    B = pd.DataFrame(recs).dropna(subset=["inchikey"])
    print(f"standardised: {len(B)} ({failed} rejected: unparsable, metal-containing "
          f"or charged after uncharging)")
    B = B.drop_duplicates(subset="inchikey")
    print(f"unique structures: {len(B)}")

    tr = dataset()
    tr_keys = set(tr.inchikey.dropna())
    overlap = B.inchikey.isin(tr_keys)
    print(f"\nexact structural overlap with the {len(tr)} training compounds: "
          f"{int(overlap.sum())} ({100*overlap.mean():.2f}%)")

    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    def fps(smiles):
        out = []
        for s in smiles:
            m = Chem.MolFromSmiles(s)
            out.append(gen.GetFingerprint(m) if m is not None else None)
        return out
    tr_fp = [f for f in fps(tr.canonical_smiles) if f is not None]
    b_fp = fps(B.canonical_smiles)
    nn = np.array([max(DataStructs.BulkTanimotoSimilarity(f, tr_fp)) if f is not None
                   else np.nan for f in b_fp])
    B["nn_tanimoto"] = nn
    print(f"nearest-neighbor Tanimoto to the training set: "
          f"median {np.nanmedian(nn):.3f}, mean {np.nanmean(nn):.3f}")
    for t in (0.3, 0.4, 0.5):
        print(f"  share below {t}: {100*np.nanmean(nn < t):.1f}%")
    print("  (NCATS, for comparison: median 0.288, 90% below 0.4)")

    passes = (100 * overlap.mean() < 5) and (100 * lo_pile / len(b) < 50)
    summary = {
        "n_released": 3521, "n_with_hlm": len(b), "n_standardised": len(B),
        "n_rejected": failed,
        "endpoint": "LOG HLM_CLint (mL/min/kg)",
        "value_min": float(b[HLM_COL].min()), "value_max": float(b[HLM_COL].max()),
        "n_distinct_values": int(b[HLM_COL].round(6).nunique()),
        "pile_up_at_min_pct": 100 * lo_pile / len(b),
        "pile_up_at_max_pct": 100 * hi_pile / len(b),
        "exact_overlap_n": int(overlap.sum()),
        "exact_overlap_pct": float(100 * overlap.mean()),
        "nn_tanimoto_median": float(np.nanmedian(nn)),
        "nn_tanimoto_pct_below_0.4": float(100 * np.nanmean(nn < 0.4)),
        "usable_as_external": bool(passes),
    }
    pd.DataFrame([summary]).to_csv(out_dir() / "revision_biogen_assessment.csv",
                                   index=False)
    print("\n--- verdict ---")
    for k, v in summary.items():
        print(f"  {k:28s} {v}")

    if passes:
        keep = B.loc[~overlap].reset_index(drop=True)
        keep.insert(0, "mol_id", [f"BIOGEN{i:05d}" for i in range(len(keep))])
        dest = RW / "data" / "HLM_biogen_candidate.csv"
        keep.to_csv(dest, index=False)
        print(f"\n[written] {dest}  ({len(keep)} compounds, overlap removed)")
    print(f"[written] {out_dir() / 'revision_biogen_assessment.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
