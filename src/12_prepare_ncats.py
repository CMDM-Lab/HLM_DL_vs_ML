#!/usr/bin/env python
"""
Step 7a - Prepare the NCATS HLM set (PubChem AID 1963597) as an external set.

WHY THIS IS NOT ORDINARY EXTERNAL VALIDATION
--------------------------------------------
Measured against our v2_strict training set, the NCATS compounds have a median
nearest-neighbour Tanimoto of 0.288, with 89.6% below the 0.4 out-of-domain
threshold. Our own random-split test folds sit at 0.776 and scaffold folds at
0.689. NCATS is therefore not "a harder split" but a different region of
chemical space, and predicting it is extrapolation. Expect every family to do
badly; the informative question is whether the RANKING of families survives.

Two further properties shape the evaluation, and both are handled here rather
than hidden:
  * 37.7% of the values sit at exactly 120.00 min, the assay ceiling. These are
    right-censored, not measurements. They are KEPT and flagged, because
    dropping them would remove every stable compound and leave a set that can
    only probe the unstable half.
  * The distribution is shifted: NCATS median 54 min against our 29 min, and
    the censored block falls at the 89th percentile of our training targets.

Standardisation reuses dissect() from 02_recurate_protocol_v2.py verbatim, so
the external molecules pass through exactly the pipeline the training set did.

Usage:
    python 12_prepare_ncats.py [--train-tag v2_strict] [--ceiling-min 120]
    python 05_featurize.py --dataset data/HLM_ncats.csv --tag ncats
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import DataStructs, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
RW = Path(os.environ.get("HLM_ROOT", "/Users/wangpeihua/Documents/HLM Claude Science"))
RO_NEW = Path("/Users/wangpeihua/Documents/HLM model (new)/related models")
SRC = Path(__file__).resolve().parent


def _load(stem: str):
    spec = importlib.util.spec_from_file_location(stem.replace(".py", ""), SRC / stem)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-tag", default="v2_strict")
    ap.add_argument("--ceiling-min", type=float, default=120.0,
                    help="assay ceiling in minutes; values here are right-censored")
    ap.add_argument("--source", default=str(RO_NEW / "AID_1963597_datatable_all.csv"))
    ap.add_argument("--metal-policy", default="parent", choices=["parent", "strict"])
    args = ap.parse_args()

    v2 = _load("02_recurate_protocol_v2.py")
    dissect = v2.dissect

    log, funnel = [], []

    def drop(df, mask, step, reason):
        """Record every removed row, as this project requires of each curation step."""
        removed = df[mask]
        for _, r in removed.iterrows():
            log.append({"step": step, "reason": reason,
                        "cid": r.get("PUBCHEM_CID"), "smiles": r.get("smiles_raw"),
                        "half_life_min": r.get("hl_min")})
        kept = df[~mask]
        funnel.append({"step": step, "criterion": reason,
                       "removed": int(mask.sum()), "remaining": len(kept)})
        print(f"   {step:4s} {reason:52s} -{int(mask.sum()):5d} -> {len(kept):5d}")
        return kept

    print("=" * 78)
    print("NCATS EXTERNAL SET - preparation")
    print("=" * 78)
    d = pd.read_csv(args.source, low_memory=False)
    d = d.rename(columns={"PUBCHEM_EXT_DATASOURCE_SMILES": "smiles_raw"})
    d["hl_min"] = pd.to_numeric(d["Half-life"], errors="coerce")
    funnel.append({"step": "N0", "criterion": "rows in PubChem AID 1963597",
                   "removed": 0, "remaining": len(d)})
    print(f"   N0   {'rows in PubChem AID 1963597':52s} {'':6s} -> {len(d):5d}")

    d = drop(d, d.hl_min.isna(), "N1", "no numeric half-life")
    d = drop(d, d.smiles_raw.isna(), "N2", "no SMILES")

    # ---- standardisation, identical to protocol v2 ---------------------------
    info = pd.DataFrame([dissect(s) for s in d.smiles_raw], index=d.index)
    d = pd.concat([d, info], axis=1)
    d = drop(d, ~d.parse_ok, "N3", "SMILES does not parse (RDKit)")
    if args.metal_policy == "parent":
        d = drop(d, d.parent_has_metal, "N4", "metal inside the parent fragment")
    else:
        d = drop(d, d.raw_has_metal, "N4", "any metal present (strict policy)")
    d = drop(d, d.net_charge_after != 0, "N5", "parent still charged after uncharging")
    d = drop(d, d.parent_smiles.isna() | d.inchikey.isna(), "N6", "no canonical parent")

    # ---- duplicates by standardised parent ----------------------------------
    n_before = len(d)
    agg = (d.groupby("inchikey")
             .agg(canonical_smiles=("parent_smiles", "first"),
                  hl_min=("hl_min", "mean"), n_raw=("hl_min", "size"),
                  spread_min=("hl_min", lambda v: float(v.max() - v.min())),
                  cid=("PUBCHEM_CID", "first"))
             .reset_index())
    multi = int((agg.n_raw > 1).sum())
    funnel.append({"step": "N7", "criterion": "collapse duplicate parents (mean)",
                   "removed": n_before - len(agg), "remaining": len(agg)})
    print(f"   N7   {'collapse duplicate parents (mean)':52s} "
          f"-{n_before - len(agg):5d} -> {len(agg):5d}   ({multi} parents had >1 raw form)")

    # ---- targets and censoring ----------------------------------------------
    agg["t_half_hr"] = agg.hl_min / 60.0
    agg["ln_t_half"] = np.log(agg.t_half_hr)
    agg["censored"] = agg.hl_min >= args.ceiling_min
    print(f"\n   right-censored at {args.ceiling_min:.0f} min: {int(agg.censored.sum())} "
          f"({100*agg.censored.mean():.1f}%) - KEPT and flagged, not dropped")

    # ---- overlap with the training set --------------------------------------
    tr = pd.read_csv(RW / "data" / "recurated_v2" / f"HLM_{args.train_tag}.csv")
    tr_keys = set()
    for s in tr.canonical_smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            try:
                tr_keys.add(Chem.MolToInchiKey(m))
            except Exception:
                pass
    overlap = agg.inchikey.isin(tr_keys)
    for _, r in agg[overlap].iterrows():
        log.append({"step": "N8", "reason": f"also present in {args.train_tag}",
                    "cid": r.cid, "smiles": r.canonical_smiles, "half_life_min": r.hl_min})
    funnel.append({"step": "N8", "criterion": f"also present in {args.train_tag}",
                   "removed": int(overlap.sum()), "remaining": int((~overlap).sum())})
    print(f"   N8   {'also present in the training set':52s} "
          f"-{int(overlap.sum()):5d} -> {int((~overlap).sum()):5d}")
    agg = agg[~overlap].reset_index(drop=True)

    # ---- applicability domain ------------------------------------------------
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    tr_fp = [gen.GetFingerprint(m) for m in
             (Chem.MolFromSmiles(s) for s in tr.canonical_smiles) if m is not None]
    nn = []
    for s in agg.canonical_smiles:
        m = Chem.MolFromSmiles(s)
        nn.append(max(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), tr_fp))
                  if m is not None else np.nan)
    agg["nn_tanimoto"] = nn
    print(f"\n   applicability domain vs {args.train_tag}:")
    print(f"     nearest-neighbour Tanimoto median {np.nanmedian(nn):.3f}, "
          f"{100*np.mean(np.array(nn) < 0.4):.1f}% below 0.4")

    agg.insert(0, "mol_id", np.arange(len(agg)))
    out = RW / "data" / "HLM_ncats.csv"
    agg[["mol_id", "inchikey", "cid", "canonical_smiles", "t_half_hr", "ln_t_half",
         "censored", "n_raw", "spread_min", "nn_tanimoto"]].to_csv(out, index=False)
    pd.DataFrame(funnel).to_csv(RW / "results" / "ncats_funnel.csv", index=False)
    pd.DataFrame(log).to_csv(RW / "results" / "ncats_removal_log.csv", index=False)

    print(f"\n   final external set: {len(agg)} compounds "
          f"({int(agg.censored.sum())} censored, {int((~agg.censored).sum())} uncensored)")
    print(f"   median t1/2 {agg.t_half_hr.median()*60:.1f} min "
          f"(training set {tr.t_half_hr.median()*60:.1f} min)")
    print(f"\n[written] data/HLM_ncats.csv")
    print(f"[written] results/ncats_funnel.csv, results/ncats_removal_log.csv")
    print(f"\nnext: python src/05_featurize.py --dataset data/HLM_ncats.csv --tag ncats")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
