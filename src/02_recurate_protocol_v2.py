#!/usr/bin/env python
"""
Step 1 (protocol v2) - Re-curation with the two reordering changes agreed 2026-10-26.

Changes relative to src/01_recurate_chembl.py, both motivated in docs/10_protocol_v2.md:

  CHANGE 1  The metal test now runs BEFORE counter-ion stripping, and is location-aware:
            a metal in a SEPARATE FRAGMENT (a counter-ion) is stripped and the organic
            parent kept; a metal INSIDE THE PARENT is grounds to discard the whole
            molecule. The original order (strip ions, then look for metals) left the
            metal step unable to see any metal that arrived as a counter-ion, which is
            nearly all of them.
            `--metal-policy strict` restores the literal swap, discarding any record whose
            raw structure contains a metal anywhere. On ChEMBL_37 that costs 4 compounds,
            all ordinary sodium salts, and gains nothing - the pool has no organometallics.

  CHANGE 2  Standardisation (desalting, neutralisation) now runs BEFORE de-duplication.
            Previously a hydrobromide, a hydrochloride and a free base of one compound
            were three distinct strings and so three distinct "compounds". 25 parents in
            the pool are represented by more than one raw form, and 9 of those have raw
            forms disagreeing by more than 15 minutes - conflicts that the divergence rule
            can only catch once the structures have been standardised.

Steps are numbered R1-R19 in execution order; each carries the originating letter from
data_searching_protocol.docx so the mapping to the published protocol stays auditable.

Usage:
    python 02_recurate_protocol_v2.py                        # both windows
    python 02_recurate_protocol_v2.py --window strict --metal-policy strict
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

RW = Path(os.environ.get("HLM_ROOT", "/Users/wangpeihua/Documents/HLM Claude Science"))
CACHE = RW / "data" / "chembl_cache" / "rescope_T12_hr.json"
OUTDIR = RW / "data" / "recurated_v2"
RESULTS = RW / "results"

ORGANIC = {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Se", "Br", "I"}
MACROCYCLE_MIN_RING = 12
T_HALF_MIN_H, T_HALF_MAX_H = 0.001, 5.0
MW_MIN, MW_MAX = 150.0, 800.0
PLAUSIBLE_MIN_H, PLAUSIBLE_MAX_H = 0.001, 100.0
CONC_LO, CONC_HI = 0.1, 3.0
DEGEN_MIN_N, DEGEN_MAX_DISTINCT = 10, 3
DIVERGENCE_MINUTES = 15.0

HLM_DESC = (r"human[^.]{0,25}liver[^.]{0,15}microsom"
            r"|liver[^.]{0,15}microsom[^.]{0,25}human"
            r"|homo\s*sapiens[^.]{0,30}microsom"
            r"|human[^.]{0,15}microsom")
OTHER_SPECIES = (r"\b(?:rat|rats|mouse|mice|murine|dog|dogs|canine|monkey|cynomolgus|"
                 r"rhesus|rabbit|hamster|bovine|porcine|pig|guinea)\b")
NON_LIVER = r"\b(?:hepatocyte|hepatocytes|S9|cytosol|plasma|blood|intestinal|kidney|lung)\b"
SUPERSOME = r"\b(?:supersome|supersomes|baculosome|recombinant|insect)\b"
PHASE2 = r"\b(?:glucuronidation|UDPGA|UGT|glucuronide|sulfation|SULT|conjugat)\b"
NO_NADPH = r"(?:without|absence of|minus|no|lacking)\s+NADPH"
INHIBITOR = (r"\b(?:inhibitor|ketoconazole|quinidine|furafylline|tranylcypromine|"
             r"sulfaphenazole|montelukast)\b")
ISOFORM = r"\bCYP\s?[1-4][A-Z]\d{1,2}\b|\brecombinant\s+CYP\b|\bsingle\s+isoform\b"
MGML = r"mg\s*/\s*m[lL]"
RE_CONC = re.compile(r"(?:at|with|of)\s+([\d.]+)\s*(?:u|µ|micro)M", re.I)


class Funnel:
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.steps: list[dict] = []
        self.removed: list[pd.DataFrame] = []

    def apply(self, sid, origin, scope, label, keep, inferred=False):
        before = len(self.df)
        drop = self.df[~keep].copy()
        if len(drop):
            drop["removal_step"] = sid
            drop["removal_origin_letter"] = origin
            drop["removal_reason"] = label
            self.removed.append(drop)
        self.df = self.df[keep].copy()
        self.steps.append({"step": sid, "origin_letter": origin, "scope": scope,
                           "criterion": label, "removed": before - len(self.df),
                           "remaining": len(self.df), "threshold_inferred": inferred})
        print(f"   {sid:4s} ({origin:4s}) {label:54s} -{before-len(self.df):6d} "
              f"-> {len(self.df):6d}{' [inferred]' if inferred else ''}")
        return self

    def note(self, sid, origin, scope, label, before, after):
        self.steps.append({"step": sid, "origin_letter": origin, "scope": scope,
                           "criterion": label, "removed": before - after,
                           "remaining": after, "threshold_inferred": False})
        print(f"   {sid:4s} ({origin:4s}) {label:54s} -{before-after:6d} -> {after:6d}")


def dissect(smiles: str) -> dict:
    """Separate the metal question from the counter-ion question.

    `parent_has_metal` asks whether the LARGEST fragment - the molecule proper - contains a
    non-organic element. `metal_in_counterion_only` asks whether a metal is present but
    confined to the fragments that desalting discards. R13 acts on the first; R14 strips
    the second.
    """
    out = {"parse_ok": False, "parent_smiles": None, "inchikey": None, "n_fragments": np.nan,
           "raw_has_metal": False, "parent_has_metal": False,
           "metal_in_counterion_only": False, "net_charge_after": np.nan,
           "max_ring_size": 0, "mw": np.nan}
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return out
    out["parse_ok"] = True
    out["n_fragments"] = len(Chem.GetMolFrags(mol))
    out["raw_has_metal"] = any(a.GetSymbol() not in ORGANIC for a in mol.GetAtoms())

    clean = rdMolStandardize.Cleanup(mol)
    parent = rdMolStandardize.LargestFragmentChooser().choose(clean)
    out["parent_has_metal"] = any(a.GetSymbol() not in ORGANIC for a in parent.GetAtoms())
    out["metal_in_counterion_only"] = out["raw_has_metal"] and not out["parent_has_metal"]

    neutral = rdMolStandardize.Uncharger().uncharge(parent)
    out["net_charge_after"] = Chem.GetFormalCharge(neutral)
    # bind before GetRingInfo: a temporary Mol would be freed under the returned view
    out["max_ring_size"] = max((len(r) for r in neutral.GetRingInfo().AtomRings()), default=0)
    out["mw"] = Descriptors.MolWt(neutral)
    out["parent_smiles"] = Chem.MolToSmiles(neutral, isomericSmiles=True, canonical=True)
    try:
        out["inchikey"] = Chem.MolToInchiKey(neutral)
    except Exception:
        pass
    return out


def run(window: str, metal_policy: str) -> dict:
    print("=" * 84)
    print(f"PROTOCOL v2  --  concentration window: {window.upper()}  "
          f"|  metal policy: {metal_policy.upper()}")
    print("=" * 84)
    A = pd.DataFrame(json.loads(CACHE.read_text()))
    A["standard_value"] = pd.to_numeric(A.standard_value, errors="coerce")
    A = A.reset_index(drop=True)
    A["record_id"] = np.arange(len(A))
    A = A.rename(columns={"canonical_smiles": "smiles_as_retrieved"})
    F = Funnel(A)
    d = lambda: F.df.assay_description.fillna("")
    print(f"\nall T1/2 records in hours, all species: {len(A)}\n")

    # ---- R1-R12: record-level validity and assay conditions ---------------
    F.apply("R1", "pre", "record", "describes a human microsomal preparation",
            d().str.contains(HLM_DESC, case=False, regex=True))
    F.apply("R2", "a", "record", "correct species",
            ~d().str.contains(OTHER_SPECIES, case=False, regex=True))
    F.apply("R3", "b", "record", "liver microsomal matrix",
            ~d().str.contains(NON_LIVER, case=False, regex=True))
    F.apply("R4", "c", "record", "t1/2 determined and positive",
            F.df.standard_value.notna() & (F.df.standard_value > 0))
    F.apply("R5", "d", "record", "t1/2 magnitude consistent with the hour unit",
            F.df.standard_value.between(PLAUSIBLE_MIN_H, PLAUSIBLE_MAX_H), inferred=True)
    F.apply("R6", "-", "record", "relation is '=' (no censored > or <)",
            F.df.standard_relation.fillna("").str.strip().isin(["=", "='", "'='"]))
    F.apply("R7", "e", "record", "not Phase II conjugation chemistry",
            ~d().str.contains(PHASE2, case=False, regex=True))
    F.apply("R8", "f", "record", "whole microsomes, not supersomes or recombinant",
            ~d().str.contains(SUPERSOME, case=False, regex=True))
    F.apply("R9", "g", "record", "NADPH present",
            ~d().str.contains(NO_NADPH, case=False, regex=True))
    F.apply("R10", "h", "record", "no inhibitor present",
            ~d().str.contains(INHIBITOR, case=False, regex=True))
    F.apply("R11", "j", "record", "concentration not reported in mg/mL",
            ~d().str.contains(MGML, regex=True))
    F.apply("R12", "k", "record", "not a single-CYP-isoform assay",
            ~d().str.contains(ISOFORM, case=False, regex=True))
    F.apply("R12b", "k", "record", "no ChEMBL data-validity warning",
            F.df.data_validity_comment.isna())
    F.apply("R12c", "k", "record", "SMILES present", F.df.smiles_as_retrieved.notna())

    # ---- structure dissection ---------------------------------------------
    print("\nstructure standardisation (CHANGE 1 and 2: now before de-duplication):")
    uniq = F.df.smiles_as_retrieved.unique()
    info = {s: dissect(s) for s in uniq}
    S = pd.DataFrame([info[s] for s in F.df.smiles_as_retrieved], index=F.df.index)
    F.df = pd.concat([F.df, S], axis=1)
    F.apply("R12d", "-", "structure", "SMILES parses", F.df.parse_ok)

    # ---- R13: metal, BEFORE desalting, location-aware ---------------------
    n_ci = int(F.df.metal_in_counterion_only.sum())
    n_pm = int(F.df.parent_has_metal.sum())
    print(f"        metal present: {int(F.df.raw_has_metal.sum())} records "
          f"({n_pm} in the parent, {n_ci} only as a counter-ion)")
    if metal_policy == "strict":
        F.apply("R13", "t", "structure", "no metal anywhere in the raw structure",
                ~F.df.raw_has_metal)
    else:
        F.apply("R13", "t", "structure", "no metal inside the parent structure",
                ~F.df.parent_has_metal)

    # ---- R14: strip counter-ions, drop irreducibly charged parents --------
    F.apply("R14", "s", "structure", "parent neutral after counter-ion stripping",
            F.df.net_charge_after == 0)

    # ---- R15-R16: remaining structure filters ------------------------------
    F.apply("R15", "l", "structure", f"t1/2 within {T_HALF_MIN_H}-{T_HALF_MAX_H} h",
            F.df.standard_value.between(T_HALF_MIN_H, T_HALF_MAX_H), inferred=True)
    F.apply("R15b", "m", "structure", f"molecular weight within {MW_MIN}-{MW_MAX}",
            F.df.mw.between(MW_MIN, MW_MAX), inferred=True)
    F.apply("R16", "n", "structure", f"no ring of {MACROCYCLE_MIN_RING} or more atoms",
            F.df.max_ring_size < MACROCYCLE_MIN_RING)

    # ---- R17: de-duplication ON THE STANDARDISED PARENT --------------------
    print("\nde-duplication on the desalted neutral parent (CHANGE 2):")
    F.apply("R17a", "i", "compound", "duplicate parent with identical value (first kept)",
            ~F.df.duplicated(subset=["parent_smiles", "standard_value"], keep="first"))
    grp = F.df.groupby("parent_smiles").standard_value
    spread_min = (grp.transform("max") - grp.transform("min")) * 60
    F.apply("R17b", "p", "compound",
            f"replicate spread within {DIVERGENCE_MINUTES:.0f} minutes",
            spread_min <= DIVERGENCE_MINUTES)

    before = len(F.df)
    agg = (F.df.groupby("parent_smiles")
             .agg(t_half_hr=("standard_value", "mean"), n_records=("standard_value", "size"),
                  molecule_chembl_id=("molecule_chembl_id", "first"),
                  assay_chembl_id=("assay_chembl_id", "first"),
                  document_chembl_id=("document_chembl_id", "first"),
                  assay_description=("assay_description", "first"),
                  inchikey=("inchikey", "first"), mw=("mw", "first"),
                  max_ring_size=("max_ring_size", "first"),
                  n_fragments=("n_fragments", "first"))
             .reset_index().rename(columns={"parent_smiles": "canonical_smiles"}))
    F.note("R17c", "q,r", "compound", "replicates averaged to one row per parent",
           before, len(agg))

    # ---- R18: concentration -------------------------------------------------
    print("\nconcentration curation and degenerate-assay rule:")
    G = Funnel(agg)
    conc = G.df.assay_description.fillna("").str.extract(RE_CONC)[0].astype(float)
    G.df["substrate_uM"] = conc.values
    stated, in_win = G.df.substrate_uM.notna(), G.df.substrate_uM.between(CONC_LO, CONC_HI)
    G.apply("R18", "o", "compound",
            f"substrate concentration {CONC_LO}-{CONC_HI} uM ({window})",
            in_win if window == "strict" else (in_win | ~stated))

    g = G.df.groupby("assay_chembl_id").t_half_hr.agg(["size", "nunique"])
    bad = g[(g["size"] >= DEGEN_MIN_N) & (g["nunique"] <= DEGEN_MAX_DISTINCT)]
    G.apply("R19", "+", "compound",
            f"assay not degenerate (>={DEGEN_MIN_N} cmpds, <={DEGEN_MAX_DISTINCT} values)",
            ~G.df.assay_chembl_id.isin(bad.index))
    if len(bad):
        print(f"        degenerate assays removed: {list(bad.index)}")

    clean = G.df.copy()
    clean["ln_t_half"] = np.log(clean.t_half_hr)
    clean["log10_t_half"] = np.log10(clean.t_half_hr)
    clean["class_3"] = pd.cut(clean.t_half_hr, [0, 0.5, 1.0, np.inf],
                              labels=["unstable", "moderate", "stable"], right=False)
    clean["murcko_scaffold"] = clean.canonical_smiles.map(
        lambda s: MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s),
                                                      includeChirality=False))
    clean = clean.sort_values("molecule_chembl_id").reset_index(drop=True)
    clean.insert(0, "mol_id", range(len(clean)))

    tag = window if metal_policy == "parent" else f"{window}_metalstrict"
    OUTDIR.mkdir(parents=True, exist_ok=True)
    out = OUTDIR / f"HLM_v2_{tag}.csv"
    clean.to_csv(out, index=False)

    funnel = pd.DataFrame(F.steps + G.steps)
    funnel.insert(0, "window", window)
    funnel.insert(1, "metal_policy", metal_policy)
    funnel.to_csv(RESULTS / f"recuration_v2_funnel_{tag}.csv", index=False)

    rem = pd.concat(F.removed + G.removed, ignore_index=True)
    cols = [c for c in ["record_id", "molecule_chembl_id", "assay_chembl_id",
                        "document_chembl_id", "smiles_as_retrieved", "parent_smiles",
                        "standard_value", "substrate_uM", "mw", "max_ring_size",
                        "n_fragments", "raw_has_metal", "parent_has_metal",
                        "assay_description", "removal_step", "removal_origin_letter",
                        "removal_reason"] if c in rem.columns]
    rem[cols].to_csv(RESULTS / f"recuration_v2_removal_log_{tag}.csv.gz",
                     index=False, compression="gzip")

    print(f"\nFINAL: {len(clean)} compounds")
    print(f"   t1/2 {clean.t_half_hr.min():.5f}-{clean.t_half_hr.max():.3f} h, "
          f"median {clean.t_half_hr.median():.4f} | ln sd {clean.ln_t_half.std():.3f}")
    print(f"   scaffolds {clean.murcko_scaffold.nunique()} | assays "
          f"{clean.assay_chembl_id.nunique()} | documents {clean.document_chembl_id.nunique()}")
    print(f"   class balance {clean.class_3.value_counts().to_dict()}")
    print(f"[written] {out}")
    print(f"[written] results/recuration_v2_funnel_{tag}.csv ({len(funnel)} steps)")
    print(f"[written] results/recuration_v2_removal_log_{tag}.csv.gz ({len(rem)} rows)")
    return {"window": window, "metal_policy": metal_policy, "n": len(clean), "path": str(out)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", choices=["strict", "permissive", "both"], default="both")
    ap.add_argument("--metal-policy", choices=["parent", "strict"], default="parent",
                    help="'parent' discards only metals inside the parent structure "
                         "(recommended); 'strict' discards any record with a metal anywhere")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    wins = ["strict", "permissive"] if args.window == "both" else [args.window]
    out = [run(w, args.metal_policy) for w in wins]
    print("\n" + "=" * 84)
    for s in out:
        print(f"   {s['window']:11s} metal={s['metal_policy']:7s} {s['n']:6d} compounds")
    return 0


if __name__ == "__main__":
    sys.exit(main())
