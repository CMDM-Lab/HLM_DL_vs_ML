#!/usr/bin/env python
"""
Step 1c - Assay provenance and inter-assay heterogeneity.

Answers the data-provenance objections raised by both reviewers of the v3
submission:

  Reviewer 2: "the dataset aggregates ChEMBL data from multiple publications and
               assay protocols, but the number of contributing publications,
               distinct assay variants, and inter-assay variability are not
               discussed, e.g. are data from assays with and without albumin
               mixed?"
  Reviewer 1: "As shown by Landrum and Riniker, combining data from different
               sources in ChEMBL can be a source of significant systematic
               error."

Retrieves, for the curated compound set:
  * every ChEMBL T1/2 activity record, to find compounds measured more than once
  * the full assay record for each contributing assay (protocol description,
    organism, tissue, BAO format, confidence score, source document)
  * the document record for each contributing publication (journal, year, DOI)

and then quantifies protocol heterogeneity and, where compounds are measured
repeatedly, the observed inter-assay spread.

All HTTP responses are cached under data/chembl_cache/ so the script is
re-runnable offline and the retrieval is reproducible at a fixed date.

Usage:  python 03_assay_provenance.py [--refresh]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

RW_ROOT = Path("/Users/wangpeihua/Documents/HLM Claude Science")
CLEAN = RW_ROOT / "data" / "HLM_clean_1554.csv"
CACHE = RW_ROOT / "data" / "chembl_cache"
RESULTS = RW_ROOT / "results"

BASE = "https://www.ebi.ac.uk/chembl/api/data"
SESSION = requests.Session()
SESSION.headers["Accept"] = "application/json"


# --------------------------------------------------------------------------
# cached HTTP
# --------------------------------------------------------------------------
def _get(url: str, params: dict | None = None, tries: int = 4) -> dict:
    for attempt in range(tries):
        try:
            r = SESSION.get(url, params=params, timeout=90)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"failed: {url}")


def cached(name: str, fn, refresh: bool = False):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    obj = fn()
    path.write_text(json.dumps(obj))
    return obj


def fetch_activities(mol_ids: list[str]) -> list[dict]:
    """All T1/2 activity records for the given molecules, batched."""
    out, batch = [], 25
    for i in range(0, len(mol_ids), batch):
        chunk = mol_ids[i:i + batch]
        offset = 0
        while True:
            j = _get(f"{BASE}/activity.json", {
                "molecule_chembl_id__in": ",".join(chunk),
                "standard_type": "T1/2", "limit": 1000, "offset": offset})
            out.extend(j["activities"])
            meta = j["page_meta"]
            offset += meta["limit"]
            if offset >= meta["total_count"]:
                break
        if (i // batch) % 10 == 0:
            print(f"   activities: {i + len(chunk)}/{len(mol_ids)} molecules, {len(out)} records")
        time.sleep(0.15)
    return out


def fetch_many(kind: str, ids: list[str]) -> list[dict]:
    out, batch = [], 20
    key = {"assay": "assays", "document": "documents"}[kind]
    for i in range(0, len(ids), batch):
        chunk = ids[i:i + batch]
        j = _get(f"{BASE}/{kind}.json", {f"{kind}_chembl_id__in": ",".join(chunk), "limit": 1000})
        out.extend(j[key])
        time.sleep(0.15)
    print(f"   {kind}: {len(out)}/{len(ids)} retrieved")
    return out


# --------------------------------------------------------------------------
# protocol parsing
# --------------------------------------------------------------------------
PATTERNS = {
    "mentions_NADPH": r"\bNADPH\b",
    "mentions_albumin": r"\balbumin\b|\bBSA\b|\bHSA\b",
    "mentions_pooled": r"\bpooled\b",
    "mentions_LCMS": r"LC-?MS|LC/MS|mass spectrom",
    "mentions_HPLC": r"\bHPLC\b",
    "mentions_CYP": r"\bCYP\b|cytochrome",
}
RE_SUBSTRATE = re.compile(r"at\s+([\d.]+)\s*(?:u|µ|micro)M", re.I)
RE_TIME = re.compile(r"(?:after|for|over)\s+([\d.]+)\s*(min|mins|minutes|h|hr|hrs|hours)\b", re.I)
RE_PROTEIN = re.compile(r"([\d.]+)\s*mg\s*/\s*m[lL]", re.I)


def parse_protocol(desc: str) -> dict:
    d = desc or ""
    rec = {k: bool(re.search(p, d, re.I)) for k, p in PATTERNS.items()}
    m = RE_SUBSTRATE.search(d)
    rec["substrate_uM"] = float(m.group(1)) if m else np.nan
    m = RE_TIME.search(d)
    if m:
        v, u = float(m.group(1)), m.group(2).lower()
        rec["incubation_min"] = v * 60 if u.startswith("h") else v
    else:
        rec["incubation_min"] = np.nan
    m = RE_PROTEIN.search(d)
    rec["protein_mg_per_mL"] = float(m.group(1)) if m else np.nan
    return rec


def rule(t: str) -> None:
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    df = pd.read_csv(CLEAN)
    mol_ids = sorted(df.molecule_chembl_id.unique())
    assay_ids = sorted(df.assay_chembl_id.unique())
    rule("RETRIEVAL")
    print(f"curated compounds {len(df)} | distinct assays {len(assay_ids)}")

    acts = cached("activities_T12", lambda: fetch_activities(mol_ids), args.refresh)
    assays = cached("assays", lambda: fetch_many("assay", assay_ids), args.refresh)
    A = pd.DataFrame(assays)
    doc_ids = sorted({a for a in A.document_chembl_id.dropna().unique()})
    docs = cached("documents", lambda: fetch_many("document", doc_ids), args.refresh)
    D = pd.DataFrame(docs)
    print(f"activity records {len(acts)} | assay records {len(A)} | documents {len(D)}")

    # ---------------------------------------------------------------- assays
    rule("ASSAY ANNOTATION CONSISTENCY")
    for col in ["assay_type", "assay_organism", "assay_tissue", "bao_label",
                "assay_subcellular_fraction", "confidence_score", "relationship_type"]:
        if col in A:
            vc = A[col].fillna("(none)").value_counts()
            print(f"\n{col}:")
            print("\n".join(f"   {str(k)[:58]:60s} {v:4d}" for k, v in vc.head(6).items()))

    # ------------------------------------------------------------ protocols
    rule("PROTOCOL VARIANTS PARSED FROM ASSAY DESCRIPTIONS")
    P = pd.DataFrame([parse_protocol(d) for d in A.description])
    P.insert(0, "assay_chembl_id", A.assay_chembl_id.values)
    P["description"] = A.description.values
    n_cmpd = df.assay_chembl_id.value_counts()
    P["n_compounds"] = P.assay_chembl_id.map(n_cmpd).fillna(0).astype(int)

    print(f"{'flag':24s} {'assays':>8s} {'compounds':>10s}")
    for k in PATTERNS:
        a_n = int(P[k].sum())
        c_n = int(P.loc[P[k], "n_compounds"].sum())
        print(f"{k:24s} {a_n:8d} {c_n:10d}   ({100*c_n/len(df):.1f} % of compounds)")

    for col, unit in [("substrate_uM", "uM"), ("incubation_min", "min"), ("protein_mg_per_mL", "mg/mL")]:
        s = P[col].dropna()
        cov = int(P.loc[P[col].notna(), "n_compounds"].sum())
        print(f"\n{col}: stated for {len(s)} assays covering {cov} compounds "
              f"({100*cov/len(df):.1f} %)")
        if len(s):
            print(f"   distinct values: " +
                  ", ".join(f"{v:g}{unit} (n={c} assays)" for v, c in s.value_counts().head(8).items()))

    # ------------------------------------------------------------ documents
    rule("CONTRIBUTING PUBLICATIONS")
    doc_of_assay = dict(zip(A.assay_chembl_id, A.document_chembl_id))
    df["document_chembl_id"] = df.assay_chembl_id.map(doc_of_assay)
    print(f"distinct source documents : {df.document_chembl_id.nunique()}")
    if "year" in D:
        yr = pd.to_numeric(D.year, errors="coerce").dropna()
        print(f"publication years         : {int(yr.min())} - {int(yr.max())}  (median {int(yr.median())})")
    if "journal" in D:
        print("\ntop journals by number of contributing documents:")
        print("\n".join(f"   {str(k)[:48]:50s} {v:4d}" for k, v in D.journal.value_counts().head(8).items()))
    dpc = df.document_chembl_id.value_counts()
    print(f"\ncompounds per publication : min {dpc.min()}  median {dpc.median():.0f}  max {dpc.max()}")
    print(f"publications contributing a single compound : {(dpc == 1).sum()}")
    print(f"share of compounds from the 10 largest publications : "
          f"{100*dpc.head(10).sum()/len(df):.1f} %")

    # ------------------------------------------- repeat measurements / spread
    rule("REPEAT MEASUREMENTS AND INTER-ASSAY SPREAD")
    ACT = pd.DataFrame(acts)
    ACT = ACT[ACT.molecule_chembl_id.isin(set(mol_ids))].copy()
    ACT["standard_value"] = pd.to_numeric(ACT.standard_value, errors="coerce")
    hlm = ACT[
        ACT.assay_description.fillna("").str.contains("human liver microsom", case=False)
        | ACT.assay_chembl_id.isin(set(assay_ids))
    ]
    hlm = hlm[(hlm.standard_units == "hr") & hlm.standard_value.notna()]
    print(f"HLM T1/2 records in ChEMBL for these compounds : {len(hlm)}")
    per = hlm.groupby("molecule_chembl_id").agg(
        n_records=("standard_value", "size"),
        n_assays=("assay_chembl_id", "nunique"),
        n_docs=("document_chembl_id", "nunique"),
        vmin=("standard_value", "min"), vmax=("standard_value", "max"))
    rep = per[per.n_assays > 1].copy()
    print(f"compounds measured in more than one assay       : {len(rep)} "
          f"({100*len(rep)/len(df):.1f} % of the curated set)")
    if len(rep):
        rep["fold_difference"] = rep.vmax / rep.vmin
        rep["ln_range"] = np.log(rep.vmax) - np.log(rep.vmin)
        print(f"   fold-difference : median {rep.fold_difference.median():.2f}x  "
              f"90th pct {rep.fold_difference.quantile(.9):.2f}x  max {rep.fold_difference.max():.2f}x")
        print(f"   agree within 2-fold : {(rep.ln_range < np.log(2)).sum()}/{len(rep)} "
              f"({100*(rep.ln_range < np.log(2)).mean():.0f} %)"
              f"   within 3-fold : {(rep.ln_range < np.log(3)).sum()}/{len(rep)} "
              f"({100*(rep.ln_range < np.log(3)).mean():.0f} %)")

        # Measurement-error variance by one-way random effects over replicate
        # groups: sigma_e^2 = SS_within / df_within.  The ceiling on test r2
        # achievable against noisy observed values is 1 - sigma_e^2 / Var(y).
        hlm = hlm.copy()
        hlm["ln"] = np.log(hlm.standard_value)
        multi = hlm.groupby("molecule_chembl_id").ln.size()
        multi = multi[multi > 1].index
        sub = hlm[hlm.molecule_chembl_id.isin(multi)].copy()
        sub["dev"] = sub.ln - sub.molecule_chembl_id.map(hlm.groupby("molecule_chembl_id").ln.mean())
        var_e = (sub.dev ** 2).sum() / (len(sub) - len(multi))
        var_y = df.ln_t_half.var(ddof=1)
        print(f"\n   pooled within-compound error  sigma_e = {np.sqrt(var_e):.3f} ln-units "
              f"(sigma_e^2 = {var_e:.4f})")
        print(f"   dataset variance of ln t1/2            = {var_y:.4f}")
        print(f"   => ceiling on test r2 = 1 - sigma_e^2/var_y = {1 - var_e/var_y:.3f}")

        # The pooled estimate is dominated by a handful of irreconcilable pairs
        # (up to 918-fold), which are far more likely to be curation errors in
        # ChEMBL than genuine assay noise. Report a robust estimate alongside.
        absdev = sub.groupby("molecule_chembl_id").dev.apply(lambda s: s.abs().max())
        keep = absdev[absdev <= absdev.quantile(0.90)].index
        sub2 = sub[sub.molecule_chembl_id.isin(keep)]
        var_e2 = (sub2.dev ** 2).sum() / (len(sub2) - len(keep))
        print(f"   excluding the 10 % most discordant compounds: sigma_e = {np.sqrt(var_e2):.3f}"
              f"  => ceiling r2 = {1 - var_e2 / var_y:.3f}")
        print(f"   CAUTION: n = {len(multi)} replicate compounds only, and they are not a random "
              f"sample of the\n            dataset, so both figures are indicative rather than "
              f"precise.")
        rep.sort_values("fold_difference", ascending=False).to_csv(
            RESULTS / "step1c_repeat_measurements.csv")
        print(f"   [written] {RESULTS/'step1c_repeat_measurements.csv'}")

    # ------------------------------------------- between-assay target spread
    rule("BETWEEN-ASSAY TARGET DISTRIBUTION")
    g = df.groupby("assay_chembl_id").ln_t_half.agg(["size", "mean", "std"])
    big = g[g["size"] >= 10].sort_values("mean")
    print(f"assays with >= 10 compounds: {len(big)}  (covering "
          f"{100*big['size'].sum()/len(df):.1f} % of compounds)")
    print(f"   assay mean ln t1/2 ranges {big['mean'].min():.2f} to {big['mean'].max():.2f}")
    grand = df.ln_t_half.var(ddof=1)
    within = df.groupby("assay_chembl_id").ln_t_half.transform("mean")
    ss_within = ((df.ln_t_half - within) ** 2).sum()
    ss_total = ((df.ln_t_half - df.ln_t_half.mean()) ** 2).sum()
    print(f"   share of total ln t1/2 variance lying BETWEEN assays: "
          f"{100*(1 - ss_within/ss_total):.1f} %")
    print("   CAUTION: assays measured different chemotypes, so this share mixes "
          "protocol effects with\n            chemistry. It is an upper bound on "
          "systematic protocol bias, not an estimate of it.")

    # ------------------------------------------------------------- outputs
    P.drop(columns=["description"]).assign(description=P.description).to_csv(
        RESULTS / "step1c_assay_protocols.csv", index=False)
    keep = [c for c in ["document_chembl_id", "journal", "year", "volume", "first_page",
                        "doi", "title", "authors", "doc_type"] if c in D]
    D[keep].to_csv(RESULTS / "step1c_documents.csv", index=False)
    df[["mol_id", "molecule_chembl_id", "assay_chembl_id", "document_chembl_id"]].to_csv(
        RESULTS / "step1c_compound_provenance.csv", index=False)
    print(f"\n[written] {RESULTS/'step1c_assay_protocols.csv'}")
    print(f"[written] {RESULTS/'step1c_documents.csv'}")
    print(f"[written] {RESULTS/'step1c_compound_provenance.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
