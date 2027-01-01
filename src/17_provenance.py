#!/usr/bin/env python
"""Usage:

    python src/17_provenance.py
"""
from pathlib import Path
import gzip
import importlib.util
import json
import sys

import pandas as pd

RW = Path(__file__).resolve().parents[1]
R = RW / "results"
CACHE = RW / "data" / "chembl_cache"

# The working tree keeps the raw ChEMBL response uncompressed in the API cache;
# the published repository ships it gzipped under data/raw/. Accept either, so
# the script runs in a fresh clone as well as here.
RAW_CANDIDATES = [
    CACHE / "rescope_T12_hr.json",
    RW / "data" / "raw" / "chembl37_T12_hr.json.gz",
]


def load_raw_records():
    for path in RAW_CANDIDATES:
        if path.exists():
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt") as fh:
                return json.load(fh), path
    return None, None


def _load_helpers():
    """Reuse fetch_many/parse_protocol from the step-1 script without running it."""
    spec = importlib.util.spec_from_file_location("ap", RW / "src" / "03_assay_provenance.py")
    m = importlib.util.module_from_spec(spec)
    argv = sys.argv
    sys.argv = ["03_assay_provenance.py"]
    try:
        spec.loader.exec_module(m)
    except SystemExit:
        pass
    finally:
        sys.argv = argv
    return m


def main() -> int:
    m = _load_helpers()
    S = pd.read_csv(RW / "data" / "curated" / "HLM_strict.csv")

    A = S.drop_duplicates("assay_chembl_id")[
        ["assay_chembl_id", "document_chembl_id", "assay_description"]].copy()
    prot = A.assay_description.fillna("").map(m.parse_protocol).apply(pd.Series)
    A = pd.concat([A.reset_index(drop=True), prot.reset_index(drop=True)], axis=1)

    # ---- publication years: reuse what is cached, fetch only the remainder ----
    docs = sorted(set(S.document_chembl_id.dropna()))
    have = {}
    old = R / "step1c_documents.csv"
    if old.exists():
        d = pd.read_csv(old)
        have = dict(zip(d.document_chembl_id, d.year))
    missing = [d for d in docs if d not in have or pd.isna(have.get(d))]
    if missing:
        # results/step1c_documents.csv covers every document of the shipped
        # dataset, so a fresh clone reaches here only for records ChEMBL has
        # no year for. Fetching needs requests and the network; without either
        # the year stays empty, which is what the released table holds anyway.
        try:
            print(f"fetching {len(missing)} document record(s) from ChEMBL ...")
            recs = m.cached("documents_strict",
                            lambda: m.fetch_many("document", missing))
            for r in recs:
                have[r["document_chembl_id"]] = r.get("year")
        except Exception as exc:
            print(f"  not fetched ({type(exc).__name__}: {exc});"
                  f" {len(missing)} row(s) keep an empty year")
    A["year"] = A.document_chembl_id.map(have)

    A.to_csv(R / "step6_assay_provenance_strict.csv", index=False)

    yrs = pd.to_numeric(pd.Series([have.get(d) for d in docs]), errors="coerce").dropna()
    n_assay, n_doc = len(A), len(docs)

    # the pre-filter pool: every human-liver-microsome record before the strict
    # substrate window was applied, so the reporting rates are not circular
    pool_n = pool_sub = None
    rec, raw = load_raw_records()
    if rec is not None:
        print(f"raw records from {raw.relative_to(RW)}")
        P = pd.DataFrame(rec)
        desc_col = "assay_description" if "assay_description" in P else "description"
        P = P.dropna(subset=["assay_chembl_id"]).drop_duplicates("assay_chembl_id")
        hlm = P[P[desc_col].fillna("").str.contains(
            r"human.*(?:liver microsom|HLM)|HLM", case=False, regex=True)]
        pp = hlm[desc_col].fillna("").map(m.parse_protocol).apply(pd.Series)
        pool_n = len(hlm)
        pool_sub = int(pp.substrate_uM.notna().sum())

    # the one assay removed by the degeneracy rule R19, described from the data
    deg = dict(degenerate_assay="CHEMBL3882749", degenerate_n=None,
               degenerate_values=None)
    if rec is not None:
        Q = pd.DataFrame(rec)
        q = Q[Q.assay_chembl_id == "CHEMBL3882749"]
        if len(q):
            deg["degenerate_n"] = int(q.molecule_chembl_id.nunique())
            deg["degenerate_values"] = int(q.standard_value.nunique())

    out = pd.DataFrame([dict(
        dataset="strict",
        n_compounds=len(S), n_assays=n_assay, n_documents=n_doc,
        year_min=int(yrs.min()) if len(yrs) else None,
        year_max=int(yrs.max()) if len(yrs) else None,
        years_known=int(len(yrs)),
        n_albumin=int(A.mentions_albumin.sum()),
        n_protein_conc=int(A.protein_mg_per_mL.notna().sum()),
        n_incubation=int(A.incubation_min.notna().sum()),
        pct_incubation=100 * A.incubation_min.notna().mean(),
        n_substrate=int(A.substrate_uM.notna().sum()),
        pct_substrate=100 * A.substrate_uM.notna().mean(),
        pool_assays=pool_n, pool_substrate=pool_sub,
        pct_pool_substrate=(100 * pool_sub / pool_n) if pool_n else None,
        **deg,
    )])
    out.round(4).to_csv(R / "step6_provenance_summary_strict.csv", index=False)
    print(out.T.to_string(header=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
