#!/usr/bin/env python
"""
Step 0 - Scoping query: what would the thesis criteria yield from ChEMBL_37 today?

The thesis dataset was extracted on 12 March 2021 (ChEMBL ~v28) and the criteria
are recorded in prose in data_searching_protocol.docx. This script reimplements
that funnel programmatically against the current release and reports the survivor
count at every stage, so the decision to re-curate or not rests on a number
rather than a guess.

It is a COUNT, not a dataset build. Nothing downstream consumes its output; the
point is to learn the yield before committing to a rebuild.

The thesis funnel, as recorded in the protocol document:
    human liver microsomes activity          359,595
    t1/2 filter                                9,129
    - wrong species                            8,579
    - non-liver                                6,337
    - t1/2 value not determined                5,590
    - incorrect t1/2 unit label                5,583
    - phase 2 (glucuronidation, UDPGA)         5,504
    - human liver supersomes                   5,484
    - measured without NADPH                   5,458
    - in the presence of inhibitor             5,230
    - duplicates (same SMILES and value)       4,920
    then: concentration curation, 0.1-3 uM window, outlier and macrocycle
    removal, ion stripping, metal exclusion  ->  1,557 compounds

Usage:  python 00_rescope_chembl.py [--refresh]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import socksio  # noqa: F401
import urllib.request as urlreq

RW = Path(os.environ.get("HLM_ROOT", "/Users/wangpeihua/Documents/HLM Claude Science"))
CACHE = RW / "data" / "chembl_cache" / "rescope_T12_hr.json"
BASE = "https://www.ebi.ac.uk/chembl/api/data"

KEEP_FIELDS = ["molecule_chembl_id", "canonical_smiles", "assay_chembl_id",
               "assay_description", "standard_relation", "standard_value",
               "standard_units", "target_organism", "document_chembl_id",
               "data_validity_comment", "potential_duplicate", "assay_type"]

OTHER_SPECIES = r"\b(rat|rats|mouse|mice|murine|dog|dogs|canine|monkey|cynomolgus|rhesus|" \
                r"rabbit|hamster|bovine|porcine|pig|guinea)\b"
NON_MICROSOME = r"\b(hepatocyte|hepatocytes|S9|cytosol|supersome|supersomes|plasma|blood|" \
                r"recombinant|insect)\b"
PHASE2 = r"\b(glucuronidation|UDPGA|UGT|glucuronide|sulfation|SULT)\b"
INHIBITOR = r"\b(inhibitor|inhibition|ketoconazole|quinidine|furafylline|in presence of .*inhibitor)\b"
NO_NADPH = r"(without|absence of|minus|no)\s+NADPH"
RE_CONC = re.compile(r"(?:at|with)\s+([\d.]+)\s*(?:u|µ|micro)M", re.I)
RE_MGML = re.compile(r"mg\s*/\s*m[lL]")


def fetch_all(refresh: bool = False) -> pd.DataFrame:
    if CACHE.exists() and not refresh:
        return pd.DataFrame(json.loads(CACHE.read_text()))
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    rows, offset, total = [], 0, None
    while True:
        url = (f"{BASE}/activity.json?standard_type=T1/2&standard_units=hr"
               f"&limit=1000&offset={offset}")
        for attempt in range(4):
            try:
                j = json.load(urlreq.urlopen(url, timeout=180))
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        acts = j["activities"]
        rows.extend({k: a.get(k) for k in KEEP_FIELDS} for a in acts)
        meta = j["page_meta"]
        total = meta["total_count"]
        offset += meta["limit"]
        print(f"   retrieved {len(rows)}/{total}", flush=True)
        if offset >= total or not acts:
            break
    CACHE.write_text(json.dumps(rows))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    print("=" * 78)
    print("CHEMBL_37 SCOPING QUERY - thesis criteria, reimplemented")
    print("=" * 78)
    A = fetch_all(args.refresh)
    A["standard_value"] = pd.to_numeric(A.standard_value, errors="coerce")
    d = A.assay_description.fillna("")
    print(f"\nall T1/2 records in hours: {len(A)}")

    funnel = []

    def step(name, mask):
        nonlocal A, d
        before = len(A)
        A = A[mask].copy()
        d = A.assay_description.fillna("")
        funnel.append({"step": name, "removed": before - len(A), "remaining": len(A)})
        print(f"   {name:46s} -{before-len(A):6d}  -> {len(A):6d}")
        return A

    print("\nrecord-level filters:")
    step("mentions human liver microsomes", d.str.contains("human liver microsom", case=False))
    step("no other species mentioned", ~d.str.contains(OTHER_SPECIES, case=False, regex=True))
    step("not hepatocyte/S9/supersome/plasma", ~d.str.contains(NON_MICROSOME, case=False, regex=True))
    step("t1/2 value determined and positive", A.standard_value.notna() & (A.standard_value > 0))
    step("relation is '='", A.standard_relation.fillna("").str.strip().isin(["=", "='", "'='"]))
    step("not phase 2 conjugation", ~d.str.contains(PHASE2, case=False, regex=True))
    step("not measured without NADPH", ~d.str.contains(NO_NADPH, case=False, regex=True))
    step("not in the presence of an inhibitor", ~d.str.contains(INHIBITOR, case=False, regex=True))
    step("concentration not given in mg/mL", ~d.str.contains(RE_MGML, regex=True))
    step("no ChEMBL data-validity warning", A.data_validity_comment.isna())
    step("SMILES present", A.canonical_smiles.notna())

    # ---- concentration window, reported both ways ------------------------
    conc = d.str.extract(RE_CONC)[0].astype(float)
    A["substrate_uM"] = conc.values
    in_win = A.substrate_uM.between(0.1, 3.0)
    stated = A.substrate_uM.notna()
    print(f"\nsubstrate concentration: stated for {int(stated.sum())} records "
          f"({100*stated.mean():.1f} %)")
    print(f"   within 0.1-3 uM          : {int(in_win.sum())}")
    print(f"   stated but outside window: {int((stated & ~in_win).sum())}")
    print(f"   unstated                 : {int((~stated).sum())}")

    for label, keep in [("permissive (in window OR unstated)", in_win | ~stated),
                        ("strict (in window only)", in_win)]:
        S = A[keep]
        # thesis duplicate rule: group by structure; discard if the spread exceeds
        # 15 minutes, otherwise average
        g = S.groupby("canonical_smiles").standard_value
        spread = (g.max() - g.min()) * 60                      # minutes
        keep_struct = spread[spread <= 15].index
        n_struct = S.canonical_smiles.nunique()
        n_kept = len(keep_struct)
        print(f"\n{label}:")
        print(f"   records                        {len(S):6d}")
        print(f"   distinct structures            {n_struct:6d}")
        print(f"   surviving the 15-min rule      {n_kept:6d}  "
              f"(discarded {n_struct-n_kept} as high-divergence)")
        funnel.append({"step": f"compounds, {label}", "removed": np.nan, "remaining": n_kept})

    F = pd.DataFrame(funnel)
    F.to_csv(RW / "results" / "step0_rescope_funnel.csv", index=False)
    A.to_csv(RW / "results" / "step0_rescope_surviving_records.csv.gz",
             index=False, compression="gzip")
    print(f"\n[written] results/step0_rescope_funnel.csv")
    print(f"[written] results/step0_rescope_surviving_records.csv.gz")
    print("\nNOTE: molecular filters (ion stripping, metal exclusion, macrocycle and")
    print("      MW/t1/2 outlier removal) are NOT applied here - they reduce the count")
    print("      further by a few per cent. This is an upper bound on the yield.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
