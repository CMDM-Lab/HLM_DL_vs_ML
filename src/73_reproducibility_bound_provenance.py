#!/usr/bin/env python
"""Revision analysis 4 - provenance of the replicate pool, and the bound.

Answers Reviewer 2 comment 3 and Reviewer 1 comment 1.

The submitted Supporting Information asserted that two assay records reporting
an identical value are "the same measurement indexed twice". That assertion
was never checked. Reviewer 2 asked us either to establish shared provenance
or to test what happens when equal-valued results from independently
documented assays are retained. This script does both.

1. PROVENANCE AUDIT. For every compound whose replicate values are all
   identical, it reports whether the records carry different ChEMBL document
   identifiers, whether their assay descriptions agree, and how many distinct
   assay pairs cover the tied compounds.

2. IS AN EXACT TIE PLAUSIBLE BY CHANCE? ChEMBL reports these half-lives
   coarsely, so ties are not vanishingly improbable and the question has to be
   answered quantitatively rather than by assertion. The script estimates the
   coincidence rate by drawing pairs of reported values at random from the
   empirical distribution of in-window values.

3. THE BOUND UNDER EACH INCLUSION RULE, including the provenance-aware rule the
   reviewer asked for (identical values retained when the documents differ).

4. REPRESENTATIVENESS of the replicated compounds against the rest of the
   curated set, which Reviewer 1 asked for.

The quantity is 1 - sigma^2 / Var(y), where sigma^2 is the mean within-compound
variance of ln half-life across independent assays. The manuscript now calls it
a between-assay reproducibility estimate rather than a measurement ceiling.

Outputs
    results/revision/revision_reproducibility_bound_rules.csv
    results/revision/revision_tie_provenance_audit.csv
    results/revision/revision_replicate_representativeness.csv
"""
from __future__ import annotations

import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revision_common import RW, banner, dataset, out_dir, per_fold, provenance

R15_LO, R15_HI = 0.001, 5.0        # the per-record half-life window of step R15
N_BOOT, SEED = 10000, 20261225


def source_records() -> list[dict]:
    """The pinned ChEMBL response, from the working tree or the release tree."""
    plain = RW / "data" / "chembl_cache" / "rescope_T12_hr.json"
    if plain.exists():
        return json.loads(plain.read_text())
    packed = RW / "data" / "raw" / "chembl37_T12_hr.json.gz"
    if packed.exists():
        with gzip.open(packed, "rt") as fh:
            return json.load(fh)
    raise SystemExit("source ChEMBL records not found")


def main() -> int:
    banner("REVISION 4 - replicate provenance and the reproducibility bound")
    provenance()

    recs = source_records()
    v2 = dataset()
    keep = set(v2.molecule_chembl_id)
    var_y = float(v2.ln_t_half.var(ddof=1))
    best = float(per_fold().query("regime == 'random'").groupby("family").r2.mean().max())
    print(f"\nVar(y) = {var_y:.4f} over {len(v2)} curated compounds; "
          f"best observed r2 = {best:.4f}")

    hlm = [r for r in recs
           if r["molecule_chembl_id"] in keep
           and r["standard_relation"] == "="
           and r["standard_value"] not in (None, "")
           and "liver microsom" in (r["assay_description"] or "").lower()
           and "human" in (r["assay_description"] or "").lower()]
    print(f"human liver microsomal records for curated compounds: {len(hlm)}")

    # one value per (compound, assay), carrying document id and description
    by = collections.defaultdict(dict)
    for r in hlm:
        try:
            v = float(r["standard_value"])
        except (TypeError, ValueError):
            continue
        if v > 0:
            by[r["molecule_chembl_id"]][r["assay_chembl_id"]] = (
                v, r.get("document_chembl_id"), (r.get("assay_description") or "").strip())

    # ---- 1. classify every replicate compound ------------------------------
    pools = {"all replicates retained": {},
             "identical values retained when documents differ": {},
             "all-identical compounds dropped (as submitted)": {}}
    cls = collections.Counter()
    tied, same_desc = [], 0
    for m, a in by.items():
        vals = [t for t in a.values() if R15_LO <= t[0] <= R15_HI]
        if len(vals) < 2:
            continue
        v = np.array([t[0] for t in vals], dtype=float)
        docs = [t[1] for t in vals]
        descs = [t[2] for t in vals]
        pools["all replicates retained"][m] = v
        if len(set(np.round(v, 9))) > 1:
            cls["values differ"] += 1
            pools["identical values retained when documents differ"][m] = v
            pools["all-identical compounds dropped (as submitted)"][m] = v
        elif len(set(docs)) > 1:
            cls["identical values, different documents"] += 1
            pools["identical values retained when documents differ"][m] = v
            tied.append((m, tuple(sorted(a.keys())), len(set(docs))))
            same_desc += len(set(descs)) == 1
        else:
            cls["identical values, same document"] += 1

    n_rep = len(pools["all replicates retained"])
    n_tie = cls["identical values, different documents"] + cls["identical values, same document"]
    print("\n--- replicate compounds inside the R15 window ---")
    for k, n in cls.items():
        print(f"  {k:<44}{n:>4}")

    pair_counts = collections.Counter(p for _, p, _ in tied)
    print(f"\nexact ties: {n_tie} of {n_rep} replicate compounds ({100*n_tie/n_rep:.1f}%)")
    print(f"  of the {len(tied)} tied compounds with DIFFERENT documents, "
          f"{same_desc} have byte-identical assay descriptions")
    print(f"  they are covered by {len(pair_counts)} distinct assay pairs; "
          f"the three largest cover {sum(n for _, n in pair_counts.most_common(3))}")

    # ---- 2. how often would independent readings coincide exactly? ---------
    rng = np.random.default_rng(SEED)
    in_window = np.array([float(r["standard_value"]) for r in hlm
                          if r["standard_value"] not in (None, "")
                          and R15_LO <= float(r["standard_value"]) <= R15_HI])
    draws = rng.choice(in_window, size=(N_BOOT, 2), replace=True)
    chance = float(np.mean(np.round(draws[:, 0], 9) == np.round(draws[:, 1], 9)))
    print(f"\nreported values: {len(in_window)} records, "
          f"{len(np.unique(np.round(in_window, 9)))} distinct")
    print(f"chance that two reported values coincide exactly: {100*chance:.2f}%")
    print(f"observed tie rate among replicate compounds:      {100*n_tie/n_rep:.1f}%")
    print(f"ratio: {(n_tie/n_rep)/chance:.0f}x what independent measurement would give")

    pd.DataFrame([{
        "n_replicate_compounds": n_rep,
        "n_exact_tie": n_tie,
        "tie_rate_pct": 100 * n_tie / n_rep,
        "n_tied_different_documents": cls["identical values, different documents"],
        "n_tied_same_document": cls["identical values, same document"],
        "n_tied_identical_assay_description": same_desc,
        "n_distinct_assay_pairs_covering_ties": len(pair_counts),
        "compounds_in_three_largest_assay_pairs":
            sum(n for _, n in pair_counts.most_common(3)),
        "chance_exact_tie_pct": 100 * chance,
        "enrichment_over_chance": (n_tie / n_rep) / chance,
        "n_bootstrap": N_BOOT, "seed": SEED,
    }]).to_csv(out_dir() / "revision_tie_provenance_audit.csv", index=False)

    # ---- 3. the bound under each inclusion rule ----------------------------
    rows = []
    for name, p in pools.items():
        wv = np.array([np.log(v).var(ddof=1) for v in p.values()])
        keys = list(p)
        boot = np.array([1 - wv[rng.integers(0, len(keys), len(keys))].mean() / var_y
                         for _ in range(N_BOOT)])
        s2 = float(wv.mean())
        bound = 1 - s2 / var_y
        folds = np.array([v.max() / v.min() for v in p.values()])
        rows.append({"inclusion_rule": name, "n_compounds": len(p),
                     "sigma_ln": float(np.sqrt(s2)), "sigma2": s2,
                     "bound_r2": bound,
                     "lo95": float(np.percentile(boot, 2.5)),
                     "hi95": float(np.percentile(boot, 97.5)),
                     "best_observed_r2": best,
                     "pct_of_bound": 100 * best / bound,
                     "median_fold_difference": float(np.median(folds)),
                     "pct_over_3fold": float(100 * np.mean(folds > 3))})
    B = pd.DataFrame(rows)
    print("\n--- between-assay reproducibility estimate, by inclusion rule ---")
    print(B.round(3).to_string(index=False))
    B.to_csv(out_dir() / "revision_reproducibility_bound_rules.csv", index=False)

    # ---- 4. are the replicated compounds representative? -------------------
    rep_ids = set(pools["all replicates retained"])
    v2 = v2.assign(replicated=v2.molecule_chembl_id.isin(rep_ids))
    props = [c for c in ["ln_t_half", "mw", "substrate_uM", "max_ring_size"]
             if c in v2.columns]
    reps = []
    for c in props:
        a = v2.loc[v2.replicated, c].dropna().to_numpy()
        b = v2.loc[~v2.replicated, c].dropna().to_numpy()
        if len(a) < 3 or len(b) < 3:
            continue
        sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                     / (len(a) + len(b) - 2))
        d = (a.mean() - b.mean()) / sd if sd > 0 else np.nan
        reps.append({"property": c, "n_replicated": len(a), "n_rest": len(b),
                     "mean_replicated": float(a.mean()), "mean_rest": float(b.mean()),
                     "cohens_d": float(d),
                     "p_mannwhitney": float(st.mannwhitneyu(a, b).pvalue)})
    R = pd.DataFrame(reps)
    print("\n--- are the replicated compounds representative of the rest? ---")
    print(R.round(4).to_string(index=False))
    R.to_csv(out_dir() / "revision_replicate_representativeness.csv", index=False)

    o = out_dir()
    for f in ["revision_tie_provenance_audit.csv",
              "revision_reproducibility_bound_rules.csv",
              "revision_replicate_representativeness.csv"]:
        print(f"[written] {o / f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
