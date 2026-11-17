#!/usr/bin/env python3
"""Reproduce the measurement ceiling and add a bootstrap confidence interval.

The ceiling was originally computed interactively, which left the paper's key
interpretive benchmark without a script.  This reproduces it exactly and adds
the uncertainty quantification asked for in review.

Model.  A reading of compound i in assay a is y_ia = mu_i + e_ia with
Var(e) = sigma^2.  For a compound measured in k independent assays the sample
variance of its ln readings is an unbiased estimate of sigma^2, so the mean of
those within-compound variances estimates sigma^2 directly.  The best possible
predictor is mu_i, giving

    ceiling r2 = 1 - sigma^2 / Var(y)

where Var(y) is the variance of the modelled target over the curated set.
(Equivalently 1 - sigma_diff^2 / (2 Var(y)) when sigma_diff is the SD of
pairwise between-assay differences; sigma_diff = sqrt(2) * sigma.)

Outputs results/step6_ceiling_v2_strict_ci.csv
"""
from __future__ import annotations
import collections, json, pathlib
import numpy as np
import pandas as pd

RW = pathlib.Path(__file__).resolve().parents[1]
B_BOOT, SEED = 10000, 20261106

def _source_records():
    """The pinned ChEMBL response, from the working tree or the release tree.

    The working copy keeps it uncompressed under data/chembl_cache/; the
    published repository ships the same payload gzipped under data/raw/, so
    this script has to accept either or it cannot be re-run by a reader.
    """
    plain = RW / "data" / "chembl_cache" / "rescope_T12_hr.json"
    if plain.exists():
        return json.load(open(plain))
    packed = RW / "data" / "raw" / "chembl37_T12_hr.json.gz"
    if packed.exists():
        import gzip
        with gzip.open(packed, "rt") as fh:
            return json.load(fh)
    raise SystemExit(
        "source records not found; expected data/chembl_cache/rescope_T12_hr.json "
        "or data/raw/chembl37_T12_hr.json.gz")


recs = _source_records()
v2 = pd.read_csv(RW / "data" / "recurated_v2" / "HLM_v2_strict.csv")
keep = set(v2.molecule_chembl_id)

HLM = [r for r in recs
       if r["molecule_chembl_id"] in keep
       and r["standard_relation"] == "="
       and r["standard_value"] not in (None, "")
       and "liver microsom" in (r["assay_description"] or "").lower()
       and "human" in (r["assay_description"] or "").lower()]

# Every record in this pull is in hours (checked: standard_units is "hr" for
# all 2,696), so a log variance is unaffected by the unit and no conversion is
# needed. One value per (compound, assay).
by = collections.defaultdict(dict)
for r in HLM:
    try:
        v = float(r["standard_value"])
    except Exception:
        continue
    if v > 0:
        by[r["molecule_chembl_id"]][r["assay_chembl_id"]] = v

var_y = v2.ln_t_half.var(ddof=1)
best = (pd.read_csv(RW / "results" / "full-v2-strict.csv")
        .query("regime == 'random'").groupby("family").r2.mean().max())

# ---------------------------------------------------------------------------
# Which replicate records may contribute to sigma^2
#
# The denominator Var(y) is the variance of the curated dataset, so the
# numerator has to be estimated on records that could have entered it.
#
#   R15   t1/2 within 0.001-5.0 h, applied per RECORD, so every value in the
#         curated set passed it and the replicate pool must be filtered too.
#   R17b  replicate spread within 15 min, applied per COMPOUND and therefore
#         only ever binding on compounds that had replicates. The 2,575
#         single-assay compounds were never required to agree with anything,
#         so imposing it here would condition sigma^2 on an agreement the
#         modelled data does not have, and the ceiling would be too high.
#   dup   two assay records reporting an identical value are the same
#         measurement indexed twice, not two independent measurements; they
#         contribute exactly zero variance and pull sigma^2 down.
#
# The headline estimate applies R15 and drops duplicate reports. The other
# three are reported as a sensitivity table rather than buried.
# ---------------------------------------------------------------------------
R15_LO, R15_HI, R17B_MIN = 0.001, 5.0, 15.0


def pool(values_filter=None, require_distinct=False, spread_min=None):
    out = {}
    for m, a in by.items():
        v = list(a.values())
        if values_filter:
            v = [x for x in v if values_filter(x)]
        if len(v) < 2:
            continue
        if require_distinct and len(set(np.round(v, 9))) == 1:
            continue
        if spread_min is not None and (max(v) - min(v)) * 60 > spread_min:
            continue
        out[m] = np.array(v, dtype=float)
    return out


def summarise(name, p, rng):
    wv = np.array([np.log(v).var(ddof=1) for v in p.values()])
    folds = np.array([v.max() / v.min() for v in p.values()])
    s2 = float(wv.mean())
    ceil = 1 - s2 / var_y
    bs = np.array([1 - rng.choice(wv, len(wv), replace=True).mean() / var_y
                   for _ in range(B_BOOT)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    pct = np.percentile(100 * best / bs, [2.5, 97.5])
    return {
        "inclusion_rule": name,
        "n_multi_assay_compounds": len(p),
        "sigma_ln": float(np.sqrt(s2)), "sigma2": s2,
        "sd_pairwise_difference": float(np.sqrt(2 * s2)),
        "var_target": float(var_y),
        "ceiling_r2": float(ceil),
        "ceiling_r2_lo95": float(lo), "ceiling_r2_hi95": float(hi),
        "best_observed_r2": float(best),
        "pct_of_ceiling": float(100 * best / ceil),
        "pct_of_ceiling_lo95": float(pct[0]), "pct_of_ceiling_hi95": float(pct[1]),
        "median_fold_diff": float(np.median(folds)),
        "pct_over_3fold": float(100 * (folds > 3).mean()),
        "n_bootstrap": B_BOOT, "seed": SEED,
    }


in_r15 = (lambda x: R15_LO <= x <= R15_HI)
POOLS = [
    ("no curation filter (as first reported)", pool()),
    ("R15 window only", pool(in_r15)),
    ("R15 window, duplicate reports dropped", pool(in_r15, require_distinct=True)),
    ("R15 window and R17b concordance", pool(in_r15, spread_min=R17B_MIN)),
]
HEADLINE = "R15 window, duplicate reports dropped"

rows = [summarise(n, p, np.random.default_rng(SEED)) for n, p in POOLS]
S = pd.DataFrame(rows)
S.to_csv(RW / "results" / "step6_ceiling_sensitivity_v2_strict.csv", index=False)

print(f"target variance Var(y) = {var_y:.4f};  best observed r2 = {best:.4f}\n")
print(f"{'inclusion rule':40s} {'n':>4s} {'sigma':>6s} {'ceiling':>8s} "
      f"{'95% CI':>16s} {'attained':>9s}")
for r in rows:
    mark = " <- headline" if r["inclusion_rule"] == HEADLINE else ""
    print(f"{r['inclusion_rule']:40s} {r['n_multi_assay_compounds']:4d} "
          f"{r['sigma_ln']:6.3f} {r['ceiling_r2']:8.3f} "
          f"[{r['ceiling_r2_lo95']:.3f}, {r['ceiling_r2_hi95']:.3f}] "
          f"{r['pct_of_ceiling']:7.0f}%{mark}")

h = S[S.inclusion_rule == HEADLINE].drop(columns=["inclusion_rule"])
h.to_csv(RW / "results" / "step6_ceiling_v2_strict_ci.csv", index=False)
hr = h.iloc[0]
print(f"\nheadline: sigma {hr.sigma_ln:.3f} on {int(hr.n_multi_assay_compounds)} "
      f"compounds, ceiling {hr.ceiling_r2:.3f} "
      f"[{hr.ceiling_r2_lo95:.3f}, {hr.ceiling_r2_hi95:.3f}], best model "
      f"{hr.pct_of_ceiling:.0f}% [{hr.pct_of_ceiling_lo95:.0f}%, "
      f"{hr.pct_of_ceiling_hi95:.0f}%] of it")
print(f"median replicate fold-difference {hr.median_fold_diff:.2f}x; "
      f"{hr.pct_over_3fold:.0f}% differ by more than three-fold")
print("\n[written] results/step6_ceiling_sensitivity_v2_strict.csv")
print("[written] results/step6_ceiling_v2_strict_ci.csv  (headline row)")
