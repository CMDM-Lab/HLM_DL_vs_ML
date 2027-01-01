"""Usage:
    python 78_ensemble_subsets.py

Score every subset of the eight families as an in-domain ensemble.

Section 2.5 reports that averaging the families beats the best single one. The
question a reader asks next is whether that is the work of one complementary
pair or of breadth, and a single ensemble cannot answer it. This scores all 255
non-empty subsets on the same 25 random-split folds, by averaging the member
predictions of ln half-life, and contrasts each against the best single family
with the dependence-aware interval used everywhere else in the paper.

Selection is not free: the best subset at each size is the maximum over
C(8,k) candidates and carries a winner's curse, so the size curve reports the
mean over all subsets of a size alongside that maximum, and the text draws on
the mean.

Reads  results/predictions_full_strict/, data/curated/HLM_strict.csv,
       data/cv_splits_strict.json
Writes results/revision/revision_ensemble_pairs.csv    all 28 two-family pairs
       results/revision/revision_ensemble_subsets.csv  all 255 subsets
"""
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RW = Path(os.environ.get("HLM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(RW / "src"))
from revision_common import (CLASSICAL, banner, dataset, fold_prediction,  # noqa: E402
                             nb_interval, out_dir, provenance, splits)

FAMILIES = ["SVR", "LGBM", "RF", "kNN", "MLP", "DMPNN", "GCN", "ChemBERTa"]


def main() -> int:
    banner("REVISION - every ensemble subset of the eight families")
    provenance()

    dat, sp = dataset(), splits()
    y = dat["ln_t_half"].to_numpy()
    folds = [f"random_r{r}_f{f}" for r in range(5) for f in range(5)]
    rho = len(sp[folds[0]]["test"]) / len(sp[folds[0]]["train"])

    cache = {}
    for k in folds:
        te = np.asarray(sp[k]["test"], dtype=int)
        cache[k] = (y[te], {f: fold_prediction(f, k) for f in FAMILIES})
    print(f"{len(folds)} folds x {len(FAMILIES)} families; rho = {rho:.4f}")

    def r2_of(members):
        out = np.empty(len(folds))
        for i, k in enumerate(folds):
            yt, pr = cache[k]
            pe = np.mean([pr[m] for m in members], axis=0)
            out[i] = 1 - np.sum((yt - pe) ** 2) / np.sum((yt - yt.mean()) ** 2)
        return out

    singles = {f: r2_of([f]) for f in FAMILIES}
    best = max(singles, key=lambda f: singles[f].mean())
    base = singles[best]
    print(f"best single family: {best} ({base.mean():.4f})")

    # ---- every subset -----------------------------------------------------
    recs = []
    for k in range(1, len(FAMILIES) + 1):
        for sub in itertools.combinations(FAMILIES, k):
            v = r2_of(list(sub))
            d = v - base
            st = nb_interval(d, rho) if k > 1 or sub[0] != best else None
            recs.append(dict(k=k, members="+".join(sub), r2=v.mean(), r2_sd=v.std(ddof=1),
                             gain_vs_best_single=d.mean(),
                             lo95_nb=st["lo95_nb"] if st else np.nan,
                             hi95_nb=st["hi95_nb"] if st else np.nan,
                             p_nb=st["p_nb"] if st else np.nan))
    S = pd.DataFrame(recs)

    print("\nsize curve over all subsets of each size")
    print(f"{'k':>2} {'subsets':>8} {'mean r2':>9} {'best r2':>9} {'better than ' + best:>22}")
    for k, g in S.groupby("k"):
        nb = int(((g.p_nb < 0.05) & (g.gain_vs_best_single > 0)).sum())
        print(f"{k:>2} {len(g):>8} {g.r2.mean():9.4f} {g.r2.max():9.4f} {f'{nb} of {len(g)}':>22}")

    # ---- the 28 pairs, with Holm over them --------------------------------
    P = S[S.k == 2].copy()
    kind = {f: ("classical" if f in CLASSICAL else "deep") for f in FAMILIES}
    P["kinds"] = ["".join(sorted({kind[a][0] for a in m.split("+")}))
                  for m in P.members]
    P["gain_vs_own_best"] = [
        (r2_of(m.split("+")) - max((singles[a] for a in m.split("+")),
                                   key=lambda v: v.mean())).mean() for m in P.members]
    o = np.argsort(P.p_nb.values)
    run, holm = 0.0, np.empty(len(P))
    for rank, idx in enumerate(o):
        run = max(run, (len(P) - rank) * P.p_nb.values[idx])
        holm[idx] = min(run, 1.0)
    P["p_holm"] = holm
    P = P.sort_values("r2", ascending=False)

    od = out_dir()
    P.to_csv(od / "revision_ensemble_pairs.csv", index=False)
    S.to_csv(od / "revision_ensemble_subsets.csv", index=False)
    better = int(((P.p_nb < 0.05) & (P.gain_vs_best_single > 0)).sum())
    worse = int(((P.p_nb < 0.05) & (P.gain_vs_best_single < 0)).sum())
    print(f"\npairs significantly better than {best}: {better} of {len(P)}"
          f"   significantly worse: {worse}")
    print(f"pairs surviving Holm over the 28      : {int((P.p_holm < 0.05).sum())}")
    print(f"pairs beating their own better member : "
          f"{int((P.gain_vs_own_best > 0).sum())} of {len(P)}")
    all8 = nb_interval(r2_of(FAMILIES) - base, rho)
    print(f"\nall eight: r2 {S[S.k == 8].r2.iloc[0]:.4f}  gain {all8['mean']:+.4f} "
          f"[{all8['lo95_nb']:+.4f}, {all8['hi95_nb']:+.4f}]  p = {all8['p_nb']:.4f}")
    print(f"\n[written] {od / 'revision_ensemble_pairs.csv'}")
    print(f"[written] {od / 'revision_ensemble_subsets.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
