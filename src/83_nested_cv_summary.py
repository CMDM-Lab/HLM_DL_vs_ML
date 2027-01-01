"""Usage:
    python 83_nested_cv_summary.py

Compare the published protocol against nested cross-validation, per family.

src/81_nested_cv.py re-runs five folds with an inner tuning loop and writes
results/e3-nested5-strict.csv. This reduces that run to the table the article
cites: each family's mean test r-squared under nested tuning beside its mean
over the same five folds of the published run, with the rank each ordering
gives it and the search effort behind both.

Reads  results/e3-nested5-strict.csv, results/full-strict.csv
Writes results/revision/revision_nested_cv.csv
"""
import os
import sys
from pathlib import Path

import pandas as pd

RW = Path(os.environ.get("HLM_ROOT", Path(__file__).resolve().parents[1]))
KEY = ["regime", "repeat", "fold_index"]


def main() -> int:
    nested_path = RW / "results" / "e3-nested5-strict.csv"
    full_path = RW / "results" / "full-strict.csv"
    for p in (nested_path, full_path):
        if not p.exists():
            raise SystemExit(f"missing {p}")

    N = pd.read_csv(nested_path)
    F = pd.read_csv(full_path)

    # The published run covers 50 folds; the nested run covers five of them.
    # Comparing means over different folds would confound the protocol with
    # the folds, so restrict the published side to the folds actually re-run.
    folds = N[KEY].drop_duplicates()
    sel = F.merge(folds, on=KEY)
    if sel.empty:
        raise SystemExit("no published rows match the nested folds")
    print(f"nested run: {len(N)} rows over {len(folds)} folds, "
          f"{N.family.nunique()} families")
    print(f"published rows on the same folds: {len(sel)}")

    pub = sel.groupby("family").agg(r2_published=("r2", "mean"),
                                    trials_published=("n_trials", "mean"))
    nst = N.groupby("family").agg(r2_nested=("r2", "mean"),
                                  trials_nested=("n_trials", "mean"),
                                  inner_fits_nested=("n_inner_fits", "mean"))
    T = pub.join(nst, how="inner")
    T["rank_published"] = T.r2_published.rank(ascending=False).astype(int)
    T["rank_nested"] = T.r2_nested.rank(ascending=False).astype(int)
    T["shift"] = T.r2_nested - T.r2_published

    kind = N.drop_duplicates("family").set_index("family")["kind"]
    T = T.join(kind).sort_values(["kind", "rank_published"])
    T = T.reset_index()[["family", "r2_published", "rank_published", "r2_nested",
                         "rank_nested", "shift", "trials_published",
                         "trials_nested", "inner_fits_nested"]]

    out = RW / "results" / "revision"
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "revision_nested_cv.csv", index=False)

    print()
    print(T.to_string(index=False,
                      float_format=lambda v: f"{v:8.4f}"))
    moved = T[T.rank_published != T.rank_nested]
    print()
    print(f"families whose rank changes under nested tuning: {len(moved)} of {len(T)}"
          + (f" ({', '.join(moved.family)})" if len(moved) else ""))
    s = T["shift"].abs()          # T.shift is DataFrame.shift, not the column
    print(f"largest shift in r-squared: {s.max():.4f} "
          f"({T.loc[s.idxmax(), 'family']})")
    print(f"[written] {out / 'revision_nested_cv.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
