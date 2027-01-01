#!/usr/bin/env python
"""Summarise the equal-evaluation budget sweep.

src/85_derive_n.py refits each family at the best configuration among its first
N completed trials and writes one row per family, fold and budget to
results/e1-sweep.csv. The two tables the paper quotes from it - the per-family
curve of Figure 3f and the class contrast of Figure 3g and Table S8 - were
derived interactively during the revision and had no script, so a reader could
not regenerate them. This closes that gap.

The dependence correction uses rho = n_test / n_train read from the sweep file
itself rather than a constant, so the ratio can never drift from the run it
describes. nb_interval is imported from revision_common, which is also what
src/70 uses: one definition, because the earlier duplicate of this formula is
how a wrong denominator survived in one copy.

    python src/88_sweep_summary.py
        -> results/e1_sweep_r2_by_budget.csv
        -> results/e1_sweep_contrast.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

RW = Path(os.environ.get("HLM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(RW / "src"))
from revision_common import CLASSICAL, nb_interval      # noqa: E402


def main() -> int:
    # e1-sweep-strict.csv in a clone; the working tree keeps it untagged.
    cands = [RW / "results" / "e1-sweep-strict.csv", RW / "results" / "e1-sweep.csv"]
    src = next((c for c in cands if c.exists()), None)
    if src is None:
        raise SystemExit(f"missing {cands[0]}; it is shipped with this repository, "
                         f"and src/80_benchmark_budget_modes.py regenerates it on a GPU")
    sw = pd.read_csv(src)
    budgets = sorted(sw["n_budget"].unique())
    print(f"{len(sw)} refits, {sw['family'].nunique()} families, budgets {budgets}")

    # ---- per-family curve (Figure 3f) -------------------------------------
    piv = sw.pivot_table(index="family", columns="n_budget", values="r2", aggfunc="mean")
    piv.columns = [str(int(c)) for c in piv.columns]
    piv["gain 10->50"] = piv[str(int(budgets[-1]))] - piv[str(int(budgets[0]))]
    piv = piv.sort_values(str(int(budgets[-1])), ascending=False)

    # ---- class contrast at each budget (Figure 3g, Table S8) --------------
    rho = float(sw["n_test"].mean() / sw["n_train"].mean())
    print(f"rho = n_test / n_train = {rho:.4f}")
    rows = []
    for n in budgets:
        g = sw[sw["n_budget"] == n]
        w = g.pivot_table(index="fold", columns="family", values="r2")
        cl = [c for c in w.columns if c in CLASSICAL]
        dp = [c for c in w.columns if c not in CLASSICAL]
        d = (w[cl].mean(axis=1) - w[dp].mean(axis=1)).to_numpy()
        r = nb_interval(d, rho)
        rows.append({"N": int(n), "diff": r["mean"], "lo95_nb": r["lo95_nb"],
                     "hi95_nb": r["hi95_nb"], "p_nb": r["p_nb"], "se_nb": r["se_nb"]})
    con = pd.DataFrame(rows)

    out = RW / "results"
    piv.to_csv(out / "e1_sweep_r2_by_budget.csv")
    con.to_csv(out / "e1_sweep_contrast.csv", index=False)
    print("\n" + con.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nspread of the point estimates {con['diff'].max() - con['diff'].min():.4f}, "
          f"single-estimate standard errors {con['se_nb'].min():.4f} to {con['se_nb'].max():.4f}")
    print("[written] results/e1_sweep_r2_by_budget.csv and results/e1_sweep_contrast.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
