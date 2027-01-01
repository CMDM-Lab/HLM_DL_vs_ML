"""Usage:
    python 79_convergence_budget.py

Summarise the convergence-based tuning budget against the published one.

Reviewer 1 asked for an equal count of evaluations or a convergence rule in
place of equal seconds. src/80_benchmark_budget_modes.py --mode convergence
runs the second: each search stops when ten consecutive trials fail to improve
the validation score, so every family tunes until it stops learning rather
than until the clock runs out. This reduces that run to the comparison the
article makes, against the published 120-second run on the same folds and the
same families.

ChemBERTa is absent from the convergence run for the reason it is absent from
the evaluation sweep: one search at its cost exceeds the whole benchmark.

Reads  results/e2-convergence-strict.csv, results/full-strict.csv
Writes results/revision/revision_convergence_budget.csv
"""
import os
import sys
from pathlib import Path

import pandas as pd

RW = Path(os.environ.get("HLM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(RW / "src"))
from revision_common import CLASSICAL, banner, nb_interval, out_dir, provenance  # noqa: E402

KEY = ["regime", "repeat", "fold_index"]


def main() -> int:
    banner("REVISION - convergence-based tuning budget")
    provenance()
    ep = RW / "results" / "e2-convergence-strict.csv"
    fp = RW / "results" / "full-strict.csv"
    for p in (ep, fp):
        if not p.exists():
            raise SystemExit(f"missing {p}")
    E, F = pd.read_csv(ep), pd.read_csv(fp)

    fams = sorted(E.family.unique())
    folds = E[KEY].drop_duplicates()
    P = F.merge(folds, on=KEY)
    P = P[P.family.isin(fams)]
    rho = float(E.n_test.mean() / E.n_train.mean())
    print(f"convergence run: {len(E)} rows, {len(fams)} families x {len(folds)} folds, "
          f"patience {sorted(E.patience.unique())}")
    print(f"published 120 s on the same folds and families: {len(P)} rows; rho = {rho:.4f}")

    a = E.groupby("family").agg(r2_convergence=("r2", "mean"),
                                trials_convergence=("n_trials", "mean"),
                                search_s_convergence=("search_s", "mean"))
    b = P.groupby("family").agg(r2_120s=("r2", "mean"), trials_120s=("n_trials", "mean"))
    T = a.join(b)
    T["kind"] = ["classical" if f in CLASSICAL else "deep" for f in T.index]
    T["delta"] = T.r2_convergence - T.r2_120s
    T = T.sort_values(["kind", "r2_convergence"], ascending=[True, False])
    print()
    print(T.round(4).to_string())

    cl = [f for f in fams if f in CLASSICAL]
    dp = [f for f in fams if f not in CLASSICAL]
    rows = []
    for name, df in (("convergence", E), ("published 120 s", P)):
        piv = df.pivot_table(index="fold", columns="family", values="r2")
        st = nb_interval((piv[cl].mean(axis=1) - piv[dp].mean(axis=1)).values, rho)
        rows.append(dict(budget=name, contrast=st["mean"], lo95_nb=st["lo95_nb"],
                         hi95_nb=st["hi95_nb"], p_nb=st["p_nb"], folds=st["J"]))
        print(f"\nclassical mean - deep mean, {name}: {st['mean']:+.4f} "
              f"[{st['lo95_nb']:+.4f}, {st['hi95_nb']:+.4f}]  p = {st['p_nb']:.4f}")
    print(f"\nevaluations per family under convergence: "
          f"{T.trials_convergence.min():.1f} to {T.trials_convergence.max():.1f}")

    od = out_dir()
    T.reset_index().to_csv(od / "revision_convergence_budget.csv", index=False)
    pd.DataFrame(rows).to_csv(od / "revision_convergence_contrast.csv", index=False)
    print(f"\n[written] {od / 'revision_convergence_budget.csv'}")
    print(f"[written] {od / 'revision_convergence_contrast.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
