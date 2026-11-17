#!/usr/bin/env python
"""
Step 2 - Cross-validation splits.

Design agreed 2026-10-24, following the protocol Reviewer 1 named. The reviewer wrote
only "see Ash et al. ... follow the 5x5 cross validation procedure described therein";
the work is "Practically Significant Method Comparison Protocols for Machine Learning in
Small Molecule Drug Discovery", J Chem Inf Model 2025, 65, 9398-9411,
doi 10.1021/acs.jcim.5c01609 (code at github.com/polaris-hub/polaris-method-comparison).
Verified against the published PDF held at HLM/Practically Significant Method Comparison
Protocols for Machine Learning in Small Molecule Drug Discovery.pdf.

  * Repeated 5-fold cross-validation: 5 repeats x 5 folds = 25 evaluation folds.
    No separate holdout - every compound is used for both training and testing.
  * Two splitting regimes, run over the same 25-fold structure:
        random    - StratifiedKFold on deciles of ln t1/2
        scaffold  - StratifiedGroupKFold grouped on the Bemis-Murcko scaffold,
                    so no scaffold is ever shared between train and test
  * Inside each fold the training partition is split 80/20 into train/valid by
    the same mechanism as the outer split. Hyperparameter search and early
    stopping may see only `valid`; `test` is untouched until final scoring.

Outputs (read-write root):
    data/cv_splits.json      - explicit mol_id lists, the authoritative artefact
    data/cv_splits.csv       - one column per fold, train/valid/test labels
    results/step2_split_diagnostics.csv
    figures/ (none; diagnostics are tabular)

Usage:  python 04_make_splits.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

RDLogger.DisableLog("rdApp.*")

RW = Path("/Users/wangpeihua/Documents/HLM Claude Science")
DEFAULT_CLEAN = RW / "data" / "HLM_clean_1554.csv"

N_REPEATS, N_FOLDS, N_STRATA = 5, 5, 10
VALID_FRACTION = 0.20          # of the outer training partition
BASE_SEED = 20261024


def strata(y: np.ndarray, n: int = N_STRATA) -> np.ndarray:
    """Equal-frequency bins of the continuous target, for stratification."""
    return pd.qcut(y, q=n, labels=False, duplicates="drop").astype(int)


def inner_split(idx: np.ndarray, y_bin: np.ndarray, groups: np.ndarray | None,
                seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split an outer training partition into (train, valid) at VALID_FRACTION."""
    n_sub = int(round(1 / VALID_FRACTION))          # 5 -> a 20 % validation part
    if groups is None:
        sp = StratifiedKFold(n_splits=n_sub, shuffle=True, random_state=seed)
        tr, va = next(iter(sp.split(idx, y_bin)))
    else:
        sp = StratifiedGroupKFold(n_splits=n_sub, shuffle=True, random_state=seed)
        tr, va = next(iter(sp.split(idx, y_bin, groups)))
    return idx[tr], idx[va]


def build(df: pd.DataFrame) -> dict:
    y = df.ln_t_half.to_numpy()
    y_bin = strata(y)
    scaffolds = df.murcko_scaffold.fillna("").to_numpy()
    idx_all = df.mol_id.to_numpy()
    splits: dict[str, dict] = {}

    for regime in ("random", "scaffold"):
        for rep in range(N_REPEATS):
            seed = BASE_SEED + rep
            if regime == "random":
                outer = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                it = outer.split(idx_all, y_bin)
            else:
                outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
                it = outer.split(idx_all, y_bin, scaffolds)

            for fold, (tr_pos, te_pos) in enumerate(it):
                g = scaffolds[tr_pos] if regime == "scaffold" else None
                tr, va = inner_split(idx_all[tr_pos], y_bin[tr_pos], g, seed * 100 + fold)
                splits[f"{regime}_r{rep}_f{fold}"] = {
                    "train": sorted(int(i) for i in tr),
                    "valid": sorted(int(i) for i in va),
                    "test": sorted(int(i) for i in idx_all[te_pos]),
                }
    return splits


def diagnostics(df: pd.DataFrame, splits: dict) -> pd.DataFrame:
    """Per-fold checks: leakage, size, distribution match, train-test similarity."""
    y = df.set_index("mol_id").ln_t_half
    scaf = df.set_index("mol_id").murcko_scaffold
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = {int(m): gen.GetFingerprint(Chem.MolFromSmiles(s))
           for m, s in zip(df.mol_id, df.canonical_smiles)}

    rows = []
    for name, parts in splits.items():
        tr, va, te = parts["train"], parts["valid"], parts["test"]
        allp = tr + va + te
        # nearest-neighbour Tanimoto from each test compound to the training pool
        pool = [fps[i] for i in tr + va]
        nn = [max(DataStructs.BulkTanimotoSimilarity(fps[i], pool)) for i in te]
        rows.append({
            "fold": name,
            "regime": name.split("_")[0],
            "n_train": len(tr), "n_valid": len(va), "n_test": len(te),
            "covers_all": len(set(allp)) == len(df) == len(allp),
            "overlap_train_test": len(set(tr) & set(te)),
            "overlap_valid_test": len(set(va) & set(te)),
            "scaffold_overlap_train_test": len(set(scaf[tr]) & set(scaf[te])),
            "test_mean_ln": float(y[te].mean()),
            "test_sd_ln": float(y[te].std()),
            "ks_test_vs_full_p": float(stats.ks_2samp(y[te], y).pvalue),
            "nn_tanimoto_median": float(np.median(nn)),
            "nn_tanimoto_mean": float(np.mean(nn)),
        })
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DEFAULT_CLEAN))
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. v2_strict")
    args = ap.parse_args()
    tag = f"_{args.tag}" if args.tag else ""
    df = pd.read_csv(args.dataset)
    print(f"dataset: {args.dataset}")
    print(f"compounds {len(df)} | scaffolds {df.murcko_scaffold.nunique()}")

    splits = build(df)
    print(f"folds generated: {len(splits)} "
          f"({N_REPEATS} repeats x {N_FOLDS} folds x 2 regimes)")

    out_json = RW / "data" / f"cv_splits{tag}.json"
    out_json.write_text(json.dumps({
        "protocol": "repeated 5x5 cross-validation, no holdout",
        "reference": "Ash JR, Wognum C, Rodriguez-Perez R, Aldeghi M, Cheng AC, Clevert D-A, Engkvist O, Fang C, Price DJ, Hughes-Oliver JM, Walters WP. J Chem Inf Model 2025, 65, 9398-9411. doi 10.1021/acs.jcim.5c01609",
        "dataset": args.dataset,
        "n_compounds": int(len(df)),
        "n_repeats": N_REPEATS, "n_folds": N_FOLDS,
        "valid_fraction_of_training": VALID_FRACTION,
        "stratification": f"{N_STRATA} equal-frequency bins of ln t1/2",
        "scaffold_grouping": "Bemis-Murcko, StratifiedGroupKFold",
        "base_seed": BASE_SEED,
        "id_column": "mol_id",
        "splits": splits,
    }, indent=1))
    print(f"[written] {out_json}")

    # wide CSV mirroring the thesis-era format, for convenience
    wide = df[["mol_id", "molecule_chembl_id", "canonical_smiles",
               "t_half_hr", "ln_t_half", "class_3", "murcko_scaffold"]].copy()
    for name, parts in splits.items():
        lab = pd.Series("train", index=df.mol_id)
        lab[parts["valid"]] = "valid"
        lab[parts["test"]] = "test"
        wide[name] = lab.to_numpy()
    wide.to_csv(RW / "data" / f"cv_splits{tag}.csv", index=False)
    print(f"[written] {RW/'data'/f'cv_splits{tag}.csv'}")

    d = diagnostics(df, splits)
    d.to_csv(RW / "results" / f"step2_split_diagnostics{tag}.csv", index=False)
    print(f"[written] {RW/'results'/f'step2_split_diagnostics{tag}.csv'}")

    print("\n" + "=" * 78)
    print("VERIFICATION")
    print("=" * 78)
    print(f"every fold partitions all {len(df)} compounds exactly once : {bool(d.covers_all.all())}")
    print(f"maximum train/test index overlap                          : {int(d.overlap_train_test.max())}")
    print(f"maximum valid/test index overlap                          : {int(d.overlap_valid_test.max())}")
    sc = d[d.regime == "scaffold"]
    rn = d[d.regime == "random"]
    print(f"scaffold regime, max shared scaffolds train/test           : {int(sc.scaffold_overlap_train_test.max())}")
    print(f"random regime,   mean shared scaffolds train/test          : {rn.scaffold_overlap_train_test.mean():.1f}")
    print(f"\nfold sizes: train {d.n_train.min()}-{d.n_train.max()}  "
          f"valid {d.n_valid.min()}-{d.n_valid.max()}  test {d.n_test.min()}-{d.n_test.max()}")
    print(f"\ntest-vs-full distribution match (Kolmogorov-Smirnov p):")
    for r, g in d.groupby("regime"):
        print(f"   {r:9s} min p = {g.ks_test_vs_full_p.min():.3f}   "
              f"median p = {g.ks_test_vs_full_p.median():.3f}   "
              f"folds with p < 0.05: {(g.ks_test_vs_full_p < 0.05).sum()}/{len(g)}")
    print(f"\nnearest-neighbour Tanimoto from test compounds to their training pool:")
    for r, g in d.groupby("regime"):
        print(f"   {r:9s} median {g.nn_tanimoto_median.mean():.3f}   "
              f"mean {g.nn_tanimoto_mean.mean():.3f}")
    delta = (rn.nn_tanimoto_median.mean() - sc.nn_tanimoto_median.mean())
    print(f"\n=> the scaffold regime reduces median train-test similarity by {delta:.3f} "
          f"Tanimoto units,\n   which is the quantitative sense in which it is the harder task.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
