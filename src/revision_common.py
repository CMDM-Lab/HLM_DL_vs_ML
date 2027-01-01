#!/usr/bin/env python
"""Shared loading helpers for the revision analyses (scripts 70-75).

Every revision script imports from here so that the dataset, the fold indices,
the stored per-fold predictions and the external set are read in exactly one
way. Nothing here computes a reported number; the scripts do that.

The revision analyses re-use the predictions written by the benchmark
(results/predictions_full_strict/, results/predictions_ext/) rather than
refitting anything, so they run on a laptop in seconds and need no GPU.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

RW = Path(os.environ.get("HLM_ROOT", Path(__file__).resolve().parents[1]))

FAMILIES = ["RF", "LGBM", "SVR", "kNN", "MLP", "GCN", "DMPNN", "ChemBERTa"]
CLASSICAL = ["RF", "LGBM", "SVR", "kNN"]
DEEP = ["MLP", "GCN", "DMPNN", "ChemBERTa"]
CEILING_LN = float(np.log(2.0))   # the NCATS 120-minute assay ceiling, in ln hours

OUT = RW / "results" / "revision"


def out_dir() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT


def per_fold() -> pd.DataFrame:
    """Per-fold benchmark results, one row per (family, regime, repeat, fold)."""
    df = pd.read_csv(RW / "results" / "full-strict.csv")
    df["cls"] = np.where(df.family.isin(DEEP), "deep", "classical")
    return df


def dataset() -> pd.DataFrame:
    return pd.read_csv(RW / "data" / "curated" / "HLM_strict.csv")


def splits(tag: str = "strict") -> dict:
    """Fold indices as released in Data_S4."""
    p = RW / "data" / f"cv_splits_{tag}.json"
    if not p.exists():
        p = RW / "Advanced Science" / "Data_S4.json"
        return json.loads(p.read_text())[tag]["splits"]
    return json.loads(p.read_text())["splits"]


def fold_prediction(family: str, fold: str) -> np.ndarray:
    return np.load(RW / "results" / "predictions_full_strict" / f"{family}__{fold}.npy")


def external() -> pd.DataFrame:
    return pd.read_csv(RW / "data" / "HLM_ncats.csv")


def external_predictions() -> dict:
    d = RW / "results" / "predictions_ext"
    return {f: np.load(d / f"ext_pred_{f}.npy") for f in FAMILIES}


def banner(title: str) -> None:
    print("=" * 78)
    print(title)
    print("=" * 78)


def provenance() -> None:
    """Print the exact interpreter and package versions behind the numbers."""
    import importlib
    import sys
    print(f"python {sys.version.split()[0]}")
    for m in ["numpy", "pandas", "scipy", "sklearn", "statsmodels"]:
        try:
            print(f"  {m:12s} {getattr(importlib.import_module(m), '__version__', '?')}")
        except Exception:
            print(f"  {m:12s} not installed")
    print(f"  HLM_ROOT     {RW}")


import scipy.stats as st


def nb_interval(d: np.ndarray, rho: float, alpha: float = 0.05) -> dict:
    """Naive and Nadeau-Bengio intervals for a vector of paired fold differences.

    rho is n_test / n_train, the ratio that sets how much the overlapping
    training sets inflate the variance of the mean difference.
    """
    J = len(d)
    m = float(d.mean())
    s2 = float(d.var(ddof=1))
    se_naive = np.sqrt(s2 / J)
    se_corr = np.sqrt((1.0 / J + rho) * s2)
    tcrit = st.t.ppf(1 - alpha / 2, J - 1)
    out = {"mean": m, "J": J, "se_naive": se_naive, "se_nb": se_corr,
           "se_inflation": se_corr / se_naive}
    for name, se in (("naive", se_naive), ("nb", se_corr)):
        out[f"lo95_{name}"] = m - tcrit * se
        out[f"hi95_{name}"] = m + tcrit * se
        out[f"p_{name}"] = float(2 * st.t.sf(abs(m / se), J - 1))
    # standardized effect size on the paired differences (Cohen's d_z)
    out["cohens_dz"] = m / np.sqrt(s2) if s2 > 0 else np.nan
    return out
