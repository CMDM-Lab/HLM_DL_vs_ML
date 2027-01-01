#!/usr/bin/env python
"""Revision analysis 3 - external metrics and classical-plus-deep ensembles.

Answers Reviewer 1 comments 4 and 8.

Comment 4 asked that ranking ability and numerical accuracy be separated
explicitly, with Kendall's tau, MAE, RMSE and a calibration analysis. Comment 8
asked whether combining classical models with deep representations could help.

Both are answered from the stored predictions, so no model is refitted. The
calibration slope is the ordinary-least-squares regression of OBSERVED on
PREDICTED over the uncensored external compounds: a slope of 1 means
predictions are on the right scale, and a slope below 1 means they are
compressed toward the training mean.

Ensembles are unweighted. In domain, where every prediction is on the ln-hour
scale, members are averaged directly. On the external set 37.5% of the
observations are right-censored, which makes the ln scale unusable for a mean,
so members are combined by averaging their within-set ranks; rank averaging
has no ln-hour scale of its own, and the scale-dependent columns are therefore
left empty for ensembles.

Outputs
    results/revision/revision_external_metrics_and_ensembles.csv
    results/revision/revision_ensembles_internal.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revision_common import (CLASSICAL, DEEP, FAMILIES, banner, dataset,
                             external, external_predictions, fold_prediction,
                             out_dir, provenance, splits)

SCALE_COLS = ["mae_uncensored", "rmse_uncensored", "r2_uncensored",
              "calibration_slope", "calibration_intercept", "bias_ln"]


def ext_metrics(y: np.ndarray, p: np.ndarray, uncensored: np.ndarray) -> dict:
    r = {"spearman_all": float(st.spearmanr(y, p).statistic),
         "kendall_all": float(st.kendalltau(y, p, variant="b").statistic),
         "auc_ceiling": float(roc_auc_score((~uncensored).astype(int), p))}
    yu, pu = y[uncensored], p[uncensored]
    r["spearman_uncensored"] = float(st.spearmanr(yu, pu).statistic)
    r["kendall_uncensored"] = float(st.kendalltau(yu, pu, variant="b").statistic)
    r["mae_uncensored"] = float(np.mean(np.abs(yu - pu)))
    r["rmse_uncensored"] = float(np.sqrt(np.mean((yu - pu) ** 2)))
    r["r2_uncensored"] = float(1 - np.sum((yu - pu) ** 2) / np.sum((yu - yu.mean()) ** 2))
    slope, intercept = np.polyfit(pu, yu, 1)
    r["calibration_slope"] = float(slope)
    r["calibration_intercept"] = float(intercept)
    r["bias_ln"] = float(np.mean(pu - yu))      # positive = over-predicts stability
    return r


def main() -> int:
    banner("REVISION 3 - external metrics, calibration and ensembles")
    provenance()

    nc = external()
    y = nc["ln_t_half"].to_numpy()
    unc = ~nc["censored"].to_numpy().astype(bool)
    print(f"\nexternal set: {len(nc)} compounds, "
          f"{int((~unc).sum())} right-censored ({100*(~unc).mean():.1f}%)")

    P = dict(external_predictions())
    rank = st.rankdata
    P["ENS-all"] = np.mean([rank(P[f]) for f in FAMILIES], axis=0)
    P["ENS-classical"] = np.mean([rank(P[f]) for f in CLASSICAL], axis=0)
    P["ENS-deep"] = np.mean([rank(P[f]) for f in DEEP], axis=0)
    P["ENS-SVR+ChemBERTa"] = np.mean([rank(P["SVR"]), rank(P["ChemBERTa"])], axis=0)

    EXT = pd.DataFrame({k: ext_metrics(y, v, unc) for k, v in P.items()}).T
    EXT.index.name = "model"
    # a rank average has no ln-hour scale, so these columns do not apply to it
    EXT.loc[[k for k in EXT.index if k.startswith("ENS")], SCALE_COLS] = np.nan
    print("\n--- external (894 NCATS compounds) ---")
    print(EXT.sort_values("spearman_all", ascending=False).round(3).to_string())

    # ---- in domain --------------------------------------------------------
    dat = dataset()
    sp = splits()
    yi = dat["ln_t_half"].to_numpy()
    members = {"ENS-all": FAMILIES, "ENS-classical": CLASSICAL, "ENS-deep": DEEP,
               "ENS-SVR+ChemBERTa": ["SVR", "ChemBERTa"],
               "SVR (best single family)": ["SVR"]}
    rows = []
    for rep in range(5):
        for f in range(5):
            key = f"random_r{rep}_f{f}"
            te = np.asarray(sp[key]["test"], dtype=int)
            yt = yi[te]
            preds = {fam: fold_prediction(fam, key) for fam in FAMILIES}
            for name, mem in members.items():
                pe = np.mean([preds[m] for m in mem], axis=0)
                rows.append({"model": name, "fold": key,
                             "r2": 1 - np.sum((yt - pe) ** 2) / np.sum((yt - yt.mean()) ** 2),
                             "spearman": st.spearmanr(yt, pe).statistic})
    EN = (pd.DataFrame(rows).groupby("model")
          .agg(r2=("r2", "mean"), r2_sd=("r2", "std"),
               spearman=("spearman", "mean"), n_folds=("r2", "size")))
    print("\n--- in domain, mean over the 25 random-split folds ---")
    print(EN.sort_values("r2", ascending=False).round(4).to_string())

    o = out_dir()
    EXT.reset_index().to_csv(o / "revision_external_metrics_and_ensembles.csv", index=False)
    EN.reset_index().to_csv(o / "revision_ensembles_internal.csv", index=False)
    print(f"\n[written] {o / 'revision_external_metrics_and_ensembles.csv'}")
    print(f"[written] {o / 'revision_ensembles_internal.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
