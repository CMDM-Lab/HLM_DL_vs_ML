#!/usr/bin/env python3
"""Analyses requested in peer review, all from saved predictions - no refits.

  A  censoring sensitivity: does the external ranking inversion survive when
     the 335 right-censored compounds are dropped?
  B  naive baselines: mean predictor and 1-nearest-neighbour by Tanimoto,
     in domain and on the external set
  C  a deployable applicability-domain threshold: external performance inside
     and outside Tanimoto 0.4 to the training set
  D  multiplicity: Holm and Benjamini-Hochberg adjusted p-values for the 28
     pairwise comparisons of each split regime

Outputs results/review_{censoring,baselines,ad_threshold,multiplicity}.csv
"""
from __future__ import annotations
import pathlib
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

RW = pathlib.Path(__file__).resolve().parents[1]
R = RW / "results"
B_BOOT, SEED = 2000, 20261029          # same protocol as the main external analysis
FAMS = ["SVR", "LGBM", "RF", "MLP", "DMPNN", "kNN", "ChemBERTa", "GCN"]
KIND = {"SVR": "classical", "LGBM": "classical", "RF": "classical", "kNN": "classical",
        "MLP": "deep", "DMPNN": "deep", "ChemBERTa": "deep", "GCN": "deep"}

ext = pd.read_csv(RW / "data" / "HLM_ncats.csv")
obs = ext.ln_t_half.to_numpy()
cens = ext.censored.to_numpy().astype(bool)
nn = ext.nn_tanimoto.to_numpy()
P = {f: np.load(R / "predictions_ext" / f"ext_pred_{f}.npy") for f in FAMS}
assert all(len(v) == len(ext) for v in P.values())

# ---------------------------------------------------------------- A censoring
rng = np.random.default_rng(SEED)
unc = ~cens
idx_all = np.arange(len(ext)); idx_unc = np.where(unc)[0]
boot_all = [rng.choice(idx_all, len(idx_all), replace=True) for _ in range(B_BOOT)]
boot_unc = [rng.choice(idx_unc, len(idx_unc), replace=True) for _ in range(B_BOOT)]

rows = []
for f in FAMS:
    p = P[f]
    r_all = stats.spearmanr(p, obs).statistic
    r_unc = stats.spearmanr(p[unc], obs[unc]).statistic
    b = np.array([stats.spearmanr(p[i], obs[i]).statistic for i in boot_unc])
    rows.append(dict(family=f, kind=KIND[f], n_all=len(ext), n_uncensored=int(unc.sum()),
                     spearman_all=r_all, spearman_uncensored=r_unc,
                     unc_lo95=np.percentile(b, 2.5), unc_hi95=np.percentile(b, 97.5)))
A = pd.DataFrame(rows)
A["rank_all"] = A.spearman_all.rank(ascending=False).astype(int)
A["rank_uncensored"] = A.spearman_uncensored.rank(ascending=False).astype(int)
A.round(4).to_csv(R / "review_censoring.csv", index=False)

def contrast(idxsets, subset):
    d = []
    for i in idxsets:
        dp = np.mean([stats.spearmanr(P[f][i], obs[i]).statistic for f in FAMS if KIND[f] == "deep"])
        cl = np.mean([stats.spearmanr(P[f][i], obs[i]).statistic for f in FAMS if KIND[f] == "classical"])
        d.append(dp - cl)
    d = np.array(d)
    pt = np.mean([stats.spearmanr(P[f][subset], obs[subset]).statistic for f in FAMS if KIND[f] == "deep"]) \
       - np.mean([stats.spearmanr(P[f][subset], obs[subset]).statistic for f in FAMS if KIND[f] == "classical"])
    return pt, np.percentile(d, 2.5), np.percentile(d, 97.5)

c_all = contrast(boot_all, idx_all)
c_unc = contrast(boot_unc, idx_unc)
print("=== A  censoring sensitivity (deep minus classical, external Spearman) ===")
print(f"  all 894 compounds      : {c_all[0]:+.3f}  95% CI [{c_all[1]:+.3f}, {c_all[2]:+.3f}]")
print(f"  559 uncensored only    : {c_unc[0]:+.3f}  95% CI [{c_unc[1]:+.3f}, {c_unc[2]:+.3f}]")
print(f"  rank correlation between the two orderings: "
      f"{stats.spearmanr(A.spearman_all, A.spearman_uncensored).statistic:+.3f}")
print(A[["family", "kind", "spearman_all", "rank_all",
         "spearman_uncensored", "rank_uncensored"]].round(3).to_string(index=False))

# ---------------------------------------------------------------- B baselines
from rdkit import Chem, RDLogger, DataStructs
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog("rdApp.*")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

tr = pd.read_csv(RW / "data" / "recurated_v2" / "HLM_v2_strict.csv")
fp_tr = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in tr.canonical_smiles]
fp_ex = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in ext.canonical_smiles]
y_tr = tr.ln_t_half.to_numpy()

nn_pred, nn_sim = np.empty(len(ext)), np.empty(len(ext))
for i, fx in enumerate(fp_ex):
    s = np.array(DataStructs.BulkTanimotoSimilarity(fx, fp_tr))
    j = int(s.argmax()); nn_pred[i] = y_tr[j]; nn_sim[i] = s[j]
mean_pred = np.full(len(ext), y_tr.mean())

base = []
for name, p in [("train mean", mean_pred), ("1-NN Tanimoto", nn_pred)]:
    ss = 1 - ((obs[unc] - p[unc]) ** 2).sum() / ((obs[unc] - obs[unc].mean()) ** 2).sum()
    base.append(dict(baseline=name,
                     spearman_all=np.nan if name == "train mean" else stats.spearmanr(p, obs).statistic,
                     r2_uncensored=ss,
                     rmse_uncensored=float(np.sqrt(((obs[unc] - p[unc]) ** 2).mean()))))
for f in FAMS:
    p = P[f]
    ss = 1 - ((obs[unc] - p[unc]) ** 2).sum() / ((obs[unc] - obs[unc].mean()) ** 2).sum()
    base.append(dict(baseline=f, spearman_all=stats.spearmanr(p, obs).statistic,
                     r2_uncensored=ss,
                     rmse_uncensored=float(np.sqrt(((obs[unc] - p[unc]) ** 2).mean()))))
B = pd.DataFrame(base)
B.round(4).to_csv(R / "review_baselines.csv", index=False)
print("\n=== B  naive baselines on the external set ===")
print(B.round(3).to_string(index=False))

# ---------------------------------------------------------------- C AD threshold
TH = 0.4
ins, outs = nn >= TH, nn < TH
rows = []
for f in FAMS:
    p = P[f]
    rows.append(dict(family=f, kind=KIND[f],
                     n_in=int(ins.sum()), n_out=int(outs.sum()),
                     spearman_in=stats.spearmanr(p[ins], obs[ins]).statistic,
                     spearman_out=stats.spearmanr(p[outs], obs[outs]).statistic,
                     mae_in=float(np.abs(p[ins & unc] - obs[ins & unc]).mean()),
                     mae_out=float(np.abs(p[outs & unc] - obs[outs & unc]).mean())))
C = pd.DataFrame(rows)
C.round(4).to_csv(R / "review_ad_threshold.csv", index=False)
print(f"\n=== C  applicability domain at Tanimoto {TH} ===")
print(f"  inside {ins.sum()} compounds, outside {outs.sum()} "
      f"({100*outs.mean():.1f}% of the external set)")
print(C[["family", "kind", "spearman_in", "spearman_out", "mae_in", "mae_out"]]
      .round(3).to_string(index=False))

# ---------------------------------------------------------------- D multiplicity
FULL = pd.read_csv(R / "full-v2-strict.csv")
rows = []
for regime in ("random", "scaffold"):
    W = FULL[FULL.regime == regime].pivot_table(index="fold", columns="family", values="r2")
    for i, a in enumerate(FAMS):
        for b in FAMS[i + 1:]:
            d = (W[a] - W[b]).dropna()
            t = stats.ttest_1samp(d, 0)
            rows.append(dict(regime=regime, a=a, b=b, diff=d.mean(),
                             p_raw=t.pvalue, n=len(d)))
D = pd.DataFrame(rows)
for regime in ("random", "scaffold"):
    m = D.regime == regime
    D.loc[m, "p_holm"] = multipletests(D.loc[m, "p_raw"], method="holm")[1]
    D.loc[m, "p_bh"] = multipletests(D.loc[m, "p_raw"], method="fdr_bh")[1]
D.to_csv(R / "review_multiplicity.csv", index=False)
print("\n=== D  multiplicity, 28 pairwise comparisons per regime ===")
for regime in ("random", "scaffold"):
    m = D[D.regime == regime]
    print(f"  {regime:9s} significant at 0.05: raw {int((m.p_raw<.05).sum())}/28, "
          f"Holm {int((m.p_holm<.05).sum())}/28, BH {int((m.p_bh<.05).sum())}/28")
hl = D[(D.regime == "random") & (D.p_raw < .05) & (D.p_holm >= .05)]
print(f"  comparisons that lose significance under Holm (random): {len(hl)}"
      + ("" if hl.empty else "\n" + hl[["a", "b", "diff", "p_raw", "p_holm"]].round(4).to_string(index=False)))
print("\n[written] results/review_{censoring,baselines,ad_threshold,multiplicity}.csv")
