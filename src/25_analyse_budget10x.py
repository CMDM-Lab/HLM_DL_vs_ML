#!/usr/bin/env python3
"""Analyse the 10x tuning-budget robustness run (RUN_ID=budget10x-v2-strict).

Compares the 1,200 s tuning budget against the 120 s budget used for the main
benchmark, fold-paired, and reconstructs the budget-response curve from the
ten marks (120, 240, ..., 1200 s) recorded inside each 1,200 s search.

Inputs  : results/full-v2-strict.csv              (main benchmark, 120 s)
          results/budget10x/budget10x-v2-strict.csv
          results/budget10x/curve_budget10x-v2-strict.csv
Outputs : results/budget10x_consistency.csv
          results/budget10x_paired.csv
          results/budget10x_curve_summary.csv
"""
from __future__ import annotations
import pathlib
import numpy as np
import pandas as pd

RW = pathlib.Path(__file__).resolve().parents[1]
RES = RW / "results"
B10 = RES / "budget10x"

FAM_ORDER = ["SVR", "LGBM", "RF", "MLP", "DMPNN", "kNN", "ChemBERTa", "GCN"]
KIND = {"SVR": "classical", "LGBM": "classical", "RF": "classical", "kNN": "classical",
        "MLP": "deep", "DMPNN": "deep", "ChemBERTa": "deep", "GCN": "deep"}

main = pd.read_csv(RES / "full-v2-strict.csv")
b10 = pd.read_csv(B10 / "budget10x-v2-strict.csv")
curve = pd.read_csv(B10 / "curve_budget10x-v2-strict.csv")

done = sorted(b10["fold"].unique())
main120 = main[(main["regime"] == "random") & (main["fold"].isin(done))].copy()

# ---------------------------------------------------------------- 1. consistency
# the t=120 mark of the 1,200 s search must reproduce the independent 120 s run
c120 = curve[curve["budget_s"] == 120][["family", "fold", "r2", "n_trials_by_then"]]
c120 = c120.rename(columns={"r2": "r2_curve120", "n_trials_by_then": "trials_curve120"})
m = main120[["family", "fold", "r2", "n_trials"]].rename(
    columns={"r2": "r2_main120", "n_trials": "trials_main120"})
cons = c120.merge(m, on=["family", "fold"], how="inner")
cons["delta_r2"] = cons["r2_curve120"] - cons["r2_main120"]
cons["delta_trials"] = cons["trials_curve120"] - cons["trials_main120"]
cons = cons.sort_values(["family", "fold"])
cons.round(6).to_csv(RES / "budget10x_consistency.csv", index=False)

print("=== 1. does t=120 s inside the 1,200 s search reproduce the main run? ===")
print(f"pairs compared        : {len(cons)}")
print(f"exact matches (dr2=0) : {(cons['delta_r2'].abs() < 1e-9).sum()}")
print(f"max |delta r2|        : {cons['delta_r2'].abs().max():.6f}")
by = cons.groupby("family")["delta_r2"].agg(["mean", lambda s: s.abs().max()])
by.columns = ["mean_dr2", "max_abs_dr2"]
print(by.reindex(FAM_ORDER).round(6).to_string())

# ---------------------------------------------------------------- 2. paired 120 vs 1200
p = b10[["family", "fold", "r2", "n_trials", "best_valid_rmse", "total_s"]].rename(
    columns={"r2": "r2_1200", "n_trials": "trials_1200",
             "best_valid_rmse": "vrmse_1200", "total_s": "total_s_1200"})
p = p.merge(main120[["family", "fold", "r2", "n_trials", "best_valid_rmse"]].rename(
    columns={"r2": "r2_120", "n_trials": "trials_120", "best_valid_rmse": "vrmse_120"}),
    on=["family", "fold"], how="inner")
p["d_r2"] = p["r2_1200"] - p["r2_120"]
p["d_vrmse"] = p["vrmse_1200"] - p["vrmse_120"]
p["trial_ratio"] = p["trials_1200"] / p["trials_120"]
p["kind"] = p["family"].map(KIND)
p.round(6).to_csv(RES / "budget10x_paired.csv", index=False)

print(f"\n=== 2. paired 120 s -> 1,200 s, {len(done)} folds ({', '.join(done)}) ===")
agg = p.groupby("family").agg(
    kind=("kind", "first"),
    r2_120=("r2_120", "mean"), r2_1200=("r2_1200", "mean"),
    d_r2=("d_r2", "mean"), d_r2_sd=("d_r2", "std"),
    trials_120=("trials_120", "mean"), trials_1200=("trials_1200", "mean"),
    trial_ratio=("trial_ratio", "mean"),
    d_vrmse=("d_vrmse", "mean"),
).reindex(FAM_ORDER)
agg["rank_120"] = agg["r2_120"].rank(ascending=False).astype(int)
agg["rank_1200"] = agg["r2_1200"].rank(ascending=False).astype(int)
print(agg.round(4).to_string())

print(f"\nmean d_r2 over all {len(p)} pairs : {p['d_r2'].mean():+.4f} "
      f"(sd {p['d_r2'].std():.4f})")
print(f"pairs that improved              : {(p['d_r2'] > 0).sum()}/{len(p)}")
print(f"validation RMSE never worsened   : {(p['d_vrmse'] <= 1e-9).all()}")
cl = p[p['kind'] == 'classical'].groupby('fold')['d_r2'].mean()
dp = p[p['kind'] == 'deep'].groupby('fold')['d_r2'].mean()
print(f"mean gain classical / deep       : {cl.mean():+.4f} / {dp.mean():+.4f}")
rho = agg["r2_120"].corr(agg["r2_1200"], method="spearman")
print(f"family ranking 120 vs 1,200 Spearman rho : {rho:+.3f}")

# ---------------------------------------------------------------- 3. curve shape
cs = curve.groupby(["family", "budget_s"]).agg(
    r2=("r2", "mean"), n_trials=("n_trials_by_then", "mean")).reset_index()
cs["kind"] = cs["family"].map(KIND)
cs.round(6).to_csv(RES / "budget10x_curve_summary.csv", index=False)

print(f"\n=== 3. mean test r2 across {len(done)} folds at each tuning-budget mark ===")
piv = cs.pivot(index="family", columns="budget_s", values="r2").reindex(FAM_ORDER)
print(piv.round(4).to_string())
print("\nwinner at each mark:", {int(b): piv[b].idxmax() for b in piv.columns})
print("\nmean trials at each mark:")
print(cs.pivot(index="family", columns="budget_s",
               values="n_trials").reindex(FAM_ORDER).round(0).astype(int).to_string())

# does any family's best mark beat its 120 s value by more than fold-level noise?
print("\n=== 4. best mark per family vs its 120 s value ===")
for f in FAM_ORDER:
    row = piv.loc[f]
    bm = int(row.idxmax())
    print(f"  {f:10s} best at {bm:5d} s  r2 {row.max():.4f}  "
          f"vs 120 s {row[120]:.4f}  (+{row.max()-row[120]:.4f})")

# ---------------------------------------------------------------- 5. contrasts
from scipy import stats

print("\n=== 5. classical-minus-deep gap, paired by fold ===")
g = p.pivot_table(index="fold", columns="kind", values=["r2_120", "r2_1200"], aggfunc="mean")
gap120 = g[("r2_120", "classical")] - g[("r2_120", "deep")]
gap1200 = g[("r2_1200", "classical")] - g[("r2_1200", "deep")]
for f in gap120.index:
    print(f"  {f}  gap@120 {gap120[f]:+.4f}  gap@1200 {gap1200[f]:+.4f}  "
          f"change {gap1200[f]-gap120[f]:+.4f}")
tt = stats.ttest_rel(gap1200, gap120)
print(f"  mean gap {gap120.mean():+.4f} -> {gap1200.mean():+.4f}  "
      f"change {(gap1200-gap120).mean():+.4f}  "
      f"paired t={tt.statistic:.2f} p={tt.pvalue:.4f} (n={len(gap120)} folds)")

# log-linear extrapolation of the narrowing gap to parity
slope = (gap1200.mean() - gap120.mean())            # per decade of budget
if slope < 0:
    decades = gap1200.mean() / (-slope)
    print(f"  log-linear extrapolation to zero gap: {decades:.2f} further decades "
          f"= {1200*10**decades:.3g} s per fit ({1200*10**decades/86400:.1f} days)")

print("\n=== 6. SVR minus the best deep family, per fold ===")
for f in sorted(p["fold"].unique()):
    s = p[p["fold"] == f]
    svr = s[s["family"] == "SVR"].iloc[0]
    print(f"  {f}  @120 {svr['r2_120']-s[s.kind=='deep']['r2_120'].max():+.4f}   "
          f"@1200 {svr['r2_1200']-s[s.kind=='deep']['r2_1200'].max():+.4f}")

print("\n=== 7. mean gain, bootstrap over the family x fold pairs ===")
rng = np.random.default_rng(20261105)
def boot(v, n=10000):
    b = [rng.choice(v, len(v), replace=True).mean() for _ in range(n)]
    return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
for lab, v in [("all", p["d_r2"].values),
               ("classical", p[p.kind == "classical"]["d_r2"].values),
               ("deep", p[p.kind == "deep"]["d_r2"].values)]:
    mu, lo, hi = boot(v)
    print(f"  {lab:9s} {mu:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  n={len(v)}")

print("\n=== 8. validation RMSE vs test r2 along each curve ===")
seg_dn = seg_tot = nonmono = 0
for (fam, fold), g2 in curve.groupby(["family", "fold"]):
    g2 = g2.sort_values("budget_s")
    assert (np.diff(g2["valid_rmse"].values) <= 1e-9).all(), (fam, fold)
    dr = np.diff(g2["r2"].values)
    seg_dn += int((dr < -1e-9).sum()); seg_tot += len(dr)
    nonmono += int((dr < -1e-9).any())
ncurves = curve.groupby(["family", "fold"]).ngroups
print(f"  validation RMSE monotone non-increasing in all {ncurves} curves : True")
print(f"  test r2 segments that went DOWN : {seg_dn}/{seg_tot} ({100*seg_dn/seg_tot:.0f}%)")
print(f"  curves with at least one drop   : {nonmono}/{ncurves}")

print("\n=== 9. what the extra compute cost ===")
print(f"  120 s  runs: {main120['total_s'].sum()/3600:.2f} h for {len(main120)} fits")
print(f"  1200 s runs: {b10['total_s'].sum()/3600:.2f} h for {len(b10)} fits "
      f"({b10['total_s'].sum()/main120['total_s'].sum():.1f}x)")
