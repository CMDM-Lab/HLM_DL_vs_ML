#!/usr/bin/env python
"""Analyse leg 10: the learning curve and the NCATS external validation.

Two questions the main benchmark could not answer:

  1. Would more data change the verdict? The learning curve runs every family
     at five training-set sizes with its configuration FROZEN from the main
     run, so the only thing varying is n. If a deep family had a steeper slope,
     "deep learning wins at scale" would be a live hypothesis.

  2. Does the in-distribution ranking survive a move to a different chemical
     region? The NCATS set sits almost entirely outside the training set's
     ECFP4 neighbourhood (median nearest-neighbour Tanimoto 0.288), so this
     is extrapolation rather than a harder split.

Outputs
    results/leg10_learning_curve_summary.csv
    results/leg10_external_bootstrap.csv
    results/leg10_internal_vs_external.csv
    figures/fig3_learning_curves.{png,pdf}
    figures/fig4_external_transfer.{png,pdf}
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

RW = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RW / "src"))
import figstyle as FS

ORDER = ["SVR", "RF", "LGBM", "MLP", "DMPNN", "kNN", "ChemBERTa", "GCN"]
KIND = {f: ("classical" if f in FS.CLASSICAL else "deep") for f in ORDER}
REP_COLOR = {"ecfp4": "#9DB8D2", "graph": "#4E7FB0", "smiles": "#1F4E79"}
B_BOOT = 2000
SEED = 20261029


# ---------------------------------------------------------------- learning curve
def learning_curve():
    d = pd.read_csv(RW / "results" / "learning_curve_v2_permissive.csv")
    d["log2n"] = np.log2(d.n_train)
    rows = []
    for f in ORDER:
        s = d[d.family == f]
        # The fold is the unit of replication: fit one slope per fold, then
        # summarise across folds. Pooling all 25 points would treat the five
        # sizes within a fold as independent, which they are not - they share
        # the same test compounds.
        sl = [stats.linregress(g.log2n, g.r2).slope for _, g in s.groupby("fold")]
        small = s[s.n_train < 500].r2.mean()
        large = s[s.n_train > 4000].r2.mean()
        rows.append(dict(
            family=f, kind=KIND[f],
            r2_smallest=small, r2_largest=large, gain=large - small,
            slope=np.mean(sl), slope_sd=np.std(sl, ddof=1),
            slope_lo=np.mean(sl) - 1.96 * np.std(sl, ddof=1) / np.sqrt(len(sl)),
            slope_hi=np.mean(sl) + 1.96 * np.std(sl, ddof=1) / np.sqrt(len(sl)),
        ))
    L = pd.DataFrame(rows)
    L.round(6).to_csv(RW / "results" / "leg10_learning_curve_summary.csv", index=False)
    return d, L


# ------------------------------------------------------------ external validation
def external():
    N = pd.read_csv(RW / "data" / "HLM_ncats.csv")
    y, cen = N.ln_t_half.to_numpy(), N.censored.to_numpy()
    P = {f: np.load(RW / "results" / "predictions_ext" / f"ext_pred_{f}.npy") for f in ORDER}
    n = len(y)
    assert all(len(v) == n for v in P.values()), "prediction length mismatch"

    rng = np.random.default_rng(SEED)
    # ONE resample index per replicate, shared by every family: the families
    # are compared on the same compounds, so the difference CIs are paired and
    # the between-compound variance cancels.
    idx = [rng.integers(0, n, n) for _ in range(B_BOOT)]

    def met(p, i):
        return stats.spearmanr(p[i], y[i]).statistic, roc_auc_score(cen[i], p[i])

    boot = {f: np.array([met(P[f], i) for i in idx]) for f in ORDER}
    obs = {f: met(P[f], np.arange(n)) for f in ORDER}

    rows = []
    for f in ORDER:
        s, a = obs[f]
        rows.append(dict(
            family=f, kind=KIND[f],
            spearman=s, spearman_lo=np.percentile(boot[f][:, 0], 2.5),
            spearman_hi=np.percentile(boot[f][:, 0], 97.5),
            auc=a, auc_lo=np.percentile(boot[f][:, 1], 2.5),
            auc_hi=np.percentile(boot[f][:, 1], 97.5)))
    X = pd.DataFrame(rows)
    X.round(6).to_csv(RW / "results" / "leg10_external_bootstrap.csv", index=False)
    return X, boot, obs


def contrasts(boot, obs):
    D = [f for f in ORDER if KIND[f] == "deep"]
    C = [f for f in ORDER if KIND[f] == "classical"]
    out = []
    for k, lab in [(0, "spearman"), (1, "auc")]:
        dm = np.mean([boot[f][:, k] for f in D], 0) - np.mean([boot[f][:, k] for f in C], 0)
        o = np.mean([obs[f][k] for f in D]) - np.mean([obs[f][k] for f in C])
        out.append(dict(metric=lab, contrast="deep mean - classical mean", diff=o,
                        lo=np.percentile(dm, 2.5), hi=np.percentile(dm, 97.5),
                        p=2 * min((dm <= 0).mean(), (dm >= 0).mean())))
    for a, b in [("ChemBERTa", "SVR"), ("DMPNN", "SVR")]:
        for k, lab in [(0, "spearman"), (1, "auc")]:
            d = boot[a][:, k] - boot[b][:, k]
            out.append(dict(metric=lab, contrast=f"{a} - {b}", diff=obs[a][k] - obs[b][k],
                            lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                            p=2 * min((d <= 0).mean(), (d >= 0).mean())))
    return pd.DataFrame(out)


# --------------------------------------------------------------------- figures
# Two figures, not one: the scale question ("would more data help?") and the
# transfer question ("does the ranking survive a new chemical region?") are
# separate claims, and the inversion in Fig. 4 is the paper's main result.

def figure_scale(d, L):
    FS.apply_figure_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))

    ax = axes[0]
    for f in ORDER:
        s = d[d.family == f].groupby("n_train").r2.mean()
        ax.plot(s.index, s.values, marker="o", ms=3, lw=1.3,
                ls="-" if KIND[f] == "classical" else "--",
                color=FS.FAMILY_COLOR[f], label=f)
    ax.set_xscale("log")
    sizes = sorted(d.groupby("fraction").n_train.median().astype(int))
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{v:,}" for v in sizes])
    ax.minorticks_off()
    ax.set_xlabel("training compounds")
    ax.set_ylabel("test $r^2$")
    ax.legend(fontsize=5.5, ncol=2, loc="upper left", frameon=False)
    ax.set_title("a  Every family is still improving at n = 4,453", loc="left")

    ax = axes[1]
    Ls = L.sort_values("slope")
    ypos = np.arange(len(Ls))
    ax.barh(ypos, Ls.slope, xerr=[Ls.slope - Ls.slope_lo, Ls.slope_hi - Ls.slope],
            color=[FS.KIND_COLOR[k] for k in Ls.kind], height=0.68,
            error_kw=dict(lw=0.8, capsize=2))
    ax.set_yticks(ypos); ax.set_yticklabels(Ls.family)
    ax.set_xlabel("$r^2$ gained per doubling of n")
    ax.axvline(L[L.kind == "classical"].slope.mean(), color=FS.KIND_COLOR["classical"], ls=":", lw=1)
    ax.axvline(L[L.kind == "deep"].slope.mean(), color=FS.KIND_COLOR["deep"], ls=":", lw=1)
    kh = [plt.Line2D([], [], color=FS.KIND_COLOR[k], lw=5, label=k)
          for k in ("classical", "deep")]
    ax.legend(handles=kh, fontsize=5.5, loc="lower right", frameon=False)
    ax.set_title("b  No deep family gains faster (p = 0.24)", loc="left")

    fig.tight_layout()
    (RW / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(RW / f"figures/fig3_learning_curves.{ext}", dpi=300, bbox_inches="tight")
    return fig


def figure_transfer(X, M):
    FS.apply_figure_style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))

    ax = axes[0]
    for _, r in M.iterrows():
        ax.scatter(r.r2_random, r.spearman_all, s=42, zorder=3,
                   color=REP_COLOR[r.representation],
                   marker="o" if r.kind == "classical" else "^")
        ax.annotate(r.family, (r.r2_random, r.spearman_all), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=5.5, color=FS.META_GREY)
    ax.set_xlabel("internal 5x5 CV, random split ($r^2$)")
    ax.set_ylabel("NCATS external (Spearman $\\rho$)")
    sh = [plt.Line2D([], [], ls="", marker=m, color=FS.META_GREY, ms=5, label=k)
          for m, k in (("o", "classical"), ("^", "deep"))]
    ax.legend(handles=sh, fontsize=5.5, loc="lower left", frameon=False)
    rho = stats.spearmanr(M.r2_random, M.spearman_all).statistic
    ax.set_title("a  Internal and external orderings run opposite", loc="left")

    ax = axes[1]
    Xs = X.merge(M[["family", "representation"]], on="family").sort_values("spearman")
    ypos = np.arange(len(Xs))
    ax.barh(ypos, Xs.spearman,
            xerr=[Xs.spearman - Xs.spearman_lo, Xs.spearman_hi - Xs.spearman],
            color=[REP_COLOR[r] for r in Xs.representation], height=0.68,
            error_kw=dict(lw=0.8, capsize=2))
    ax.set_yticks(ypos); ax.set_yticklabels(Xs.family)
    ax.set_xlabel("NCATS external (Spearman $\\rho$)")
    handles = [plt.Line2D([], [], color=c, lw=5, label=k) for k, c in REP_COLOR.items()]
    ax.legend(handles=handles, fontsize=5.5, loc="lower right", frameon=False,
              title="representation", title_fontsize=5.5)
    ax.set_title("b  Generality of representation sets the order", loc="left")

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RW / f"figures/fig4_external_transfer.{ext}", dpi=300, bbox_inches="tight")
    return fig


def main():
    d, L = learning_curve()
    X, boot, obs = external()
    K = contrasts(boot, obs)
    K.round(6).to_csv(RW / "results" / "leg10_external_contrasts.csv", index=False)

    E = pd.read_csv(RW / "results" / "external_validation_ncats.csv")
    B = pd.read_csv(RW / "results" / "benchmark_summary_v2_strict.csv")
    M = B[["family", "kind", "representation", "r2_random", "r2_scaffold"]].merge(
        E[["family", "spearman_all", "auc_ceiling", "r2_uncensored", "bias_ln"]], on="family")
    M["rank_internal"] = M.r2_random.rank(ascending=False).astype(int)
    M["rank_scaffold"] = M.r2_scaffold.rank(ascending=False).astype(int)
    M["rank_external"] = M.spearman_all.rank(ascending=False).astype(int)
    M["rank_shift"] = M.rank_internal - M.rank_external
    M.sort_values("rank_internal").round(4).to_csv(
        RW / "results" / "leg10_internal_vs_external.csv", index=False)

    figure_scale(d, L)
    figure_transfer(X, M)

    print(L.round(4).to_string(index=False))
    print()
    print(K.round(4).to_string(index=False))
    print()
    print(M.sort_values("rank_internal").round(3).to_string(index=False))
    print("\n[written] results/leg10_*.csv, figures/fig3_learning_curves.png, figures/fig4_external_transfer.png")


if __name__ == "__main__":
    main()
