#!/usr/bin/env python
"""Figure 2: the in-domain benchmark.

Originally produced interactively, which left the paper's main in-domain figure
without a script a reader could run. Everything here is read from the saved
result files, so the figure is now reproducible from the repository alone.

    a  accuracy by family and split regime, against the measurement ceiling
    b  configurations the equal budget bought, against accuracy
    c  residual agreement between families
    d  error against the target
    e  the tuning-budget curve: test r2 against the per-fold search budget

    python src/20_figure2_benchmark.py -> figures/fig2_benchmark_results.{png,pdf}
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

RW = Path(__file__).resolve().parents[1]
R = RW / "results"
sys.path.insert(0, str(RW / "src"))
import figstyle as FS

RANDOM_C, SCAFFOLD_C = "#1B7F76", "#C96A2B"


def main() -> int:
    B = pd.read_csv(R / "benchmark_summary_v2_strict.csv").set_index("family")
    FULL = pd.read_csv(R / "full-v2-strict.csv")
    COR = pd.read_csv(R / "benchmark_residual_correlation_v2_strict.csv", index_col=0)
    PCE = pd.read_csv(R / "benchmark_per_compound_error_v2_strict.csv")
    # the headline ceiling, i.e. the one whose inclusion rule matches the
    # curated data; step6_ceiling_v2_strict.csv holds the unfiltered estimate
    CEIL = pd.read_csv(R / "step6_ceiling_v2_strict_ci.csv").iloc[0]
    CURVE = pd.read_csv(R / "budget10x_curve_summary.csv")
    PAIR = pd.read_csv(R / "budget10x_paired.csv")
    ORDER = list(B.sort_values("r2_random", ascending=False).index)

    FS.apply_figure_style()
    # 183 mm wide, typeset at the journal 170 mm full-page width, so text
    # sits at about 7.4 pt; panel e spans the bottom row
    fig = plt.figure(figsize=(7.2, 7.6))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.85])
    axes = np.empty((2, 2), dtype=object)
    for i in range(2):
        for j in range(2):
            axes[i, j] = fig.add_subplot(gs[i, j])

    # ---- a  accuracy against the ceiling ------------------------------------
    ax = axes[0, 0]
    x = np.arange(len(ORDER))
    for regime, colour, marker, off in [("random", RANDOM_C, "o", -0.12),
                                        ("scaffold", SCAFFOLD_C, "s", 0.12)]:
        w = FULL[FULL.regime == regime].pivot_table(index="fold", columns="family", values="r2")
        m = np.array([w[f].mean() for f in ORDER])
        # 95% CI of the mean over the 25 folds, not the between-fold sd
        e = np.array([w[f].std(ddof=1) / np.sqrt(len(w)) * stats.t.ppf(0.975, len(w) - 1)
                      for f in ORDER])
        ax.errorbar(x + off, m, yerr=e, ls="", marker=marker, ms=4, color=colour,
                    capsize=2, lw=0.9, label=regime)
    ax.axhline(CEIL.ceiling_r2, ls="--", lw=1, color=FS.META_GREY)
    # axes-fraction coordinates: a data-coordinate annotation on the ceiling
    # line sits at the top of the data range and was clipped by the axes box
    # headroom above the ceiling line so the label is not struck through by it
    ax.set_ylim(top=CEIL.ceiling_r2 + 0.06)
    ax.text(0.99, 0.985, f"measurement ceiling {CEIL.ceiling_r2:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.5,
            color=FS.META_GREY)
    ax.set_xticks(x)
    ax.set_xticklabels(ORDER, rotation=45, ha="right")
    ax.set_ylabel("test $r^2$")
    ax.legend(fontsize=5.5, frameon=False, loc="lower left")
    pct = 100 * B.r2_random.max() / CEIL.ceiling_r2
    ax.set_title(f"a  Best family reaches {pct:.0f}% of the measurement ceiling",
                 loc="left")

    # ---- b  did the search budget buy accuracy? -----------------------------
    ax = axes[0, 1]
    for f in ORDER:
        ax.scatter(B.loc[f, "trials_mean"], B.loc[f, "r2_random"], s=38, zorder=3,
                   color=FS.FAMILY_COLOR[f],
                   marker="o" if B.loc[f, "kind"] == "classical" else "^")
        ax.annotate(f, (B.loc[f, "trials_mean"], B.loc[f, "r2_random"]),
                    textcoords="offset points", xytext=(0, 7), ha="center",
                    fontsize=5.5, color=FS.META_GREY)
    ax.set_xscale("log")
    ax.set_xlabel("configurations tried in 120 s")
    ax.set_ylabel("test $r^2$ (random split)")
    rho = stats.spearmanr(B.trials_mean, B.r2_random)
    ax.set_title(f"b  Search size does not explain the ranking "
                 f"($\\rho$ = {rho.statistic:+.2f}, p = {rho.pvalue:.2f}, n = {len(B)})", loc="left")

    # ---- c  do the families make the same mistakes? -------------------------
    ax = axes[1, 0]
    M = COR.reindex(index=ORDER, columns=ORDER).values
    im = ax.imshow(M, cmap="YlGnBu", vmin=0.8, vmax=1.0)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(ORDER, rotation=45, ha="right")
    ax.set_yticks(range(len(ORDER)))
    ax.set_yticklabels(ORDER)
    for i in range(len(ORDER)):
        for j in range(len(ORDER)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=4.6,
                    color="white" if M[i, j] > 0.93 else "black")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("correlation of residuals", fontsize=6)
    cb.ax.tick_params(labelsize=5.5)
    off = M[np.triu_indices_from(M, 1)]
    ax.set_title("c  All families err on the same compounds", loc="left")
    ax_c, cb_c = ax, cb

    # ---- d  where in the target range does it fail? -------------------------
    ax = axes[1, 1]
    dec = PCE.groupby(pd.qcut(PCE.ln_t_half, 10), observed=True).agg(
        err=("mean_abs_err", "mean"), med=("ln_t_half", "median"))
    ax.plot(dec.med, dec.err, marker="o", ms=4, lw=1.4, color=FS.KIND_COLOR["classical"])
    for v, lab in [(np.log(0.5), "0.5 h"), (np.log(1.0), "1 h")]:
        ax.axvline(v, ls=":", lw=0.9, color=FS.META_GREY)
        ax.annotate(lab, (v, ax.get_ylim()[1]), xytext=(2, -6),
                    textcoords="offset points", fontsize=5.5, color=FS.META_GREY)
    ax.set_xlabel("median $\\ln\\,t_{1/2}$ of decile")
    ax.set_ylabel("mean |error| (ln units)")
    ratio = max(dec.err.iloc[0], dec.err.iloc[-1]) / dec.err.min()
    ax.set_title(f"d  Error doubles at both tails ({ratio:.1f}x)", loc="left")

    # ---- e  the tuning-budget curve -----------------------------------------
    ax = fig.add_subplot(gs[2, :])
    for f in ORDER:
        g = CURVE[CURVE.family == f].sort_values("budget_s")
        ax.plot(g.budget_s, g.r2, color=FS.FAMILY_COLOR[f], lw=1.1,
                ls="-" if f in FS.CLASSICAL else "--", marker="o", ms=2.4)
        ax.annotate(f, (g.budget_s.iloc[-1], g.r2.iloc[-1]),
                    textcoords="offset points", xytext=(4, 0), va="center",
                    fontsize=5.5, color=FS.FAMILY_COLOR[f])
    ax.axvline(120, color=FS.META_GREY, lw=0.7, ls=":")
    ax.text(124, ax.get_ylim()[0] + 0.004, "budget used in a-d",
            fontsize=5.5, color=FS.META_GREY)
    ax.set_xscale("log")
    ax.set_xticks([120, 240, 480, 1200])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.get_xaxis().set_minor_formatter(plt.NullFormatter())
    ax.set_xlim(108, 1750)
    ax.set_xlabel("tuning budget per family per fold (s)")
    ax.set_ylabel("test $r^2$ (random split)")
    gain = PAIR.groupby("kind").d_r2.mean()
    ax.set_title(
        f"e  A ten-fold tuning budget does not change the ranking "
        f"(deep {gain['deep']:+.3f}, classical {gain['classical']:+.3f} $r^2$)",
        loc="left")

    fig.tight_layout()

    # Panel c holds an equal-aspect heatmap.  Matplotlib fits the square image
    # inside the grid cell and, by default, centres the leftover width, which
    # pushed the panel, its y axis and its "c" label well to the right of a
    # and e.  Anchor it west, move its box onto panel a's left edge, and then
    # park the colorbar beside the image rather than at the old cell edge.
    fig.canvas.draw()
    ax_c.set_anchor("W")

    # The common left edge has to clear panel c's family-name tick labels,
    # which are wider than panel a's numbers.  Aligning on panel a's edge
    # alone would push those labels off the canvas, and the tight bounding
    # box at save time would then widen the whole figure and shrink its type.
    rend = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    drawn = ax_c.get_position()
    tight = inv.transform_bbox(ax_c.get_tightbbox(rend))
    x0 = max(axes[0, 0].get_position().x0, (drawn.x0 - tight.x0) + 0.004)
    for a in (axes[0, 0], ax_c, ax):
        b = a.get_position()
        a.set_position([x0, b.y0, b.x1 - x0, b.height])

    fig.canvas.draw()
    img = ax_c.get_position()           # after the aspect is applied
    cb_c.ax.set_position([img.x1 + 0.012, img.y0, 0.013, img.height])
    print("   panel left edges  " + "  ".join(
        f"{lab} {a.get_position().x0:.4f}"
        for lab, a in (("a", axes[0, 0]), ("c", ax_c), ("e", ax))))

    (RW / "figures").mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(RW / f"figures/fig2_benchmark_results.{ext}", dpi=300,
                    bbox_inches="tight")
    print(f"[written] figures/fig2_benchmark_results.png and .pdf")
    print(f"   ceiling {CEIL.ceiling_r2:.3f} | best {B.r2_random.max():.3f} "
          f"({pct:.0f}%) | mean residual r {off.mean():.3f} | tail ratio {ratio:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
