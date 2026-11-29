#!/usr/bin/env python
"""
Step 6a - Chemical space, scaffold diversity and applicability domain.

Answers Reviewer 2 directly:

    "No chemical space analysis is provided: scaffold diversity, physicochemical
     property distributions, and applicability domain are absent. PCA analysis or
     other details would give interesting insights into the dataset."

Needs no benchmark results, so it can be completed independently of the VM run.

Outputs
    results/step6_properties.csv              per-compound physicochemical properties
    results/step6_property_summary.csv        distribution summary for Methods
    results/step6_property_target_corr.csv    Spearman of each property with ln t1/2
    results/step6_scaffold_coverage.csv       cumulative scaffold coverage curve
    results/step6_applicability_domain.csv    per-fold nearest-neighbour similarity
    figures/fig1_dataset_characterisation.png/.pdf

Usage:  python 10_chemical_space.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, QED, rdFingerprintGenerator, rdMolDescriptors
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

RW = Path(os.environ.get("HLM_ROOT", "/Users/wangpeihua/Documents/HLM Claude Science"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import apply_figure_style, META_GREY  # noqa: E402

RDLogger.DisableLog("rdApp.*")

PROPS = {
    "MW": Descriptors.MolWt,
    "cLogP": Crippen.MolLogP,
    "TPSA": rdMolDescriptors.CalcTPSA,
    "HBD": rdMolDescriptors.CalcNumHBD,
    "HBA": rdMolDescriptors.CalcNumHBA,
    "RotB": rdMolDescriptors.CalcNumRotatableBonds,
    "AromaticRings": rdMolDescriptors.CalcNumAromaticRings,
    "FractionCsp3": rdMolDescriptors.CalcFractionCSP3,
    "HeavyAtoms": lambda m: m.GetNumHeavyAtoms(),
    "QED": QED.qed,
}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="",
                    help="dataset variant, e.g. v2_strict; selects features_<tag>.npz "
                         "and cv_splits_<tag>.json and suffixes every output")
    ap.add_argument("--dataset", default=None,
                    help="compound CSV; defaults to data/recurated_v2/HLM_<tag>.csv")
    args = ap.parse_args()
    suf = f"_{args.tag}" if args.tag else ""
    ds = Path(args.dataset) if args.dataset else (
        RW / "data" / "recurated_v2" / f"HLM_{args.tag}.csv" if args.tag
        else RW / "data" / "HLM_clean_1554.csv")

    apply_figure_style()
    df = pd.read_csv(ds)
    mols = [Chem.MolFromSmiles(s) for s in df.canonical_smiles]
    assert all(m is not None for m in mols)

    # ---------------------------------------------------------- properties
    P = pd.DataFrame({k: [fn(m) for m in mols] for k, fn in PROPS.items()})
    P.insert(0, "mol_id", df.mol_id.values)
    P["ln_t_half"] = df.ln_t_half.values
    P["class_3"] = df.class_3.values
    P.to_csv(RW / "results" / f"step6_properties{suf}.csv", index=False)

    summ = P[list(PROPS)].describe(percentiles=[.05, .25, .5, .75, .95]).T
    summ.to_csv(RW / "results" / f"step6_property_summary{suf}.csv")
    print("PHYSICOCHEMICAL PROPERTIES")
    print(summ[["mean", "std", "5%", "50%", "95%"]].round(2).to_string())

    # Lipinski, as a one-line drug-likeness statement for Methods
    ro5 = ((P.MW <= 500) & (P.cLogP <= 5) & (P.HBD <= 5) & (P.HBA <= 10))
    print(f"\ncompounds satisfying all four Lipinski criteria: {ro5.sum()} "
          f"({100*ro5.mean():.1f} %)")

    # ------------------------------------------- property vs target relation
    rows = []
    for k in PROPS:
        rho, p = stats.spearmanr(P[k], P.ln_t_half)
        rows.append({"property": k, "spearman_rho": rho, "p_value": p})
    C = pd.DataFrame(rows)
    # Holm-Bonferroni across the 10 properties. Use the standard routine rather
    # than multiplying by hand: Holm orders by ASCENDING p-value (multipliers
    # m, m-1, ..., 1) and then enforces monotonicity with a running maximum.
    C["p_holm"] = multipletests(C.p_value.to_numpy(), method="holm")[1]
    C = C.sort_values("spearman_rho")
    C.to_csv(RW / "results" / f"step6_property_target_corr{suf}.csv", index=False)
    print("\nSPEARMAN CORRELATION WITH ln t1/2 (Holm-corrected)")
    print(C.round(4).to_string(index=False))

    # ----------------------------------------------------- scaffold coverage
    sc = df.murcko_scaffold.value_counts()
    cov = pd.DataFrame({
        "n_scaffolds": np.arange(1, len(sc) + 1),
        "cumulative_compounds": sc.values.cumsum(),
    })
    cov["cumulative_fraction"] = cov.cumulative_compounds / len(df)
    cov.to_csv(RW / "results" / f"step6_scaffold_coverage{suf}.csv", index=False)
    n_half = int((cov.cumulative_fraction < 0.5).sum() + 1)
    print(f"\nSCAFFOLDS: {len(sc)} distinct, {int((sc==1).sum())} singletons "
          f"({100*(sc==1).mean():.1f} %)")
    print(f"   {n_half} scaffolds ({100*n_half/len(sc):.1f} % of scaffolds) cover half the compounds")
    print(f"   largest scaffold holds {sc.iloc[0]} compounds")

    # --------------------------------------------------------- PCA (201 desc)
    f = np.load(RW / "data" / f"features{suf}.npz")
    X = StandardScaler().fit_transform(f["rdkit2d"])
    pca = PCA(n_components=10, random_state=0).fit(X)
    Z = pca.transform(X)
    ev = pca.explained_variance_ratio_
    print(f"\nPCA of 201 RDKit descriptors: PC1 {100*ev[0]:.1f} %, PC2 {100*ev[1]:.1f} %, "
          f"first 10 PCs {100*ev[:10].sum():.1f} %")

    # ------------------------------------------------- applicability domain
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(m) for m in mols]
    pos = {int(m): i for i, m in enumerate(df.mol_id)}
    splits = json.loads((RW / "data" / f"cv_splits{suf}.json").read_text())["splits"]
    ad = []
    for name, s in splits.items():
        pool = [fps[pos[i]] for i in s["train"] + s["valid"]]
        for i in s["test"]:
            ad.append({"fold": name, "regime": name.split("_")[0], "mol_id": i,
                       "nn_tanimoto": max(DataStructs.BulkTanimotoSimilarity(fps[pos[i]], pool))})
    AD = pd.DataFrame(ad)
    AD.to_csv(RW / "results" / f"step6_applicability_domain{suf}.csv", index=False)
    print("\nAPPLICABILITY DOMAIN - nearest-neighbour Tanimoto from test to training pool")
    for r, g in AD.groupby("regime"):
        print(f"   {r:9s} median {g.nn_tanimoto.median():.3f}   "
              f"mean {g.nn_tanimoto.mean():.3f}   "
              f"below 0.4: {100*(g.nn_tanimoto < 0.4).mean():.1f} %")

    # ================================================================ figure
    # 3 x 2 at 170 mm full-page width. Advanced Science sets no hard figure
    # width, but 170 mm is the widest a figure is typeset at in the Advanced
    # portfolio, and a 2 x 3 layout forced a 10.5 in canvas whose text fell to
    # ~4.6 pt once scaled to the column.
    fig, axes = plt.subplots(3, 2, figsize=(6.69, 7.5))

    # (a) target distribution
    ax = axes[0, 0]
    counts, _, _ = ax.hist(df.ln_t_half, bins=45, color="#5FA8A0",
                           edgecolor="white", linewidth=0.3)
    # headroom so the threshold labels and the floor callout clear the bars
    ax.set_ylim(top=counts.max() * 1.22)
    top = ax.get_ylim()[1]
    # 0.5 h sits to the LEFT of its line, 1 h to the right, so neither covers a bar
    for v, lab, ha in [(np.log(0.5), "0.5 h", "right"), (np.log(1.0), "1 h", "left")]:
        ax.axvline(v, color=META_GREY, lw=0.7, ls="--")
        ax.text(v, top * 0.99, f"{lab} " if ha == "right" else f" {lab}",
                fontsize=6, color=META_GREY, va="top", ha=ha)
    floor = np.log(0.01667)
    n_floor = int((df.t_half_hr == 0.01667).sum())
    ax.annotate(f"assay floor, 1 min\n{n_floor} compounds ({100*n_floor/len(df):.1f} %)",
                xy=(floor + 0.04, counts.max() * 0.07),
                xytext=(floor + 0.25, top * 0.90), fontsize=6,
                color="#8C3A12", va="top",
                arrowprops=dict(arrowstyle="->", lw=0.6, color="#8C3A12"))
    ax.set_xlabel("ln $t_{1/2}$  (h)")
    ax.set_ylabel("compounds")
    pct_floor = 100 * n_floor / len(df)
    ax.set_title(
        f"a  Target is left-truncated at the assay floor ({pct_floor:.1f} %)"
        if pct_floor >= 5 else
        f"a  Only {pct_floor:.1f} % of compounds sit at the assay floor",
        loc="left")

    # (b) property space
    ax = axes[0, 1]
    sct = ax.scatter(P.MW, P.cLogP, c=P.ln_t_half, s=5, cmap="viridis",
                     linewidths=0, alpha=0.8)
    ax.axvline(500, color=META_GREY, lw=0.6, ls=":")
    ax.axhline(5, color=META_GREY, lw=0.6, ls=":")
    ax.text(505, ax.get_ylim()[0] + 0.2, "Lipinski limits", fontsize=6, color=META_GREY)
    ax.set_xlabel("molecular weight")
    ax.set_ylabel("cLogP")
    ax.set_title("b  Drug-like property space", loc="left")
    cb = fig.colorbar(sct, ax=ax, pad=0.02, fraction=0.046)
    cb.set_label("ln $t_{1/2}$", fontsize=6)
    cb.ax.tick_params(labelsize=5)

    # (c) scaffold coverage
    ax = axes[1, 0]
    ax.plot(cov.n_scaffolds, 100 * cov.cumulative_fraction, color="#1B7F76")
    ax.axhline(50, color=META_GREY, lw=0.6, ls="--")
    ax.plot([n_half], [50], "o", ms=4, color="#8C3A12")
    ax.annotate(f"{n_half} scaffolds\ncover 50 %", xy=(n_half, 50), xytext=(n_half + 90, 32),
                fontsize=6, color="#8C3A12",
                arrowprops=dict(arrowstyle="->", lw=0.6, color="#8C3A12"))
    ax.set_xlabel("scaffolds, ranked by size")
    ax.set_ylabel("cumulative compounds (%)")
    ax.set_title(f"c  {len(sc)} scaffolds, {100*(sc==1).mean():.0f} % singletons", loc="left")

    # (d) PCA
    ax = axes[1, 1]
    sct = ax.scatter(Z[:, 0], Z[:, 1], c=df.ln_t_half, s=5, cmap="viridis",
                     linewidths=0, alpha=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(f"PC1  ({100*ev[0]:.0f} %)")
    ax.set_ylabel(f"PC2  ({100*ev[1]:.0f} %)")
    rho_pc2 = stats.spearmanr(Z[:, 1], df.ln_t_half).statistic
    ax.set_title(
        f"d  PC2 tracks stability ($\\rho$ = {rho_pc2:+.2f}), PC1 does not"
        if abs(rho_pc2) >= 0.20 else
        f"d  No component tracks stability ($\\rho$ = {rho_pc2:+.2f})",
        loc="left")

    # (e) applicability domain
    ax = axes[2, 0]
    for reg, col in [("random", "#5FA8A0"), ("scaffold", "#C96A2B")]:
        g = AD[AD.regime == reg].nn_tanimoto
        ax.hist(g, bins=40, histtype="step", lw=1.2, color=col, density=True,
                label=f"{reg}  (median {g.median():.2f})")
    ax.set_xlabel("nearest-neighbour Tanimoto to training pool")
    ax.set_ylabel("density")
    ax.legend(loc="upper left")
    ax.set_title("e  Scaffold split moves test compounds further away", loc="left")

    # (f) property-target correlation
    ax = axes[2, 1]
    Cs = C.reindex(C.spearman_rho.abs().sort_values().index).tail(10)
    cols = ["#8C3A12" if v < 0 else "#1B7F76" for v in Cs.spearman_rho]
    ax.barh(range(len(Cs)), Cs.spearman_rho, color=cols, height=0.65)
    ax.set_yticks(range(len(Cs)))
    ax.set_yticklabels(Cs.property)
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel(r"Spearman $\rho$ with ln $t_{1/2}$")
    max_r2 = 100 * C.spearman_rho.abs().max() ** 2
    ax.set_title(f"f  The strongest correlate explains {max_r2:.1f} % of the variance",
                 loc="left")

    fig.tight_layout(w_pad=1.4, h_pad=1.4)
    for ext in ("png", "pdf"):
        fig.savefig(RW / "figures" / f"fig1_dataset_characterisation{suf}.{ext}")
    print(f"\n[written] figures/fig1_dataset_characterisation.png / .pdf")
    print(f"[written] 5 tables under results/step6_*.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
