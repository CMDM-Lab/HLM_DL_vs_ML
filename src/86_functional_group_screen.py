#!/usr/bin/env python
"""Revision analysis - is there a FUNCTIONAL-GROUP explanation for the
consensus-hard compounds?

Reviewer 1 comment 5 asked us to distinguish four candidate causes of the
correlated residuals. src/74 answered the chemotype part with a MACCS-key
screen and found nothing. MACCS is a generic key set: many of its 166 keys
are compositional ("at least 3 N", ring counts) rather than the named
functional groups a medicinal chemist reasons with. This script repeats the
screen with RDKit's named fragment vocabulary (85 fr_* descriptors) and then
asks whether anything it finds survives three things the first screen never
had to face:

1. MULTIPLICITY ACROSS VOCABULARIES. This is the second vocabulary tried
   after the first came back null. The honest denominator is both screens
   together, not the 59 tests of this one.

2. SCAFFOLD DEPENDENCE. Congeneric analogues are not independent draws, so
   the screen is repeated with one vote per Bemis-Murcko scaffold.

3. CONFOUNDING WITH THE DRIVERS ALREADY ESTABLISHED. The submitted
   manuscript showed consensus-hard compounds sit at the extremes of the
   target range and far from the training data. Hardness against target
   decile is sharply U-shaped (28% in decile 1, 1% in decile 5, 28% in
   decile 10), so a linear |target - median| term cannot absorb it. The
   adjustment therefore uses decile fixed effects and a
   Cochran-Mantel-Haenszel estimate stratified by target decile.

A null is only evidence if the screen had power to find something, so the
smallest detectable odds ratio is simulated for a range of group sizes.

Outputs
    results/revision/revision_functional_groups.csv
    results/revision/revision_fg_confounding.csv
    results/revision/revision_fg_power.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import statsmodels.api as sm
from rdkit import Chem, RDLogger
from rdkit.Chem import Fragments, MACCSkeys

RW = Path(os.environ.get("HLM_ROOT", Path(__file__).resolve().parents[1]))
RDLogger.DisableLog("rdApp.*")

MIN_N = 25        # a group must appear in at least this many compounds (as in src/74)
HITS = ("fr_Imine", "fr_sulfide", "fr_alkyl_halide")


def bh(p):
    """Benjamini-Hochberg adjusted p-values, input order preserved."""
    p = np.asarray(p, dtype=float)
    o = np.argsort(p)
    adj = np.minimum.accumulate(
        (p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1].clip(0, 1)
    out = np.empty_like(adj)
    out[o] = adj
    return out


def screen(flags, hard, ok, names):
    """Fisher's exact test for every column of `flags` present >= MIN_N times."""
    rows = []
    for j, name in enumerate(names):
        col = flags[:, j] & ok
        n = int(col.sum())
        if n < MIN_N:
            continue
        a = int((col & hard).sum())
        b = int((col & ~hard).sum())
        c = int((~flags[:, j] & ok & hard).sum())
        d = int((~flags[:, j] & ok & ~hard).sum())
        orr, p = st.fisher_exact([[a, b], [c, d]])
        rows.append({"group": name, "n_present": n, "n_hard_with_group": a,
                     "pct_hard_with_group": 100 * a / n,
                     "odds_ratio": orr, "p_fisher": p})
    return pd.DataFrame(rows)


# Subclasses of the three nominal hits. A named group is only a chemical
# explanation if the SMARTS behind it picks out one chemistry. fr_alkyl_halide
# does not: 69% of its matches are CF3, which is metabolically stable, while
# the dealkylation-prone sp3 C-Cl/Br/I it is meant to evoke appear 8 times.
# Pooling the two is what made it significant, and the pooling has no chemical
# rationale, so the subclasses are tested separately.
SUBCLASSES = {
    "fr_alkyl_halide": {
        "CF3 (any)": "[CX4](F)(F)F",
        "CF3 on aromatic ring": "c[CX4](F)(F)F",
        "other sp3 C-F": "[CX4;!$([CX4](F)(F)F)][FX1]",
        "sp3 C-Cl/Br/I": "[CX4][Cl,Br,I]",
    },
    "fr_sulfide": {
        "acyclic C-S-C": "[SX2;!R]([#6])[#6]",
        "S in a ring": "[SX2;R]",
        "methylthio S-CH3": "[CH3][SX2][#6]",
        "thiophene (aromatic S)": "s1cccc1",
    },
    "fr_Imine": {
        "amidine": "[NX3][CX3]=[NX2]",
        "guanidine": "[NX3][CX3](=[NX2])[NX3]",
        "true C=N (no N on sp2 C)": "[CX3;!$(C[NX3])]=[NX2]",
    },
}


def cmh(group_mask, hard_mask, decile):
    """Cochran-Mantel-Haenszel odds ratio stratified by target decile."""
    tabs = np.array([[[int((group_mask & hard_mask & (decile == k)).sum()),
                       int((group_mask & ~hard_mask & (decile == k)).sum())],
                      [int((~group_mask & hard_mask & (decile == k)).sum()),
                       int((~group_mask & ~hard_mask & (decile == k)).sum())]]
                     for k in range(10)]).T
    s = sm.stats.StratifiedTable(tabs)
    lo, hi = s.oddsratio_pooled_confint()
    return s.oddsratio_pooled, lo, hi, s.test_null_odds().pvalue


def subclass_check(mols, frag, FR, hard, ok, t, tq, hd, scaf):
    """Split each hit into its chemical subclasses and test each separately."""
    rows = []
    for parent, pats in SUBCLASSES.items():
        par = frag[:, FR.index(parent)] & ok
        for nm, sma in pats.items():
            q = Chem.MolFromSmarts(sma)
            mk = np.zeros(len(mols), dtype=bool)
            for i in np.where(par)[0]:
                if mols[i] is not None and mols[i].HasSubstructMatch(q):
                    mk[i] = True
            r = {"parent": parent.replace("fr_", ""), "subclass": nm,
                 "n": int(mk.sum()), "pct_of_parent": 100 * mk.sum() / max(1, par.sum()),
                 "pct_hard": 100 * hard[mk].mean() if mk.sum() else np.nan}
            if mk.sum() >= 20:
                o, lo, hi, p = cmh(mk[ok], hd, tq)
                r.update({"or_cmh": o, "lo95": lo, "hi95": hi, "p_cmh": p})
            else:
                r.update({"or_cmh": np.nan, "lo95": np.nan, "hi95": np.nan,
                          "p_cmh": np.nan})
            rows.append(r)
    return pd.DataFrame(rows)


def leave_one_scaffold_out(group_mask, hard, ok, t, scaf, n_drop=12):
    """How much of a signal rests on any single congeneric series."""
    top = pd.Series(scaf[group_mask]).value_counts().index[:n_drop]
    ps = []
    for s_ in top:
        keep = ok & (scaf != s_)
        tqk = pd.qcut(t[keep], 10, labels=False, duplicates="drop")
        ps.append(cmh(group_mask[keep], hard[keep], tqk)[3])
    return np.array(ps)


def main() -> int:
    sub = pd.read_csv(RW / "results" / "consensus_error_subset_strict.csv")
    # NOTE: bracket every column (Finding 14). `repeat` and `mode` are Series
    # methods; attribute access returns the method and fails only at use.
    hard = sub["hard"].astype(bool).to_numpy()
    t = sub["ln_t_half"].to_numpy()
    nn = sub["nn_tanimoto"].to_numpy()
    scaf = sub["murcko_scaffold"].fillna("").to_numpy()

    mols = [Chem.MolFromSmiles(s) if isinstance(s, str) else None
            for s in sub["canonical_smiles"]]
    ok = np.array([m is not None for m in mols])
    print(f"{len(sub)} compounds, {int(hard.sum())} consensus-hard "
          f"({100 * hard.mean():.1f}%), {int(ok.sum())} parsed")

    # ---- 1. named functional groups --------------------------------------
    FR = sorted(f for f in dir(Fragments) if f.startswith("fr_"))
    cnt = np.zeros((len(mols), len(FR)), dtype=int)
    for i, m in enumerate(mols):
        if m is None:
            continue
        for j, name in enumerate(FR):
            try:
                cnt[i, j] = getattr(Fragments, name)(m)
            except Exception:
                cnt[i, j] = 0
    frag = cnt > 0
    F = screen(frag, hard, ok, FR).sort_values("p_fisher").reset_index(drop=True)
    F["group"] = F["group"].str.replace("fr_", "", regex=False)
    F["p_bh_within_screen"] = bh(F["p_fisher"])
    print(f"\nnamed functional groups: {len(F)} of {len(FR)} testable; "
          f"smallest BH within this screen {F['p_bh_within_screen'].min():.3f}")

    # ---- 2. the honest denominator: both vocabularies together -----------
    K = np.vstack([np.array(MACCSkeys.GenMACCSKeys(m), dtype=bool)
                   if m is not None else np.zeros(167, dtype=bool) for m in mols])
    M = screen(K, hard, ok, [f"MACCS_{j}" for j in range(K.shape[1])])
    joint = bh(np.concatenate([M["p_fisher"].to_numpy(), F["p_fisher"].to_numpy()]))
    F["p_bh_joint"] = joint[len(M):]
    print(f"joint BH over {len(M)} MACCS + {len(F)} fragment tests: "
          f"{int((F['p_bh_joint'] < 0.05).sum())} of {len(F)} survive at 0.05 "
          f"(smallest {F['p_bh_joint'].min():.3f})")

    # ---- 3. scaffold as the unit of independence -------------------------
    d = pd.DataFrame({"scaf": scaf, "hard": hard, "ok": ok})
    for h in HITS:
        d[h] = frag[:, FR.index(h)] & ok
    g = d[d["ok"]].groupby("scaf").agg({**{h: "max" for h in HITS}, "hard": "max"})

    # ---- 4. confounding, with the U-shape handled properly ---------------
    tq = pd.qcut(t[ok], 10, labels=False, duplicates="drop")
    nq = pd.qcut(nn[ok], 10, labels=False, duplicates="drop")
    hd = hard[ok]
    print("\nconsensus-hard rate by target decile: "
          + " ".join(f"{100 * hd[tq == k].mean():.0f}%" for k in range(10)))

    D = pd.concat([pd.get_dummies(tq, prefix="t", drop_first=True),
                   pd.get_dummies(nq, prefix="n", drop_first=True)],
                  axis=1).reset_index(drop=True)

    conf = []
    for h in HITS:
        name = h.replace("fr_", "")
        col = frag[:, FR.index(h)] & ok
        raw = F.loc[F["group"] == name].iloc[0]

        sc = g[h].astype(bool)
        sh = g["hard"].astype(bool)
        or_s, p_s = st.fisher_exact([[int((sc & sh).sum()), int((sc & ~sh).sum())],
                                     [int((~sc & sh).sum()), int((~sc & ~sh).sum())]])

        grp = col[ok]
        tabs = np.array([[[int((grp & hd & (tq == k)).sum()),
                           int((grp & ~hd & (tq == k)).sum())],
                          [int((~grp & hd & (tq == k)).sum()),
                           int((~grp & ~hd & (tq == k)).sum())]]
                         for k in range(10)]).T
        cm = sm.stats.StratifiedTable(tabs)
        lo_c, hi_c = cm.oddsratio_pooled_confint()

        X = sm.add_constant(D.assign(group=grp.astype(float))).astype(float)
        r = sm.Logit(hd.astype(float), X).fit(disp=0, maxiter=200)
        conv = bool(r.mle_retvals["converged"])

        # a zero cell makes the logistic MLE diverge; use the conditional MLE
        a, b = int((col & hard).sum()), int(col.sum())
        if a == 0:
            exact = st.contingency.odds_ratio(
                [[a, b], [int(hard[ok].sum()), int((~hard & ok).sum()) - b]],
                kind="conditional").confidence_interval(0.95)
            exact_hi = exact[1]
        else:
            exact_hi = np.nan

        conf.append({
            "group": name, "n_present": int(b),
            "n_scaffolds": int(g[h].sum()),
            "or_raw": raw["odds_ratio"], "p_raw": raw["p_fisher"],
            "or_scaffold_level": or_s, "p_scaffold_level": p_s,
            "or_cmh_target_decile": cm.oddsratio_pooled,
            "cmh_lo95": lo_c, "cmh_hi95": hi_c,
            "p_cmh": cm.test_null_odds().pvalue,
            "or_logit_decile_fe": float(np.exp(r.params["group"])),
            "p_logit_decile_fe": float(r.pvalues["group"]),
            "logit_converged": conv,
            "exact_or_upper95_if_zero_cell": exact_hi,
            "median_abs_dev_target_group": float(np.median(np.abs(t[col] - np.median(t[ok])))),
            "median_abs_dev_target_rest": float(np.median(np.abs(t[ok & ~col] - np.median(t[ok])))),
            "median_nn_tanimoto_group": float(np.median(nn[col])),
            "median_nn_tanimoto_rest": float(np.median(nn[ok & ~col])),
        })
    C = pd.DataFrame(conf)

    # ---- 5. what effect the screen could have found ---------------------
    # Exact power, not simulated: for a group of size n the count of hard
    # compounds is Binomial(n, p1), so enumerating every k and summing the
    # binomial mass where Fisher's p falls below alpha gives the power with
    # no Monte Carlo error. A simulated curve wobbles by more than the grid
    # step near 80% and would put an unstable number in a table.
    p0 = hd.mean()
    n_hard, n_easy = int(hd.sum()), int((~hd).sum())
    alpha = 0.05 / len(F)
    pw = []
    for n_g in (25, 50, 100, 250, 500):
        # k cannot exceed the total number of hard compounds; beyond that the
        # table is impossible, and such extreme enrichment would reject anyway.
        k_max = min(n_g, n_hard)
        pvals = np.array([st.fisher_exact([[k, n_g - k],
                                           [n_hard - k, n_easy - (n_g - k)]])[1]
                          for k in range(k_max + 1)])
        reject = np.zeros(n_g + 1, dtype=bool)
        reject[:k_max + 1] = pvals < alpha
        reject[k_max + 1:] = True
        detectable = np.nan
        for orr in np.arange(1.05, 12.001, 0.05):
            p1 = orr * p0 / (1 - p0 + orr * p0)
            power = st.binom.pmf(np.arange(n_g + 1), n_g, p1)[reject].sum()
            if power >= 0.80:
                detectable = orr
                break
        pw.append({"n_present": n_g, "min_detectable_or_80pct": detectable,
                   "implied_pct_hard": 100 * detectable * p0 / (1 - p0 + detectable * p0)
                   if np.isfinite(detectable) else np.nan,
                   "baseline_pct_hard": 100 * p0, "alpha": alpha})
    P = pd.DataFrame(pw)

    # ---- 6. are the hits chemically coherent, and how fragile? ----------
    S = subclass_check(mols, frag, FR, hard, ok, t, tq, hd, scaf)
    print("\nsubclasses of the three hits:")
    for _, r in S.iterrows():
        tail = (f"OR {r['or_cmh']:.2f} [{r['lo95']:.2f}, {r['hi95']:.2f}] p={r['p_cmh']:.4f}"
                if np.isfinite(r["or_cmh"]) else "too few to test")
        print(f"  {r['parent']:<13} {r['subclass']:<24} n={r['n']:>4} "
              f"({r['pct_of_parent']:>3.0f}% of parent)  {tail}")

    loso = {}
    for h in HITS:
        p = leave_one_scaffold_out(frag[:, FR.index(h)] & ok, hard, ok, t, scaf)
        loso[h.replace("fr_", "")] = p
        print(f"  {h.replace('fr_',''):<14} leave-one-scaffold-out p: "
              f"{p.min():.4f} to {p.max():.4f}, below 0.05 in "
              f"{int((p < 0.05).sum())} of {len(p)}")
    C["loso_p_min"] = [loso[g].min() for g in C["group"]]
    C["loso_p_max"] = [loso[g].max() for g in C["group"]]
    C["loso_n_below_05"] = [int((loso[g] < 0.05).sum()) for g in C["group"]]

    out = RW / "results" / "revision"
    out.mkdir(parents=True, exist_ok=True)
    S.to_csv(out / "revision_fg_subclasses.csv", index=False)
    F.to_csv(out / "revision_functional_groups.csv", index=False)
    C.to_csv(out / "revision_fg_confounding.csv", index=False)
    P.to_csv(out / "revision_fg_power.csv", index=False)
    print(f"\nwrote 4 files to {out}")

    print("\n--- after stratifying by target decile ---")
    for _, r in C.iterrows():
        print(f"  {r['group']:<14} OR {r['or_raw']:.2f} -> {r['or_cmh_target_decile']:.2f}"
              f"   p {r['p_raw']:.4f} -> {r['p_cmh']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
