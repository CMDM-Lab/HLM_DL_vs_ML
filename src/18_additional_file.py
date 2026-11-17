#!/usr/bin/env python
"""Build Additional file 1 (supporting information) as a .docx.

Journal of Cheminformatics requires that everything needed to reach the paper's
conclusions is available without registration. This file carries the tables
that are too long for the main text but are load-bearing for the claims:
the full pairwise comparisons, the hyperparameter spaces actually searched,
the per-assay protocol audit, and the curation funnels for both datasets.

Search spaces are recovered by introspection rather than transcribed: a
recording stand-in for an Optuna trial captures each parameter's name, type and
bounds as hlm_models asks for them, so the table cannot drift from the code.

    python src/18_additional_file.py  ->  manuscript/Additional_file_1.docx
"""
from pathlib import Path
import itertools
import sys

import numpy as np
import pandas as pd
from scipy import stats
from docx import Document
from docx.shared import Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

RW = Path(__file__).resolve().parents[1]
R = RW / "results"
sys.path.insert(0, str(RW / "src"))

FULL = pd.read_csv(R / "full-v2-strict.csv")
B = pd.read_csv(R / "benchmark_summary_v2_strict.csv").set_index("family")
PV = pd.read_csv(R / "step6_provenance_summary_v2_strict.csv").iloc[0]
AP = pd.read_csv(R / "step6_assay_provenance_v2_strict.csv")
FS_ = pd.read_csv(R / "recuration_v2_funnel_strict.csv")
FP_ = pd.read_csv(R / "recuration_v2_funnel_permissive.csv")
XB = pd.read_csv(R / "leg10_external_bootstrap.csv").set_index("family")
LC = pd.read_csv(R / "learning_curve_v2_permissive.csv")
LCS = pd.read_csv(R / "leg10_learning_curve_summary.csv")
CEIL = pd.read_csv(R / "step6_ceiling_v2_strict.csv").iloc[0]
CEILCI = pd.read_csv(R / "step6_ceiling_v2_strict_ci.csv").iloc[0]
RCEN = pd.read_csv(R / "review_censoring.csv")
RBAS = pd.read_csv(R / "review_baselines.csv")
RAD = pd.read_csv(R / "review_ad_threshold.csv")
RMUL = pd.read_csv(R / "review_multiplicity.csv")
RSEED = pd.read_csv(R / "seeds" / "seeds2-v2-strict.csv")
AD = pd.read_csv(R / "benchmark_per_compound_error_v2_strict.csv")
COR = pd.read_csv(R / "benchmark_residual_correlation_v2_strict.csv", index_col=0)
NC = pd.read_csv(RW / "data" / "HLM_ncats.csv")
ORDER = list(B.sort_values("r2_random", ascending=False).index)


# -------------------------------------------------- search spaces from source
# Parsed from hlm_models.py with ast rather than imported: importing the module
# pulls torch, which need not be present to typeset a table, and parsing keeps
# the guarantee that matters - the table is read off the code that ran.

def search_spaces():
    import ast
    tree = ast.parse((RW / "src" / "hlm_models.py").read_text())
    spaces = {}
    for fn in [n for n in tree.body
               if isinstance(n, ast.FunctionDef) and n.name.startswith("suggest_")]:
        for node in fn.body:
            if not isinstance(node, ast.If):
                continue
            t = node.test
            if not (isinstance(t, ast.Compare) and isinstance(t.comparators[0], ast.Constant)):
                continue
            fam = t.comparators[0].value
            rows = []
            for call in ast.walk(node):
                if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                        and call.func.attr.startswith("suggest_")):
                    continue
                kind = call.func.attr.replace("suggest_", "")
                args = call.args
                name = args[0].value
                kw = {k.arg: k.value for k in call.keywords}
                log = isinstance(kw.get("log"), ast.Constant) and kw["log"].value
                if kind == "categorical":
                    choices = [("None" if e.value is None else str(e.value))
                               for e in args[1].elts]
                    rng = ", ".join(choices)
                else:
                    lo, hi = (ast.literal_eval(a) for a in args[1:3])
                    rng = f"{lo:g}\u2013{hi:g}"
                    if "step" in kw:
                        rng += f", step {ast.literal_eval(kw['step']):g}"
                rows.append((name, kind + (" (log)" if log else ""), rng))
            spaces[fam] = rows
    out = []
    for fam in ORDER:
        for name, kind, rng in spaces.get(fam, [("\u2014", "\u2014", "not found")]):
            out.append(dict(Family=fam, Parameter=name, Type=kind, Range=rng))
    return pd.DataFrame(out)


# ------------------------------------------------------ all pairwise comparisons
def pairwise(regime):
    w = FULL[FULL.regime == regime].pivot_table(index="fold", columns="family", values="r2")
    rows = []
    for a, b in itertools.combinations(ORDER, 2):
        d = w[a] - w[b]
        t = stats.ttest_1samp(d, 0)
        ci = t.confidence_interval()
        rows.append(dict(**{"Family A": a, "Family B": b},
                         **{"Mean diff": f"{d.mean():+.4f}",
                            "95% CI": f"({ci.low:+.4f}, {ci.high:+.4f})",
                            "p": f"{t.pvalue:.2e}" if t.pvalue < 1e-3 else f"{t.pvalue:.3f}",
                            "n folds": len(d)}))
    return pd.DataFrame(rows)


def external_pairwise():
    y, cen = NC.ln_t_half.to_numpy(), NC.censored.to_numpy()
    from sklearn.metrics import roc_auc_score
    P = {f: np.load(R / "predictions_ext" / f"ext_pred_{f}.npy") for f in ORDER}
    rng = np.random.default_rng(20261029)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(2000)]
    boot = {f: np.array([stats.spearmanr(P[f][i], y[i]).statistic for i in idx]) for f in ORDER}
    obs = {f: stats.spearmanr(P[f], y).statistic for f in ORDER}
    rows = []
    for a, b in itertools.combinations(ORDER, 2):
        d = boot[a] - boot[b]
        rows.append({"Family A": a, "Family B": b,
                     "Mean diff": f"{obs[a] - obs[b]:+.4f}",
                     "95% CI": f"({np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f})",
                     "p": (lambda q: "< 0.001" if q < 1e-3 else f"{q:.3f}")(
                         2 * min((d <= 0).mean(), (d >= 0).mean()))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------- docx shell
doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(10)
st.paragraph_format.space_after = Pt(5)


def H(text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.color.rgb = RGBColor(0, 0, 0)
        r.font.name = "Times New Roman"
    return h


def p(text, bold_lead=None):
    q = doc.add_paragraph()
    q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_lead:
        q.add_run(bold_lead).bold = True
    q.add_run(text)
    return q


def table(df, caption, fontsize=8):
    p(caption, bold_lead="")
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    for j, c in enumerate(df.columns):
        cell = t.rows[0].cells[j]
        cell.text = str(c)
        for r in cell.paragraphs[0].runs:
            r.bold = True
            r.font.size = Pt(fontsize)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = "" if pd.isna(v) else str(v)
            for r in cells[j].paragraphs[0].runs:
                r.font.size = Pt(fontsize)
    doc.add_paragraph()


# ===================================================================== CONTENT
ti = doc.add_paragraph()
r = ti.add_run("Additional file 1")
r.bold = True
r.font.size = Pt(14)
p("Supporting information for: Does deep learning pay off for human liver "
  "microsomal stability prediction? A benchmark of eight model families under "
  "equal tuning budgets")
p("Pei-Hua Wang, Yue-Chen Jhong, Jia-Cheng Hong, Bo-Han Su, Yufeng Jane Tseng")

H("Contents", 1)
for line in [
    "Table S1  Curation of the permissive dataset",
    "Table S2  Atom and bond features for the graph networks",
    "Table S3  Hyperparameter search spaces",
    "Table S4  Residual correlation matrix",
    "Table S5  Error against distance to the training set",
    "Table S6  Error against decile of the target",
    "Table S7  The compounds every family gets wrong",
    "Table S8  Share of each decile that is consensus-hard",
    "Table S9  The measurement ceiling under four inclusion rules",
    "Table S10  Assay protocol reporting, all source assays",
    "Table S11  All pairwise comparisons, random split",
    "Table S12  All pairwise comparisons, scaffold split",
    "Table S13  Learning-curve values",
    "Table S14  External validation, per family",
    "Table S15  All pairwise comparisons, external validation",
    "Table S16  External ranking with the censored compounds dropped",
    "Table S17  Naive baselines on the external set",
    "Table S18  External performance inside and outside a Tanimoto 0.4 domain",
    "Table S19  External validation over five model seeds",
    "Additional files 2-5  Per-record removal logs, fold indices, per-assay protocol record",
]:
    doc.add_paragraph(line, style="List Bullet")

H("A1  Curation of the permissive dataset", 1)
p("The permissive dataset keeps the same 0.1-3.0 uM substrate-concentration "
  "window but waives the requirement that a concentration be stated, so step "
  "R18 still removes compounds that fall outside it; it is used solely for the "
  "learning curves. Steps are otherwise identical to Table 2 of the main text.")
T = FP_[["step", "scope", "criterion", "removed", "remaining"]].copy()
T.columns = ["Step", "Scope", "Criterion", "Removed", "Remaining"]
# R18's criterion string is ambiguous on its own: the window is the same as the
# strict set's, what the permissive variant waives is the requirement to state
# a concentration.
T.loc[T.Step == "R18", "Criterion"] = (
    "substrate concentration within 0.1-3.0 uM when stated")
T["Removed"] = T["Removed"].map("{:,}".format)
T["Remaining"] = T["Remaining"].map("{:,}".format)
table(T, "Table S1. Curation funnel for the permissive dataset.")

H("A2  Graph-network featurization", 1)
p("Atom and bond feature vectors are built by src/05_featurize.py and are "
  "identical for the graph convolutional network and the directed "
  "message-passing network.")
import importlib
_fz = importlib.import_module("05_featurize") if False else None
from rdkit import Chem as _C
_ATOM = [("element one-hot, unknown in the last slot", 44),
         ("degree, 0-10", 11), ("implicit valence, 0-10", 11),
         ("formal charge", 1), ("radical electrons", 1),
         ("hybridization one-hot (SP, SP2, SP3, SP3D, SP3D2)", 5),
         ("aromatic flag", 1), ("total hydrogens, 0-4", 5)]
_BOND = [("bond type one-hot (single, double, triple, aromatic)", 4),
         ("conjugated flag", 1), ("in-ring flag", 1),
         ("stereo one-hot (none, any, Z, E, cis, trans)", 6)]
T11 = pd.DataFrame(
    [{"Vector": "atom", "Block": n, "Dimensions": d} for n, d in _ATOM]
    + [{"Vector": "atom", "Block": "total", "Dimensions": sum(d for _, d in _ATOM)}]
    + [{"Vector": "bond", "Block": n, "Dimensions": d} for n, d in _BOND]
    + [{"Vector": "bond", "Block": "total", "Dimensions": sum(d for _, d in _BOND)}])
table(T11, "Table S2. Composition of the atom and bond feature vectors.")

H("A3  Hyperparameter search spaces", 1)
p("Every family received an identical 120-second Optuna search per fold over "
  "the space below. The table is generated by introspecting the search "
  "functions in src/hlm_models.py, so it cannot drift from the code that ran. "
  "LightGBM's number of boosting rounds is fixed at 2,000 and controlled by "
  "early stopping on the validation partition rather than searched, because a "
  "searchable tree count let single fits overrun the wall-clock budget.")
table(search_spaces(), "Table S3. Hyperparameter search spaces, recovered from "
                       "the source by introspection.")

H("A4  Residual agreement and error structure", 1)
C = COR.reindex(index=ORDER, columns=ORDER).round(3).reset_index()
C = C.rename(columns={C.columns[0]: ""})
table(C, "Table S4. Pearson correlation of per-compound residuals between "
         "families, random split, all compounds.")
a = AD.groupby(pd.cut(AD.nn_tanimoto, [0, .3, .4, .5, .6, .8, 1.0]),
               observed=True).mean_abs_err.agg(["mean", "size"]).reset_index()
a.columns = ["Nearest-neighbor Tanimoto", "Mean |error| (ln units)", "Compounds"]
a["Mean |error| (ln units)"] = a["Mean |error| (ln units)"].map("{:.3f}".format)
a["Nearest-neighbor Tanimoto"] = a["Nearest-neighbor Tanimoto"].astype(str)
d = AD.groupby(pd.qcut(AD.ln_t_half, 10), observed=True).agg(
    err=("mean_abs_err", "mean"), med=("ln_t_half", "median")).reset_index(drop=True)
d.insert(0, "Decile", range(1, 11))
d["err"] = d.err.map("{:.3f}".format)
d["med"] = d.med.map("{:+.3f}".format)
d.columns = ["Decile", "Mean |error| (ln units)", "Median ln t1/2"]
table(a, "Table S5. Error against distance to the training set.")
table(d, "Table S6. Error against decile of the target.")

CCON = pd.read_csv(R / "consensus_error_contrasts_v2_strict.csv")
CDEC = pd.read_csv(R / "consensus_error_deciles_v2_strict.csv")
CSUB = pd.read_csv(R / "consensus_error_subset_v2_strict.csv")
CH = CSUB[CSUB.hard]

p(f"Consensus errors. The eight families agree closely on which compounds they "
  f"get wrong, so the worst decile by mean absolute residual over the families "
  f"({len(CH)} compounds, mean |error| {CH.mean_abs_err.mean():.2f} ln-units "
  f"against {CSUB[~CSUB.hard].mean_abs_err.mean():.2f} for the rest) can be "
  f"treated as a single subset and compared with the remaining "
  f"{len(CSUB) - len(CH):,}. A median of "
  f"{CH.n_families_worst_decile.median():.0f} of the 8 families place each "
  f"member in their own worst decile. Differences are quoted as Cohen's d with "
  f"a percentile bootstrap interval over "
  f"{10_000:,} resamples; an interval containing zero means the variable does "
  f"not separate the two groups. Per-compound values are in "
  f"results/consensus_error_subset_v2_strict.csv.")

LBL = {"ln_t_half": "ln t-half (target)", "nn_tanimoto": "NN Tanimoto to train",
       "n_records": "source records per compound", "MW": "molecular weight",
       "cLogP": "cLogP", "TPSA": "TPSA", "HBD": "H-bond donors",
       "HBA": "H-bond acceptors", "RotB": "rotatable bonds",
       "AromaticRings": "aromatic rings", "FractionCsp3": "fraction sp3 C",
       "HeavyAtoms": "heavy atoms", "QED": "QED"}
T16 = CCON.copy()
T16["Variable"] = T16.variable.map(LBL).fillna(T16.variable)
T16["95% CI"] = T16.apply(lambda r: f"{r.d_lo95:+.2f} to {r.d_hi95:+.2f}", axis=1)
T16["Separates?"] = ((T16.d_lo95 > 0) | (T16.d_hi95 < 0)).map({True: "yes", False: "no"})
for c, f in [("hard_mean", "{:.3f}"), ("rest_mean", "{:.3f}"),
             ("difference", "{:+.3f}"), ("cohen_d", "{:+.2f}")]:
    T16[c] = T16[c].map(f.format)
T16 = T16[["Variable", "hard_mean", "rest_mean", "difference", "cohen_d",
           "95% CI", "Separates?"]]
T16.columns = ["Variable", "Consensus-hard", "Rest", "Difference", "Cohen's d",
               "95% CI", "Separates?"]
table(T16, f"Table S7. The {len(CH)} consensus-hard compounds against the "
           f"remaining {len(CSUB) - len(CH):,}, ranked by |Cohen's d|. Only "
           f"distance to the training set and the target value separate them; "
           f"no physicochemical property does.")

D16 = CDEC.pivot(index="decile", columns="variable",
                 values="pct_consensus_hard").reset_index()
D16.columns.name = None
D16 = D16.rename(columns={"decile": "Decile", "target": "By target decile (%)",
                          "ad": "By NN-Tanimoto decile (%)"})
for c in D16.columns[1:]:
    D16[c] = D16[c].map("{:.0f}".format)
D16["Decile"] = D16["Decile"].map(lambda k: f"D{int(k)}")
table(D16, "Table S8. Share of each decile that is consensus-hard. Decile 1 "
           "is the fastest half-life and the least similar to the training set "
           "respectively. The target profile is U-shaped; the similarity "
           "profile declines monotonically.")
H("A5  Measurement ceiling", 1)
CSENS = pd.read_csv(R / "step6_ceiling_sensitivity_v2_strict.csv")
_old = CSENS[CSENS.inclusion_rule == "no curation filter (as first reported)"].iloc[0]
_r17 = CSENS[CSENS.inclusion_rule == "R15 window and R17b concordance"].iloc[0]
p(f"Writing y_ia = mu_i + e_ia for the ln half-life of compound i in assay a, "
  f"the sample variance of a compound's readings is an unbiased estimate of "
  f"Var(e), so the mean of those within-compound variances estimates it "
  f"directly and the best possible predictor is mu_i, giving a maximum "
  f"attainable r2 of 1 - sigma^2 / Var(y).")
p(f"Which replicate records may enter sigma^2 is a decision, and it has to "
  f"match the data in the denominator. Var(y) = {CEILCI.var_target:.4f} is the "
  f"variance of the curated dataset, so the numerator is estimated only from "
  f"records that could have entered it. Step R15 bounds every record to "
  f"0.001-5.0 h and is applied per record, so the replicate pool is filtered "
  f"the same way. Two assay records reporting an identical value are one "
  f"measurement indexed twice rather than two independent measurements; they "
  f"contribute zero variance and are dropped. Step R17b, which discards a "
  f"compound whose replicates disagree by more than 15 minutes, is applied "
  f"per compound and so only ever constrained compounds that had replicates: "
  f"the compounds resting on a single record were never required to agree "
  f"with anything, and imposing R17b here would condition sigma^2 on an "
  f"agreement the modelled data does not have.")
p(f"Under that rule sigma = {CEILCI.sigma_ln:.3f} ln-units, sigma^2 = "
  f"{CEILCI.sigma2:.4f} on {int(CEILCI.n_multi_assay_compounds)} compounds, "
  f"equivalently an SD of pairwise between-assay differences of "
  f"{CEILCI.sd_pairwise_difference:.3f} = sqrt(2) x sigma, and the ceiling is "
  f"1 - {CEILCI.sigma2:.4f} / {CEILCI.var_target:.4f} = "
  f"{CEILCI.ceiling_r2:.3f}. Resampling those compounds "
  f"{int(CEILCI.n_bootstrap):,} times gives a 95% confidence interval of "
  f"{CEILCI.ceiling_r2_lo95:.3f} to {CEILCI.ceiling_r2_hi95:.3f}; the best "
  f"observed r2 of {CEILCI.best_observed_r2:.3f} is "
  f"{CEILCI.pct_of_ceiling:.0f}% of the point estimate and "
  f"{CEILCI.pct_of_ceiling_lo95:.0f}% of the upper interval, so the ceiling "
  f"bounds the order of magnitude of the irreducible error rather than a "
  f"precise target. The median pair differs by "
  f"{CEILCI.median_fold_diff:.2f}-fold and {CEILCI.pct_over_3fold:.0f}% of "
  f"compounds differ by more than three-fold.")
T17 = CSENS.copy()
T17["Ceiling r2"] = T17.apply(
    lambda r: f"{r.ceiling_r2:.3f} ({r.ceiling_r2_lo95:.3f}, {r.ceiling_r2_hi95:.3f})", axis=1)
T17["Attained"] = T17.pct_of_ceiling.map("{:.0f}%".format)
T17["sigma"] = T17.sigma_ln.map("{:.3f}".format)
T17 = T17[["inclusion_rule", "n_multi_assay_compounds", "sigma", "Ceiling r2", "Attained"]]
T17.columns = ["Inclusion rule for the replicate pool", "Compounds", "sigma (ln)",
               "Ceiling r2 (95% CI)", "Best model"]
table(T17, "Table S9. The measurement ceiling under four inclusion rules for "
           "the replicate pool. The third row is the one used throughout, "
           "because it admits exactly the records the curation protocol would "
           "have admitted; the first ignores the protocol and the fourth "
           "conditions on an agreement the single-record compounds were never "
           "required to show.")
p(f"The {int(CEILCI.n_multi_assay_compounds)} replicated compounds are those "
  f"that happened to be measured twice and need not be representative of the "
  f"rest of the dataset. This ceiling is specific to this curation and must "
  f"be recomputed for any other. It is reproduced by src/31_ceiling_ci.py.")

H("A6  Assay protocol reporting", 1)
p(f"The {int(PV.n_compounds):,} compounds of the strict dataset derive from "
  f"{int(PV.n_assays)} distinct ChEMBL assays described in "
  f"{int(PV.n_documents)} publications between {int(PV.year_min)} and "
  f"{int(PV.year_max)}. Each assay description was parsed for the protocol "
  f"fields below. Substrate concentration is reported for almost every assay "
  f"only because the strict window admits a record solely when its "
  f"concentration is stated and lies within 0.1\u20133.0 \u00b5M; the "
  f"pre-filter column gives the rate over all "
  f"{int(PV.pool_assays):,} human liver microsomal assays before that filter, "
  f"which is the figure that describes the literature.")
ASSAY_TBL = pd.DataFrame([
    dict(Field="Albumin / BSA / HSA mentioned",
         Assays=int(PV.n_albumin), Percent=f"{100*PV.n_albumin/PV.n_assays:.1f}%",
         Prefilter="\u2014"),
    dict(Field="Microsomal protein concentration",
         Assays=int(PV.n_protein_conc),
         Percent=f"{100*PV.n_protein_conc/PV.n_assays:.1f}%", Prefilter="\u2014"),
    dict(Field="Incubation time", Assays=int(PV.n_incubation),
         Percent=f"{PV.pct_incubation:.1f}%", Prefilter="\u2014"),
    dict(Field="Substrate concentration", Assays=int(PV.n_substrate),
         Percent=f"{PV.pct_substrate:.1f}%",
         Prefilter=f"{PV.pct_pool_substrate:.1f}% of {int(PV.pool_assays):,}"),
    dict(Field="NADPH mentioned", Assays=int(AP.mentions_NADPH.sum()),
         Percent=f"{100*AP.mentions_NADPH.mean():.1f}%", Prefilter="\u2014"),
    dict(Field="LC-MS detection mentioned", Assays=int(AP.mentions_LCMS.sum()),
         Percent=f"{100*AP.mentions_LCMS.mean():.1f}%", Prefilter="\u2014"),
    dict(Field="Pooled microsomes mentioned", Assays=int(AP.mentions_pooled.sum()),
         Percent=f"{100*AP.mentions_pooled.mean():.1f}%", Prefilter="\u2014"),
])
table(ASSAY_TBL, "Table S10. Protocol fields recoverable from ChEMBL assay descriptions. "
          "The per-assay table is Additional file 5.")

H("A7  All pairwise comparisons, in domain", 1)
p("Differences are paired by fold and tested with a one-sample t test on the "
  "25 per-fold differences of a regime. No multiplicity correction is applied; "
  "the 28 comparisons of a regime are reported in full so that any correction "
  "a reader prefers can be applied to the complete set.")
table(pairwise("random"), "Table S11. Pairwise differences in test r2, random split.")
doc.add_page_break()
table(pairwise("scaffold"), "Table S12. Pairwise differences in test r2, scaffold split.")

p(f"Multiplicity. Under Holm's step-down procedure "
  f"{int((RMUL[RMUL.regime=='random'].p_holm < .05).sum())} of the 28 random-split "
  f"and {int((RMUL[RMUL.regime=='scaffold'].p_holm < .05).sum())} of the 28 "
  f"scaffold-split pairwise comparisons in Tables S11 and S12 remain significant at "
  f"0.05; adjusted p values are in results/review_multiplicity.csv.")
H("A8  Learning curves", 1)
G = LC.pivot_table(index="family", columns="fraction", values="r2").reindex(ORDER)
G.columns = [f"n={int(LC[LC.fraction==c].n_train.median()):,}" for c in G.columns]
G = G.round(3).reset_index().rename(columns={"family": "Family"})
G["r2 per doubling"] = [f"{LCS[LCS.family==f].slope.iloc[0]:.4f}" for f in ORDER]
table(G, "Table S13. Mean test r2 by training-set size over five folds, with the "
         "fitted slope per doubling of n.")

H("A9  External validation", 1)
p(f"Metrics on {len(NC)} NCATS compounds, with 95% confidence intervals from "
  f"2,000 bootstrap resamples. One resample index is shared by all families so "
  f"that the pairwise contrasts in Table S15 are paired.")
EXTFAM_TBL = XB.reset_index()[["family", "kind", "spearman", "spearman_lo", "spearman_hi",
                       "auc", "auc_lo", "auc_hi"]].copy()
EXTFAM_TBL.columns = ["Family", "Class", "Spearman", "lo", "hi", "AUC", "lo ", "hi "]
for c in ["Spearman", "lo", "hi", "AUC", "lo ", "hi "]:
    EXTFAM_TBL[c] = EXTFAM_TBL[c].map("{:.3f}".format)
table(EXTFAM_TBL, "Table S14. External validation by family.")
table(external_pairwise(), "Table S15. Pairwise differences in external Spearman "
           "rho. The p value is the proportion of bootstrap resamples in which the "
           "difference crosses zero, doubled; with 2,000 resamples values below "
           "0.001 are not resolvable and are reported as < 0.001. "
                           "rho, paired bootstrap.")

p("Spearman correlation against the external observations computed on all 894 "
  "compounds and on the 559 that are not right-censored at the 120-minute "
  "ceiling, with 2,000 bootstrap resamples of the uncensored subset.")
T12 = RCEN[["family", "kind", "spearman_all", "rank_all", "spearman_uncensored",
            "unc_lo95", "unc_hi95", "rank_uncensored"]].copy()
for c in ["spearman_all", "spearman_uncensored", "unc_lo95", "unc_hi95"]:
    T12[c] = T12[c].map("{:+.3f}".format)
T12.columns = ["Family", "Kind", "rho all 894", "Rank", "rho uncensored",
               "lo95", "hi95", "Rank"]
table(T12, "Table S16. External ranking with and without the censored compounds.")

T13 = RBAS.copy()
T13["spearman_all"] = T13.spearman_all.map(lambda v: "-" if pd.isna(v) else f"{v:+.3f}")
T13["r2_uncensored"] = T13.r2_uncensored.map("{:+.3f}".format)
T13["rmse_uncensored"] = T13.rmse_uncensored.map("{:.3f}".format)
T13.columns = ["Predictor", "Spearman rho, all 894", "r2, 559 uncensored",
               "RMSE, 559 uncensored"]
table(T13, "Table S17. Naive baselines against the eight families on the "
           "external set. r2 is computed against the external mean.")

T14 = RAD[["family", "kind", "spearman_in", "spearman_out", "mae_in", "mae_out"]].copy()
for c in ["spearman_in", "spearman_out"]:
    T14[c] = T14[c].map("{:+.3f}".format)
for c in ["mae_in", "mae_out"]:
    T14[c] = T14[c].map("{:.3f}".format)
T14.columns = ["Family", "Kind", "rho inside", "rho outside",
               "MAE inside", "MAE outside"]
table(T14, f"Table S18. External performance inside (n = {int(RAD.n_in.iloc[0])}) "
           f"and outside (n = {int(RAD.n_out.iloc[0])}) a nearest-neighbor "
           f"Tanimoto 0.4 applicability domain.")

G15 = RSEED.groupby(["family", "kind"]).agg(
    rho_mean=("spearman_all", "mean"), rho_sd=("spearman_all", "std"),
    rho_min=("spearman_all", "min"), rho_max=("spearman_all", "max"),
    auc_mean=("auc_ceiling", "mean"), auc_sd=("auc_ceiling", "std")).reset_index()
G15 = G15.sort_values("rho_mean", ascending=False)
for c, f in [("rho_mean", "{:+.4f}"), ("rho_sd", "{:.4f}"), ("rho_min", "{:+.4f}"),
             ("rho_max", "{:+.4f}"), ("auc_mean", "{:.4f}"), ("auc_sd", "{:.4f}")]:
    G15[c] = G15[c].map(f.format)
G15.columns = ["Family", "Kind", "rho mean", "rho SD", "rho min", "rho max",
               "AUC mean", "AUC SD"]
table(G15, f"Table S19. External validation repeated under "
           f"{RSEED.model_seed.nunique()} model seeds with the early-stopping "
           f"partition fixed at the published value. Seed "
           f"{int(RSEED.model_seed.min())} is the published refit, reused as a "
           f"reproduction control.")
H("Additional files 2-5", 1)
p("Per-record removal log for the strict dataset, one row per excluded record "
  "with its step and reason (gzip CSV).", bold_lead="Additional file 2. ")
p("Per-record removal log for the permissive dataset (gzip CSV).",
  bold_lead="Additional file 3. ")
p("Cross-validation fold indices for both datasets and both split regimes, as "
  "JSON lists of row indices, so that the exact partitions can be reproduced "
  "without re-running the split code.", bold_lead="Additional file 4. ")
p("Per-assay protocol record, one row per source assay with the parsed protocol "
  "fields and publication year (CSV).", bold_lead="Additional file 5. ")

(RW / "manuscript").mkdir(exist_ok=True)
out = RW / "manuscript" / "Additional_file_1.docx"
doc.save(out)
print(f"[written] {out.relative_to(RW)} ({len(doc.tables)} tables)")
