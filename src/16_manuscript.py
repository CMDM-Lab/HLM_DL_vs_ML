#!/usr/bin/env python
"""Build the Journal of Cheminformatics manuscript as a .docx.

Every number in the text is read from a saved result file and interpolated,
never typed. If a result file changes, re-running this script updates the
manuscript rather than leaving a stale figure in the prose.

    python src/16_manuscript.py
    -> manuscript/HLM_ML_vs_DL_JCheminform.docx
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

RW = Path(__file__).resolve().parents[1]
R = RW / "results"
OUT = RW / "manuscript"
OUT.mkdir(exist_ok=True)

# ----------------------------------------------------------------- the numbers
B = pd.read_csv(R / "benchmark_summary_v2_strict.csv").set_index("family")
P = pd.read_csv(R / "benchmark_paired_v2_strict.csv")
MX = pd.read_csv(R / "leg10_internal_vs_external.csv").set_index("family")
XB = pd.read_csv(R / "leg10_external_bootstrap.csv").set_index("family")
KT = pd.read_csv(R / "leg10_external_contrasts.csv")
LC = pd.read_csv(R / "leg10_learning_curve_summary.csv")
LCR = pd.read_csv(R / "learning_curve_v2_permissive.csv")
CEIL = pd.read_csv(R / "step6_ceiling_v2_strict.csv").iloc[0]
FUN = pd.read_csv(R / "recuration_v2_funnel_strict.csv")
FUNP = pd.read_csv(R / "recuration_v2_funnel_permissive.csv")
COR = pd.read_csv(R / "benchmark_residual_correlation_v2_strict.csv", index_col=0)
PCE = pd.read_csv(R / "benchmark_per_compound_error_v2_strict.csv")
PTC = pd.read_csv(R / "step6_property_target_corr_v2_strict.csv")
SCF = pd.read_csv(R / "step6_scaffold_coverage_v2_strict.csv")
GPU = pd.read_csv(R / "vm_trial_gpu_vs_cpu.csv").set_index("family")
TIM = pd.read_csv(R / "step4_local_timing_summary_v2_strict.csv").set_index("family")
NC = pd.read_csv(RW / "data" / "HLM_ncats.csv")
NCF = pd.read_csv(R / "ncats_funnel.csv")
PV = pd.read_csv(R / "step6_provenance_summary_v2_strict.csv").iloc[0]
N_OVERLAP = int(NCF[NCF.step == "N8"].removed.iloc[0])
N_RAW = int(NCF.remaining.iloc[0])
DS = pd.read_csv(RW / "data" / "recurated_v2" / "HLM_v2_strict.csv")
DP = pd.read_csv(RW / "data" / "recurated_v2" / "HLM_v2_permissive.csv")

ORDER = list(B.sort_values("r2_random", ascending=False).index)
CLS = [f for f in ORDER if B.loc[f, "kind"] == "classical"]
DEEP = [f for f in ORDER if B.loc[f, "kind"] == "deep"]

N_STRICT, N_PERM = len(DS), len(DP)
GPU_H = B.total_s.sum() * 50 / 3600
L4_USD_PER_H = 0.85          # g2-standard-8 on-demand, us-central1, 2026-10
GPU_USD = GPU_H * L4_USD_PER_H
CEIL_R2, SIGMA = CEIL.ceiling_r2, CEIL.sigma_ln
BEST = B.r2_random.max()
PCT_CEIL = 100 * BEST / CEIL_R2
cv = COR.values[np.triu_indices_from(COR.values, 1)]
RES_MEAN, RES_MIN, RES_MAX = cv.mean(), cv.min(), cv.max()

# residual agreement within and across the two classes
def _blk(a, b):
    v = COR.loc[a, b].values
    return (v[np.triu_indices_from(v, 1)].mean() if a == b else v.mean())
RES_CC, RES_DD, RES_CD = _blk(CLS, CLS), _blk(DEEP, DEEP), _blk(CLS, DEEP)

# error against the applicability domain and against the target
AD_BINS = PCE.groupby(pd.cut(PCE.nn_tanimoto, [0, .3, .4, .5, .6, .8, 1.0]),
                      observed=True).mean_abs_err.agg(["mean", "size"])
AD_LO, AD_LO_N = AD_BINS.iloc[0]["mean"], int(AD_BINS.iloc[0]["size"])
AD_HI, AD_HI_N = AD_BINS.iloc[-1]["mean"], int(AD_BINS.iloc[-1]["size"])
AD_RHO = stats.spearmanr(PCE.mean_abs_err, PCE.nn_tanimoto).statistic
DEC = PCE.groupby(pd.qcut(PCE.ln_t_half, 10), observed=True).agg(
    err=("mean_abs_err", "mean"), med=("ln_t_half", "median"))
D_LO, D_HI, D_MIN = DEC.err.iloc[0], DEC.err.iloc[-1], DEC.err.min()
D_RATIO = max(D_LO, D_HI) / D_MIN

FULL = pd.read_csv(R / "full-v2-strict.csv")


def class_contrast(regime):
    """Classical mean minus deep mean, PAIRED BY FOLD.

    Averaging the two class means and differencing them per fold keeps the
    fold as the unit of replication; differencing the grand means would throw
    away the pairing that makes the interval tight.
    """
    w = FULL[FULL.regime == regime].pivot_table(index="fold", columns="family", values="r2")
    diff = w[CLS].mean(axis=1) - w[DEEP].mean(axis=1)
    t = stats.ttest_1samp(diff, 0)
    ci = t.confidence_interval()
    return diff.mean(), ci.low, ci.high, t.pvalue, len(diff)


CLS_R, DEEP_R = B.loc[CLS].r2_random.mean(), B.loc[DEEP].r2_random.mean()
CLS_S, DEEP_S = B.loc[CLS].r2_scaffold.mean(), B.loc[DEEP].r2_scaffold.mean()
PEN_LO, PEN_HI = B.scaffold_penalty.min(), B.scaffold_penalty.max()
TR_SPREAD = B.trials_mean.max() / B.trials_mean.min()
TRIAL_RHO = stats.spearmanr(B.trials_mean, B.r2_random)
SLOPE_C, SLOPE_D = LC[LC.kind == "classical"].slope.mean(), LC[LC.kind == "deep"].slope.mean()
SLOPE_P = stats.ttest_ind(LC[LC.kind == "deep"].slope, LC[LC.kind == "classical"].slope).pvalue
N_MIN = int(LCR[LCR.fraction == LCR.fraction.min()].n_train.median())
N_MAX = int(LCR[LCR.fraction == LCR.fraction.max()].n_train.median())

def kt(metric, contrast):
    r = KT[(KT.metric == metric) & (KT.contrast == contrast)].iloc[0]
    return r["diff"], r.lo, r.hi, r.p

EXT_D_SP, EXT_D_SP_LO, EXT_D_SP_HI, _ = kt("spearman", "deep mean - classical mean")
EXT_D_AU, EXT_D_AU_LO, EXT_D_AU_HI, _ = kt("auc", "deep mean - classical mean")
CB_SVR_SP, CB_SVR_SP_LO, CB_SVR_SP_HI, _ = kt("spearman", "ChemBERTa - SVR")
CB_SVR_AU, CB_SVR_AU_LO, CB_SVR_AU_HI, _ = kt("auc", "ChemBERTa - SVR")
RANK_RHO = stats.spearmanr(MX.r2_random, MX.spearman_all).statistic
RANK_RHO_SCF = stats.spearmanr(MX.r2_scaffold, MX.spearman_all).statistic
REP = MX.groupby("representation").agg(ext=("spearman_all", "mean"),
                                       intl=("r2_random", "mean"), n=("kind", "size"))
NC_CEN = int(NC.censored.sum())
PAIR = P.set_index(["regime", "family"])


def pr(regime, fam):
    r = PAIR.loc[(regime, fam)]
    return r.mean_diff_r2, r.ci_low, r.ci_high, r.p_paired_t


CC, CCS = None, None  # filled below, after pfmt is defined


SUP = str.maketrans("0123456789-", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b")


def pfmt(p):
    """p-value with a properly superscripted exponent.

    A half-converted exponent ("10\u207b5" with a normal 5) looks like a typo in
    print, so the digits are translated too, not just the minus sign.
    """
    if p < 1e-12:
        return "p < 10" + "-12".translate(SUP)
    if p < 0.001:
        m, e = f"{p:.1e}".split("e")
        return f"p = {m} \u00d7 10" + str(int(e)).translate(SUP)
    return f"p = {p:.3f}"


CC, CCS = class_contrast("random"), class_contrast("scaffold")


# ------------------------------------------------------------------- docx shell
doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Times New Roman", Pt(11)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.5


def H(text, level=1):
    h = doc.add_heading(text, level=level)
    for r in h.runs:
        r.font.color.rgb = RGBColor(0, 0, 0)
        r.font.name = "Times New Roman"
    return h


def p(text, bold_lead=None, italic=False):
    q = doc.add_paragraph()
    q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_lead:
        r = q.add_run(bold_lead)
        r.bold = True
    r = q.add_run(text)
    r.italic = italic
    return q


def table(df, caption, widths=None):
    p(caption, bold_lead="")
    t = doc.add_table(rows=1, cols=len(df.columns))
    t.style = "Light Grid Accent 1"
    for j, c in enumerate(df.columns):
        cell = t.rows[0].cells[j]
        cell.text = str(c)
        for r in cell.paragraphs[0].runs:
            r.bold = True
            r.font.size = Pt(9)
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].text = str(v)
            for r in cells[j].paragraphs[0].runs:
                r.font.size = Pt(9)
    doc.add_paragraph()
    return t


# ===================================================================== FRONT
ti = doc.add_paragraph()
r = ti.add_run("Does deep learning pay off for human liver microsomal stability "
               "prediction? A benchmark of eight model families under equal "
               "tuning budgets")
r.bold = True
r.font.size = Pt(15)

p("Pei-Hua Wang\u00b9, Yue-Chen Jhong\u00b2, Jia-Cheng Hong\u00b2, Bo-Han Su\u00b3, "
  "Yufeng Jane Tseng\u00b9\u002c\u00b2\u002c*")
p("\u00b9 Graduate Institute of Biomedical Electronics and Bioinformatics, "
  "National Taiwan University, Taipei, Taiwan")
p("\u00b2 Department of Computer Science and Information Engineering, "
  "National Taiwan University, Taipei, Taiwan")
p("\u00b3 Yoda Therapeutics Inc., Taipei, Taiwan")
p("* Correspondence: Yufeng Jane Tseng, yjtseng@csie.ntu.edu.tw")

H("Abstract", 1)
p(f"Human liver microsomal (HLM) stability is among the most frequently "
  f"modelled ADME endpoints, and the field has moved steadily from classical "
  f"machine learning to graph neural networks and pretrained chemical language "
  f"models. Whether that move buys accuracy has rarely been tested with the "
  f"tuning budget held constant, and almost never priced in compute.",
  bold_lead="Background. ")
p(f"We re-curated {N_STRICT:,} compounds from ChEMBL_37 through {len(FUN)} "
  f"pre-declared steps with a per-record audit trail, and benchmarked eight "
  f"model families spanning the classical-to-deep gradient under an identical "
  f"120-second hyperparameter search per family per fold: {len(ORDER)} families "
  f"\u00d7 2 split regimes \u00d7 5\u00d75 cross-validation = 400 fits on one "
  f"NVIDIA L4 ({GPU_H:.1f} GPU-hours). Classical models won in domain "
  f"(mean r\u00b2 {CLS_R:.3f} vs {DEEP_R:.3f}; paired difference "
  f"{CC[0]:+.3f}, 95% CI +{CC[1]:.3f} to +{CC[2]:.3f}, {pfmt(CC[3])} over "
  f"{CC[4]} folds), and the "
  f"{TR_SPREAD:.0f}-fold spread in configurations the same budget bought did "
  f"not predict accuracy (\u03c1 = {TRIAL_RHO.statistic:+.2f}, "
  f"{pfmt(TRIAL_RHO.pvalue)}). All eight families mispredicted the same "
  f"compounds (mean residual correlation {RES_MEAN:.2f}), and the best r\u00b2 "
  f"reached {PCT_CEIL:.0f}% of a measurement ceiling of {CEIL_R2:.3f} estimated "
  f"from replicate assays. Learning curves over {N_MIN}\u2013{N_MAX:,} training "
  f"compounds showed every family still improving but no deep family improving "
  f"faster ({SLOPE_C:.4f} vs {SLOPE_D:.4f} r\u00b2 per doubling, "
  f"{pfmt(SLOPE_P)}). On an external set of {len(NC)} NCATS compounds lying "
  f"almost entirely outside the training applicability domain, the ranking "
  f"inverted: deep models led classical ones by {EXT_D_SP:+.3f} Spearman "
  f"\u03c1 (95% CI +{EXT_D_SP_LO:.3f} to +{EXT_D_SP_HI:.3f}), and ChemBERTa "
  f"moved from last in domain to first out of domain.", bold_lead="Results. ")
p(f"On this endpoint, deep learning does not buy in-domain accuracy at equal "
  f"tuning cost and will not do so at the data scales now available; the shared "
  f"residual structure shows the limit is the assay and the endpoint, not the "
  f"architecture. It does buy out-of-domain robustness, and the benefit tracks "
  f"the generality of the molecular representation rather than model class. "
  f"Because an internal split \u2014 random or scaffold \u2014 ranks the "
  f"families in almost the opposite order to a genuinely external set "
  f"(\u03c1 = {RANK_RHO:+.2f} and {RANK_RHO_SCF:+.2f}), a single internal "
  f"partition is not sufficient evidence for choosing a model class.",
  bold_lead="Conclusions. ")
p("Keywords: metabolic stability; human liver microsomes; ADME; QSAR; deep "
  "learning; graph neural network; chemical language model; benchmark; "
  "applicability domain; external validation; compute cost", italic=True)

# ===================================================================== BACKGROUND
H("Background", 1)
p("Metabolic stability in human liver microsomes determines whether a compound "
  "survives long enough to reach its target, and it is measured early and often. "
  "The resulting public data make HLM half-life one of the most frequently "
  "modelled ADME endpoints, and modelling practice has followed the wider field "
  "from fingerprint-based regressors to message-passing graph networks and, more "
  "recently, to transformers pretrained on tens of millions of molecules.")
p("The premise of that migration is that a learned representation should beat a "
  "fixed one. Testing the premise requires three things that are rarely present "
  "together. First, the tuning budget must be equal: a deep model given one "
  "configuration and a gradient-boosted tree given a thousand are not being "
  "compared, they are being ranked by how much search each received. Second, the "
  "comparison needs a stated uncertainty, because differences in r\u00b2 of a "
  "few hundredths on a few hundred test compounds are within fold-to-fold noise. "
  "Third, the comparison needs a ceiling: an endpoint measured with a two-fold "
  "spread between laboratories cannot be predicted to arbitrary precision, and a "
  "model that reaches that spread has finished, whatever its architecture.")
p("A fourth requirement is less often stated. The chemistry a model will meet in "
  "use is rarely the chemistry it was fitted to, and the two internal "
  "partitions in common use \u2014 random and Bemis\u2013Murcko scaffold \u2014 "
  "both resample the same chemical space. Whether either predicts performance on "
  "a new region is an empirical question that an internal benchmark cannot "
  "answer about itself.")
p(f"We address all four here. We re-curated the ChEMBL HLM half-life data under "
  f"a pre-declared protocol with a per-record removal log, estimated a "
  f"measurement ceiling from compounds assayed more than once, and benchmarked "
  f"eight model families under an identical wall-clock tuning budget with "
  f"repeated cross-validation and paired confidence intervals, following the "
  f"method-comparison protocol of Ash et al. [1]. We then asked the two "
  f"questions an in-domain benchmark leaves open: whether more data would change "
  f"the verdict, and whether the verdict survives a move to a different chemical "
  f"region. The answers point in opposite directions, and that is the result.")


# ===================================================================== RESULTS
H("Results", 1)

H("A re-curated dataset with an audit trail, and what its assays do not report", 2)
p(f"Starting from {int(FUN.removed.iloc[0] + FUN.remaining.iloc[0]):,} ChEMBL_37 "
  f"half-life records, {len(FUN)} pre-declared steps (R1\u2013R19, Table 1) "
  f"yielded {N_STRICT:,} compounds under a strict substrate-concentration window "
  f"and {N_PERM:,} under a permissive one. Every removed record is listed with "
  f"its step and reason in Additional file 2, so any step can be reversed by a "
  f"reader who disagrees with it. Three choices are worth naming. Censored "
  f"records \u2014 those reported as greater-than or less-than \u2014 were "
  f"dropped rather than imputed ({int(FUN[FUN.step=='R6'].removed.iloc[0]):,} "
  f"records). Replicates of the same parent structure were averaged, but only "
  f"after discarding parents whose replicates disagreed by more than 15 minutes. "
  f"And one assay was removed under a rule declared before it was examined. "
  f"{PV.degenerate_assay} is a patent-derived set of "
  f"{int(PV.degenerate_n)} molecules carrying only "
  f"{int(PV.degenerate_values)} distinct half-life values; "
  f"{int(FUN[FUN.step=='R19'].removed.iloc[0])} of its compounds survived the "
  f"preceding steps and were removed at R19, which discards any assay "
  f"contributing at least 10 compounds but no more than 3 distinct values. "
  f"Retaining such an assay lets a model score well by recognising its "
  f"members rather than by predicting metabolism.")
p(f"The provenance audit answers a question raised in review. The "
  f"{int(PV.n_compounds):,} compounds come from {int(PV.n_assays)} distinct "
  f"assays reported in {int(PV.n_documents)} publications between "
  f"{int(PV.year_min)} and {int(PV.year_max)}. Not one of those assays "
  f"mentions albumin, bovine serum albumin or human serum albumin in its "
  f"description, and not one reports a microsomal protein concentration. "
  f"Incubation time is given for {int(PV.n_incubation)} assays "
  f"({PV.pct_incubation:.1f}%). Substrate concentration is stated for "
  f"{int(PV.n_substrate)} ({PV.pct_substrate:.1f}%), but that figure is an "
  f"artefact of the strict window, which admits only records whose "
  f"concentration is both stated and within 0.1\u20133.0 \u00b5M; across the "
  f"{int(PV.pool_assays):,} human liver microsomal assays available before "
  f"that filter, only {int(PV.pool_substrate)} ({PV.pct_pool_substrate:.1f}%) "
  f"state it. Any model fitted to this endpoint therefore learns across an "
  f"unmeasured spread of protocols, and that is a property of the public data "
  f"rather than of the curation.")

p(f"The resulting set is chemically broad but structurally sparse: "
  f"{SCF.n_scaffolds.max():,} Bemis\u2013Murcko scaffolds over {N_STRICT:,} "
  f"compounds, with "
  f"{int(SCF[SCF.cumulative_fraction>=0.5].iloc[0].n_scaffolds)} scaffolds "
  f"covering half the set (Fig. 1). Half-lives are short \u2014 median "
  f"{DS.t_half_hr.median()*60:.0f} minutes, with "
  f"{100*(DS.t_half_hr<0.5).mean():.0f}% of compounds unstable below 0.5 h. "
  f"No single physicochemical property explains the endpoint: the strongest "
  f"Spearman correlation is "
  f"{PTC.reindex(PTC.spearman_rho.abs().sort_values(ascending=False).index).iloc[0].spearman_rho:+.3f} "
  f"(hydrogen-bond donors), and the largest \u03c1\u00b2 of any of the ten "
  f"properties tested is {100*(PTC.spearman_rho**2).max():.2f}%.")

H("A measurement ceiling estimated from the data itself", 2)
p(f"Before comparing models it is worth knowing what perfect would mean. "
  f"{int(CEIL.n_multi_assay_compounds)} compounds in the curated set were "
  f"measured in more than one independent HLM assay. The standard deviation of "
  f"their between-assay differences gives \u03c3 = {SIGMA:.3f} ln-units, which "
  f"against the target variance of {CEIL.var_target:.3f} implies a maximum "
  f"attainable r\u00b2 of {CEIL_R2:.3f}. The median replicate pair differs by "
  f"only {CEIL.median_fold_diff:.2f}-fold, but {CEIL.pct_over_3fold:.1f}% of "
  f"pairs differ by more than three-fold: the endpoint is reproducible for most "
  f"compounds and badly irreproducible for a minority. The best model we fitted "
  f"reaches {BEST:.3f}, or {PCT_CEIL:.0f}% of that ceiling (Fig. 2a).")

H("With equal tuning budgets, classical models win in domain", 2)
p(f"Each of the eight families received an identical 120-second Optuna search "
  f"per family per fold, with the configuration chosen on a validation "
  f"partition disjoint from the test fold, and the final model refitted on "
  f"train plus validation. The budget was honoured: the mean ratio of consumed "
  f"to allotted tuning time was {B.budget_overrun.mean():.3f}, and the worst "
  f"family {B.budget_overrun.max():.3f}. All 400 fits ran on a single NVIDIA L4, "
  f"so every timing is on one reference machine.")
p(f"Under the random split the ordering is {', '.join(ORDER[:3])} at the top and "
  f"{', '.join(ORDER[-3:])} at the bottom (Table 2, Fig. 2a). Averaged over "
  f"classes, classical models reach r\u00b2 {CLS_R:.3f} against {DEEP_R:.3f} for "
  f"deep ones, a fold-paired difference of {CC[0]:+.3f} "
  f"(95% CI +{CC[1]:.3f} to +{CC[2]:.3f}, {pfmt(CC[3])}); under the scaffold "
  f"split the same contrast is {CCS[0]:+.3f} (+{CCS[1]:.3f} to +{CCS[2]:.3f}). The paired contrasts are small but consistent: the best classical "
  f"model exceeds the best deep model by {pr('random','MLP')[0]:+.3f} "
  f"(95% CI +{pr('random','MLP')[1]:.3f} to +{pr('random','MLP')[2]:.3f}, "
  f"{pfmt(pr('random','MLP')[3])}, 25 paired folds), and exceeds ChemBERTa by "
  f"{pr('random','ChemBERTa')[0]:+.3f} "
  f"(+{pr('random','ChemBERTa')[1]:.3f} to +{pr('random','ChemBERTa')[2]:.3f}). "
  f"The scaffold split lowers every family by a similar amount "
  f"({PEN_LO:.3f} to {PEN_HI:.3f} r\u00b2; deep mean "
  f"{B.loc[DEEP].scaffold_penalty.mean():.3f}, classical mean "
  f"{B.loc[CLS].scaffold_penalty.mean():.3f}), so there is no evidence here that "
  f"deep models degrade more gracefully when scaffolds are held out.")
p(f"The equal budget bought very unequal search. In 120 seconds k-NN completed "
  f"{B.loc['kNN','trials_mean']:.0f} \u00b1 {B.loc['kNN','trials_sd']:.0f} "
  f"configurations and ChemBERTa {B.loc['ChemBERTa','trials_mean']:.1f} \u00b1 "
  f"{B.loc['ChemBERTa','trials_sd']:.1f}, a {TR_SPREAD:.0f}-fold spread "
  f"(Table 2). That spread does not predict accuracy "
  f"(\u03c1 = {TRIAL_RHO.statistic:+.2f}, {pfmt(TRIAL_RHO.pvalue)}, n = 8): "
  f"k-NN searched the most and placed {ORDER.index('kNN')+1}th. The deep "
  f"families' disadvantage in domain is therefore not an artefact of being "
  f"given fewer chances to find a good configuration \u2014 a point raised in "
  f"review, and one the design was built to answer.")

H("All eight families fail on the same compounds", 2)
p(f"If architecture were the limiting factor, different inductive biases should "
  f"produce different mistakes. They do not. Averaging each compound's residual "
  f"over the five repeats of the random split and correlating across families "
  f"gives a mean off-diagonal Pearson correlation of {RES_MEAN:.2f}, ranging "
  f"from {RES_MIN:.2f} to {RES_MAX:.2f} over all {len(cv)} pairs and covering "
  f"all {N_STRICT:,} compounds (Fig. 2c). Agreement is {RES_CC:.2f} within the "
  f"classical families, {RES_DD:.2f} within the deep ones and {RES_CD:.2f} "
  f"across the divide: a pretrained transformer and a nearest-neighbour "
  f"regressor are wrong about nearly the same molecules.")
p(f"Two covariates explain part of that shared error. Accuracy improves "
  f"monotonically with proximity to the training set, from a mean absolute "
  f"error of {AD_LO:.3f} ln-units for the {AD_LO_N} compounds whose nearest "
  f"training neighbour has Tanimoto \u2264 0.3 to {AD_HI:.3f} for the "
  f"{AD_HI_N:,} compounds above 0.8 (Spearman {AD_RHO:+.3f}); but even the most "
  f"in-domain compounds carry {AD_HI:.3f} ln-units of error, so the "
  f"applicability domain is a partial explanation at best. Error is also "
  f"U-shaped in the target (Fig. 2d), rising from {D_MIN:.3f} ln-units "
  f"mid-range to {D_LO:.3f} in the fastest decile and {D_HI:.3f} in the "
  f"slowest, a factor of {D_RATIO:.1f}. The two extremes are where a medicinal "
  f"chemist actually needs a prediction, and they are where every model is "
  f"least reliable.")

H("More data will not reverse the in-domain result", 2)
p(f"We refitted all eight families at five training-set sizes from {N_MIN} to "
  f"{N_MAX:,} compounds on the permissive dataset, with each family's "
  f"hyperparameters frozen from the median-performing fold of the main "
  f"benchmark. Freezing is deliberate: re-tuning at every size would confound "
  f"'more data helps the model' with 'more data makes the search easier'. "
  f"Every family is still gaining at the largest size (Fig. 3a), so the dataset "
  f"is not saturated.")
p(f"The slopes, however, do not favour depth. Classical families gain "
  f"{SLOPE_C:.4f} r\u00b2 per doubling of n against {SLOPE_D:.4f} for deep "
  f"families ({pfmt(SLOPE_P)}, Welch test over 4 + 4 families; Fig. 3b), and "
  f"ChemBERTa has the shallowest slope of all at "
  f"{LC[LC.family=='ChemBERTa'].slope.iloc[0]:.4f}. The best classical model is "
  f"top at every size, from {LC[LC.family=='SVR'].r2_smallest.iloc[0]:.3f} at "
  f"n = {N_MIN} to {LC[LC.family=='SVR'].r2_largest.iloc[0]:.3f} at "
  f"n = {N_MAX:,}. On the trajectory measured here, no deep family overtakes the "
  f"best classical one at any dataset size this endpoint is likely to reach.")

H("Out of domain, the ranking inverts", 2)
p(f"We then tested all eight families, refitted once on the full curated set "
  f"with their frozen configurations, against {len(NC)} compounds from the NCATS "
  f"HLM screen (PubChem AID 1963597), standardised through the same pipeline. "
  f"This set is not a harder split of the same chemistry: its median "
  f"nearest-neighbour Tanimoto to the training set is "
  f"{NC.nn_tanimoto.median():.3f} and {100*(NC.nn_tanimoto<0.4).mean():.0f}% of "
  f"its compounds fall below 0.4, so predicting it is extrapolation. "
  f"{NC_CEN} compounds ({100*NC.censored.mean():.1f}%) are right-censored at the "
  f"120-minute assay ceiling; we kept and flagged them rather than discarding "
  f"the stable half of the set, and report rank-based metrics that tolerate the "
  f"resulting ties.")
p(f"The ordering reverses (Table 3, Fig. 4). ChemBERTa, last of eight in domain, "
  f"is first out of domain with Spearman \u03c1 = "
  f"{XB.loc['ChemBERTa','spearman']:.3f} "
  f"(95% CI {XB.loc['ChemBERTa','spearman_lo']:.3f}\u2013"
  f"{XB.loc['ChemBERTa','spearman_hi']:.3f}) and AUC "
  f"{XB.loc['ChemBERTa','auc']:.3f} at the censoring threshold; k-NN is last at "
  f"\u03c1 = {XB.loc['kNN','spearman']:.3f}. Over 2,000 paired bootstrap "
  f"resamples of the {len(NC)} compounds, deep families lead classical ones by "
  f"{EXT_D_SP:+.3f} Spearman (95% CI +{EXT_D_SP_LO:.3f} to +{EXT_D_SP_HI:.3f}) "
  f"and {EXT_D_AU:+.3f} AUC (+{EXT_D_AU_LO:.3f} to +{EXT_D_AU_HI:.3f}); "
  f"ChemBERTa alone exceeds the best classical model by {CB_SVR_SP:+.3f} "
  f"Spearman (+{CB_SVR_SP_LO:.3f} to +{CB_SVR_SP_HI:.3f}).")
p(f"The in-domain ranking does not merely fail to predict the external one, it "
  f"anti-correlates with it (\u03c1 = {RANK_RHO:+.2f} over the eight families). "
  f"The scaffold split, often used as a proxy for generalisation, does no better "
  f"(\u03c1 = {RANK_RHO_SCF:+.2f}): it ranks the families almost exactly as the "
  f"random split does, and therefore inherits the same error. What does track "
  f"the external result is the generality of the molecular representation. Mean "
  f"external \u03c1 is {REP.loc['ecfp4','ext']:.3f} for the five ECFP4-based "
  f"families, {REP.loc['graph','ext']:.3f} for the two graph networks and "
  f"{REP.loc['smiles','ext']:.3f} for the pretrained chemical language model, "
  f"while the in-domain r\u00b2 runs the other way "
  f"({REP.loc['ecfp4','intl']:.3f}, {REP.loc['graph','intl']:.3f}, "
  f"{REP.loc['smiles','intl']:.3f}). Within the fingerprint group the purely "
  f"local method fares worst, as expected when the test chemistry lies outside "
  f"the fingerprint neighbourhood.")
p(f"Metric choice is load-bearing even inside the external set. All eight "
  f"families have negative r\u00b2 on the {len(NC)-NC_CEN} uncensored compounds "
  f"and all under-predict stability (bias "
  f"{MX.bias_ln.min():.2f} to {MX.bias_ln.max():.2f} ln-units), yet their rank "
  f"correlations are positive and well separated. Reporting r\u00b2 alone would "
  f"have recorded total failure for every family and hidden the inversion "
  f"entirely; and on r\u00b2 the winner is a classical model "
  f"({MX.r2_uncensored.idxmax()}, {MX.r2_uncensored.max():.3f}) rather than "
  f"ChemBERTa ({MX.loc['ChemBERTa','r2_uncensored']:.3f}).")

H("What the accuracy costs", 2)
p(f"Training cost separates the families far more sharply than accuracy does. "
  f"On eight CPU cores, one fit costs "
  f"{TIM.loc['MLP','fit_s_mean']:.0f} s for the multilayer perceptron and "
  f"{TIM.loc['ChemBERTa','fit_s_mean']:.0f} s for ChemBERTa, a factor of "
  f"{TIM.loc['ChemBERTa','fit_s_mean']/TIM.loc['MLP','fit_s_mean']:.0f}. "
  f"On the L4 the same fits take {GPU.loc['MLP','gpu_fit_s']:.1f} s and "
  f"{GPU.loc['ChemBERTa','gpu_fit_s']:.1f} s, a factor of only "
  f"{GPU.loc['ChemBERTa','gpu_fit_s']/GPU.loc['MLP','gpu_fit_s']:.1f} "
  f"(Table 4). Per-family speed-ups range from "
  f"{GPU.speedup.min():.1f}\u00d7 to {GPU.speedup.max():.1f}\u00d7 and track how "
  f"well each model parallelises rather than how deep it is. The whole "
  f"400-combination benchmark cost {GPU_H:.1f} GPU-hours, about "
  f"US${GPU_USD:.0f} at the on-demand price of US${L4_USD_PER_H:.2f} per hour: the experiment is cheap, and the reason to "
  f"prefer one family over another is not its training bill.")


# ===================================================================== DISCUSSION
H("Discussion", 1)
p(f"Two results here point in opposite directions, and the tension between them "
  f"is the finding. In domain, with tuning held equal and uncertainty reported, "
  f"classical machine learning beats every deep model we tested, and the margin "
  f"\u2014 {CC[0]:+.3f} r\u00b2 \u2014 is small but reproducible "
  f"across 25 paired folds. Out of domain, the same models in the same "
  f"configurations reverse their order, and the reversal is larger than the "
  f"in-domain gap it contradicts.")
p(f"The residual analysis explains why the in-domain contest is so tight. With "
  f"a mean residual correlation of {RES_MEAN:.2f}, the eight families are not "
  f"really competing to model different things; they are converging on the same "
  f"predictable component of the endpoint and failing on the same unpredictable "
  f"remainder. The measurement ceiling tells us how large that remainder is: at "
  f"{CEIL_R2:.3f}, with the best model at {PCT_CEIL:.0f}% of it, most of what is "
  f"left is assay noise rather than unexploited structure\u2013activity signal. "
  f"An architecture that captured chemistry better would have to show it "
  f"somewhere other than in-domain r\u00b2, because in-domain r\u00b2 is nearly "
  f"exhausted.")
p(f"That is what the external set provides. The ordering there follows "
  f"representation generality \u2014 fixed fingerprints, then learned graph "
  f"embeddings, then a transformer pretrained on tens of millions of molecules "
  f"\u2014 which is a mechanistic account rather than a correlation across "
  f"eight points. A fingerprint-based model asked about chemistry with a median "
  f"nearest-neighbour Tanimoto of {NC.nn_tanimoto.median():.2f} is being asked "
  f"to extrapolate in a space where its features are uninformative, and the "
  f"purely local method fails hardest, exactly as that account predicts. "
  f"Pretraining is supposed to buy coverage of chemistry the labelled set does "
  f"not contain; here it demonstrably does, and only here.")
p("The methodological consequence is uncomfortable for standard practice. "
  "Scaffold splitting is widely treated as a stand-in for prospective "
  "generalisation, yet in this study it ranked the families essentially as the "
  "random split did and therefore reproduced the random split's error about "
  "which family transfers. A scaffold split makes interpolation harder; it does "
  "not make it extrapolation. If the question is which model class to deploy on "
  "chemistry unlike the training set, neither internal partition answers it, and "
  "an external set from a different source is not an optional robustness check "
  "but the only part of the evaluation that addresses the question.")
p("The practical reading for an ADME modelling group is therefore conditional "
  "rather than universal. For triage within a familiar series, a tuned "
  "support-vector or tree-based model on ECFP4 is the rational choice: it is "
  "more accurate in domain, trains in seconds, and needs no accelerator. For "
  "scoring compounds from an unfamiliar region \u2014 a new series, an external "
  "library, a collaborator's set \u2014 the pretrained model ranks better, and "
  "its cost on a modern GPU is no longer prohibitive. The two conclusions are "
  "not in conflict once the evaluation distinguishes the two situations.")
p(f"Several limitations bound these claims. The endpoint is half-life rather "
  f"than intrinsic clearance; Esaki et al. [2], whose curation protocol we "
  f"adapted, curated CL\u1d62\u2099\u209c and argue that half-life depends on "
  f"experimental conditions while CL\u1d62\u2099\u209c is normalised and "
  f"therefore the more suitable modelling target. We used half-life because it "
  f"is what the public HLM records predominantly report, and the unreported "
  f"protein and substrate concentrations documented above are precisely the "
  f"conditions that normalisation would absorb. The learning-curve "
  f"hyperparameters were tuned on the strict dataset and transferred to the "
  f"larger permissive one, which risks understating every family's attainable "
  f"slope, though it does so symmetrically. Censoring is endemic to this "
  f"endpoint and appears at both ends \u2014 a one-minute floor in the "
  f"degenerate ChEMBL assay we removed, a 120-minute ceiling in "
  f"{100*NC.censored.mean():.0f}% of the NCATS set \u2014 and our handling "
  f"differs between them, by exclusion in one case and by rank-based metrics in "
  f"the other. Finally, the inversion is demonstrated on one external set, one "
  f"endpoint and one pretrained model; it is a result to replicate, not yet a "
  f"general law.")

H("Conclusions", 1)
p(f"Under equal tuning budgets, deep learning does not improve in-domain "
  f"prediction of human liver microsomal half-life, and learning curves over "
  f"{N_MIN}\u2013{N_MAX:,} training compounds give no indication that more data "
  f"would change this. The shared residual structure across all eight families, "
  f"together with a measurement ceiling of {CEIL_R2:.3f} that the best model "
  f"already approaches to {PCT_CEIL:.0f}%, locates the limit in the assay and "
  f"the endpoint rather than in the model. On chemistry outside the training "
  f"applicability domain the conclusion reverses, deep models lead by "
  f"{EXT_D_SP:+.3f} Spearman \u03c1, and the advantage follows the generality of "
  f"the molecular representation. Because random and scaffold splits both rank "
  f"the families in close to the opposite order from a genuinely external set, "
  f"we recommend that comparisons of model classes for ADME endpoints report an "
  f"external set from an independent source, an equal-budget tuning protocol, "
  f"paired uncertainty, and an estimated measurement ceiling; all four are "
  f"inexpensive, and together they change the answer.")

# ===================================================================== METHODS
H("Methods", 1)

H("Data curation", 2)
p(f"Half-life records were extracted from ChEMBL_37 [3] and filtered through "
  f"{len(FUN)} steps (Table 1), adapted from the protocol of Esaki et al. [2] "
  f"and renumbered R1\u2013R19 in execution order. Structures were standardised "
  f"with RDKit [4] using Cleanup, LargestFragmentChooser and Uncharger in that "
  f"order; parents containing metals were discarded, and parents still carrying "
  f"formal charge after uncharging were discarded. Duplicate parent structures "
  f"with identical values were collapsed; remaining replicates were averaged "
  f"only when their spread was within 15 minutes. An assay was declared "
  f"degenerate, and removed, if it contributed at least 10 compounds but no "
  f"more than 3 distinct half-life values. The strict dataset restricts "
  f"substrate concentration to 0.1\u20133.0 \u00b5M; the permissive dataset "
  f"omits that restriction and is used only for the learning curves. A "
  f"per-record removal log naming the step and reason for every excluded record "
  f"is provided as Additional file 2.")

H("Splits and the comparison protocol", 2)
p("Following Ash et al. [1], no compounds were held out. Five repeats of "
  "five-fold cross-validation were generated for each of two regimes, random "
  "and Bemis\u2013Murcko scaffold [5], so that every compound appears in exactly "
  "one test fold per repeat and regime. Within each training partition a "
  "further 20% was reserved as a validation set for hyperparameter selection "
  "and, for the deep families, early stopping; the final model for each fold was "
  "refitted on training plus validation. Test folds were never used for model "
  "or hyperparameter selection, no seed was optimised, and no outliers were "
  "removed at any point. Family comparisons are paired by fold and reported as "
  "mean differences with 95% confidence intervals from the paired t "
  "distribution over the 25 folds of a regime.")

H("Model families and representations", 2)
p("Eight families span the classical-to-deep gradient. k-nearest neighbours, "
  "random forest [6], LightGBM [7], support-vector regression and a multilayer "
  "perceptron operate on 2,048-bit ECFP4 fingerprints [8] computed with RDKit. "
  "A graph convolutional network [9] and a directed message-passing neural "
  "network [10] operate on molecular graphs with 79-dimensional atom features. "
  "ChemBERTa (DeepChem/ChemBERTa-77M-MTR) [11] operates on SMILES; the '77M' in "
  "its name refers to the size of its pretraining corpus, not its parameter "
  "count, which is 3.4 M over 3 layers with hidden dimension 384. Classical "
  "models use scikit-learn [12]; deep models use PyTorch [13]. The modelling "
  "target throughout is the natural logarithm of half-life in hours.")

H("Equal-budget hyperparameter search", 2)
p("Every family received an identical wall-clock budget of 120 s of Optuna [14] "
  "search per family per fold, with a tree-structured Parzen estimator and the "
  "validation RMSE as objective. Because Optuna's timeout stops new trials but "
  "cannot interrupt a running fit, a budget declared this way can be overrun by "
  "a family whose single fit is long; the number of boosting rounds for "
  "LightGBM was therefore fixed and controlled by early stopping on the "
  "validation partition rather than searched, which brought the worst-case "
  "overrun to within 3% for every family. The number of configurations each "
  "family completed is reported as a result rather than equalised, since "
  "equalising trials instead of time would hand the slow families an "
  "unbounded compute advantage.")

H("Learning curves and external validation", 2)
p(f"Learning curves were run on the permissive dataset at fractions 0.1, 0.2, "
  f"0.4, 0.7 and 1.0 of each training partition ({N_MIN}\u2013{N_MAX:,} "
  f"compounds) over five folds, with each family's hyperparameters frozen at the "
  f"configuration selected on the median-performing fold of the main benchmark. "
  f"Slopes were fitted per fold as the regression of r\u00b2 on log\u2082 n and "
  f"summarised across folds. The external set comprises {len(NC)} compounds from "
  f"PubChem AID 1963597 [15], standardised through the identical pipeline; "
  f"{N_OVERLAP} compounds also present in the training set "
  f"were removed. Models were refitted once on the full curated set with frozen "
  f"configurations and applied to the external set. Primary metrics are "
  f"Spearman \u03c1 over all {len(NC)} compounds and the area under the ROC "
  f"curve for the censored-versus-uncensored contrast at the 120-minute assay "
  f"ceiling; r\u00b2 and RMSE on the {len(NC)-NC_CEN} uncensored compounds are "
  f"reported as secondary, with their selection bias stated. Confidence "
  f"intervals come from 2,000 bootstrap resamples of the compounds, with one "
  f"resample index shared by all families so that between-family differences "
  f"are paired.")

H("Measurement ceiling", 2)
p(f"Compounds measured in more than one independent HLM assay before "
  f"replicate averaging were identified ({int(CEIL.n_multi_assay_compounds)} "
  f"compounds). Writing \u03c3\u00b2 for the variance of their between-assay "
  f"differences halved, the maximum attainable coefficient of determination is "
  f"1 \u2212 \u03c3\u00b2/Var(y). This ceiling is specific to a dataset: an "
  f"earlier estimate of 0.534 computed on a differently curated set does not "
  f"transfer and is superseded by the value reported here.")

H("Compute environment", 2)
p(f"All 400 benchmark combinations, the learning curves and the external "
  f"validation ran on Google Cloud g2-standard-8 instances (8 vCPU, 32 GB, one "
  f"NVIDIA L4) in us-central1, under a two-hour maximum run duration, with "
  f"results checkpointed to Cloud Storage after every combination so that the "
  f"campaign could be resumed across instances. Total cost was {GPU_H:.1f} "
  f"GPU-hours for the main benchmark. CPU reference timings were measured on an "
  f"8-core allocation of an Apple M-series laptop.")


# ===================================================================== TABLES
doc.add_page_break()
H("Tables", 1)

T1 = FUN[["step", "scope", "criterion", "removed", "remaining"]].copy()
T1.columns = ["Step", "Scope", "Criterion", "Removed", "Remaining"]
T1["Removed"] = T1["Removed"].map("{:,}".format)
T1["Remaining"] = T1["Remaining"].map("{:,}".format)
table(T1, f"Table 1. Curation of the strict dataset, ChEMBL_37 to "
          f"{N_STRICT:,} compounds. Scope indicates whether a criterion is "
          f"applied per record, per structure or per compound. The permissive "
          f"dataset differs only at the substrate-concentration step and "
          f"retains {N_PERM:,} compounds.")

T2 = B.loc[ORDER].reset_index()[
    ["family", "kind", "representation", "r2_random", "r2_random_sd",
     "r2_scaffold", "r2_scaffold_sd", "scaffold_penalty", "trials_mean",
     "trials_sd", "total_s"]].copy()
T2.columns = ["Family", "Class", "Representation", "r2 random", "sd",
              "r2 scaffold", "sd ", "Penalty", "Configs", "sd  ", "Time (s)"]
for c in ["r2 random", "sd", "r2 scaffold", "sd ", "Penalty"]:
    T2[c] = T2[c].map("{:.3f}".format)
for c in ["Configs", "sd  ", "Time (s)"]:
    T2[c] = T2[c].map("{:.1f}".format)
table(T2, "Table 2. In-domain accuracy under an identical 120-second tuning "
          "budget per family per fold. Values are means over 25 folds "
          "(5 repeats x 5 folds); sd is the between-fold standard deviation. "
          "Penalty is the drop from the random to the scaffold split. Configs "
          "is the number of hyperparameter configurations completed within the "
          "budget. Time is the mean total per fold, tuning plus final fit.")

T3 = MX.reset_index()[["family", "kind", "rank_internal", "r2_random",
                       "rank_external", "spearman_all", "auc_ceiling",
                       "r2_uncensored", "rank_shift"]].copy()
T3 = T3.sort_values("rank_internal")
T3.columns = ["Family", "Class", "Rank in", "r2 internal", "Rank ext",
              "Spearman ext", "AUC ext", "r2 uncens.", "Shift"]
for c in ["r2 internal", "Spearman ext", "AUC ext", "r2 uncens."]:
    T3[c] = T3[c].map("{:+.3f}".format)
table(T3, f"Table 3. Internal versus external ranking. Internal values are "
          f"from the random split of the 5x5 cross-validation; external values "
          f"are on {len(NC)} NCATS compounds. Shift is the change in rank, "
          f"positive meaning a family ranks better out of domain. Spearman "
          f"\u03c1 over all compounds and AUC at the 120-minute ceiling are the "
          f"primary metrics; r\u00b2 on the {len(NC)-NC_CEN} uncensored "
          f"compounds is secondary and negative for every family.")

T4 = GPU.reset_index()[["family", "cpu_fit_s", "gpu_fit_s", "speedup",
                        "cpu_epochs", "gpu_epochs"]].copy()
T4.columns = ["Family", "CPU fit (s)", "L4 fit (s)", "Speed-up",
              "CPU epochs", "L4 epochs"]
for c in ["CPU fit (s)", "L4 fit (s)", "Speed-up"]:
    T4[c] = T4[c].map("{:.1f}".format)
table(T4, "Table 4. Training cost of the deep families, one fold of the strict "
          "dataset. CPU is an 8-core allocation; L4 is one NVIDIA L4 on a "
          "g2-standard-8. Speed-up tracks how well each model parallelises "
          "rather than its depth.")

# ===================================================================== FIGURES
doc.add_page_break()
H("Figure legends", 1)
p("Characterisation of the curated dataset. Distribution of the modelling "
  "target, physicochemical property ranges, scaffold coverage, and the "
  "relationship between individual properties and half-life.",
  bold_lead="Fig. 1  ")
p(f"In-domain benchmark. (a) Test r\u00b2 by family for the random and "
  f"scaffold splits with 95% confidence intervals over 25 folds; the dashed "
  f"line is the measurement ceiling of {CEIL_R2:.3f} estimated from replicate "
  f"assays. (b) Hyperparameter configurations completed within the identical "
  f"120-second budget against test r\u00b2; the "
  f"{TR_SPREAD:.0f}-fold spread in search does not predict accuracy. "
  f"(c) Pearson correlation of per-compound residuals between every pair of "
  f"families, all {N_STRICT:,} compounds. (d) Mean absolute error against "
  f"decile of the target.", bold_lead="Fig. 2  ")
p(f"Learning curves. (a) Test r\u00b2 against training-set size for all eight "
  f"families with hyperparameters frozen from the main benchmark; solid lines "
  f"classical, dashed deep. (b) r\u00b2 gained per doubling of n, with 95% "
  f"confidence intervals over five folds; dotted lines mark the classical and "
  f"deep means.", bold_lead="Fig. 3  ")
p(f"External validation on {len(NC)} NCATS compounds. (a) In-domain r\u00b2 "
  f"against external Spearman \u03c1, one point per family; the two orderings "
  f"anti-correlate. (b) External Spearman \u03c1 with 95% bootstrap confidence "
  f"intervals, coloured by molecular representation.", bold_lead="Fig. 4  ")

for n, f in [(1, "fig1_dataset_characterisation_v2_strict.png"),
             (2, "fig2_benchmark_results.png"),
             (3, "fig3_learning_curves.png"),
             (4, "fig4_external_transfer.png")]:
    path = RW / "figures" / f
    if path.exists():
        doc.add_page_break()
        p(f"Figure {n}", bold_lead="")
        doc.add_picture(str(path), width=Inches(6.4))

# ===================================================================== BACK
H("Use of large language models", 2)
p("An AI assistant (Claude, Anthropic) was used during this work to write and "
  "debug analysis code, to orchestrate the cloud benchmark runs, and to draft "
  "and revise text. All experimental design decisions, all interpretations and "
  "the final text are the authors\u2019 own; every reported number is produced "
  "by the released code and was checked against the released result files. The "
  "assistant is not an author, in line with the journal\u2019s policy.")

doc.add_page_break()
H("List of abbreviations", 1)
ABBR = [
    ("ADME", "absorption, distribution, metabolism and excretion"),
    ("AUC", "area under the receiver operating characteristic curve"),
    ("CI", "confidence interval"),
    ("CL\u1d62\u2099\u209c", "intrinsic clearance"),
    ("CV", "cross-validation"),
    ("D-MPNN", "directed message-passing neural network"),
    ("ECFP4", "extended-connectivity fingerprint, diameter 4"),
    ("GCN", "graph convolutional network"),
    ("HLM", "human liver microsomes / microsomal"),
    ("HPO", "hyperparameter optimisation"),
    ("k-NN", "k-nearest neighbours"),
    ("LGBM", "LightGBM, gradient-boosted decision trees"),
    ("MLP", "multilayer perceptron"),
    ("NCATS", "National Center for Advancing Translational Sciences"),
    ("RF", "random forest"),
    ("RMSE", "root-mean-square error"),
    ("SVR", "support-vector regression"),
    ("t\u00bd", "half-life"),
]
for a, b in ABBR:
    q = doc.add_paragraph()
    q.add_run(f"{a}  ").bold = True
    q.add_run(b)
    q.paragraph_format.space_after = Pt(2)

doc.add_page_break()
H("Declarations", 1)
p("All data, curation code, benchmark code, per-record removal logs, fold "
  "indices and per-compound predictions are available in the project "
  "repository (URL to be inserted on acceptance) and as Additional files "
  "1\u20135. The source records are from ChEMBL release 37 and PubChem AID "
  "1963597, both public and requiring no registration. Code is released under "
  "the MIT licence and derived data under CC BY 4.0.",
  bold_lead="Availability of data and materials. ")
p("The authors declare no competing interests.", bold_lead="Competing interests. ")
p("To be completed.", bold_lead="Funding. ")
p("To be completed.", bold_lead="Authors' contributions. ")

H("References", 1)
REFS = [
 "Ash JR, Wognum C, Rodr\u00edguez-P\u00e9rez R, Aldeghi M, Cheng AC, Clevert D-A, "
 "Engkvist O, Fang C, Price DJ, Hughes-Oliver JM, Walters WP. Practically "
 "significant method comparison protocols for machine learning in small "
 "molecule drug discovery. J Chem Inf Model. 2025;65:9398\u20139411. "
 "doi:10.1021/acs.jcim.5c01609",
 "Esaki T, Watanabe R, Kawashima H, Ohashi R, Natsume-Kitatani Y, Nagao C, "
 "Mizuguchi K. Data curation can improve the prediction accuracy of metabolic "
 "intrinsic clearance. Mol Inform. 2019;38:1800086. doi:10.1002/minf.201800086",
 "Zdrazil B, Felix E, Hunter F, et al. The ChEMBL database in 2023. Nucleic "
 "Acids Res. 2024;52:D1180\u2013D1192.",
 "Landrum G. RDKit: open-source cheminformatics. https://www.rdkit.org",
 "Bemis GW, Murcko MA. The properties of known drugs. 1. Molecular frameworks. "
 "J Med Chem. 1996;39:2887\u20132893.",
 "Breiman L. Random forests. Mach Learn. 2001;45:5\u201332.",
 "Ke G, Meng Q, Finley T, et al. LightGBM: a highly efficient gradient boosting "
 "decision tree. Adv Neural Inf Process Syst. 2017;30:3146\u20133154.",
 "Rogers D, Hahn M. Extended-connectivity fingerprints. J Chem Inf Model. "
 "2010;50:742\u2013754.",
 "Kipf TN, Welling M. Semi-supervised classification with graph convolutional "
 "networks. International Conference on Learning Representations; 2017.",
 "Yang K, Swanson K, Jin W, et al. Analyzing learned molecular representations "
 "for property prediction. J Chem Inf Model. 2019;59:3370\u20133388.",
 "Chithrananda S, Grand G, Ramsundar B. ChemBERTa: large-scale self-supervised "
 "pretraining for molecular property prediction. arXiv:2010.09885; 2020.",
 "Pedregosa F, Varoquaux G, Gramfort A, et al. Scikit-learn: machine learning "
 "in Python. J Mach Learn Res. 2011;12:2825\u20132830.",
 "Paszke A, Gross S, Massa F, et al. PyTorch: an imperative style, "
 "high-performance deep learning library. Adv Neural Inf Process Syst. "
 "2019;32:8024\u20138035.",
 "Akiba T, Sano S, Yanase T, Ohta T, Koyama M. Optuna: a next-generation "
 "hyperparameter optimization framework. Proceedings of the 25th ACM SIGKDD; "
 "2019. p. 2623\u20132631.",
 "Shah P, Siramshetty VB, et al. Predicting liver microsomal stability with "
 "machine learning. Pharmaceutics. 2024;16:1257. "
 "doi:10.3390/pharmaceutics16101257",
]
for i, r in enumerate(REFS, 1):
    q = doc.add_paragraph(f"{i}. {r}")
    q.paragraph_format.line_spacing = 1.15
    q.paragraph_format.space_after = Pt(4)

out = OUT / "HLM_ML_vs_DL_JCheminform.docx"
doc.save(out)
nw = sum(len(x.text.split()) for x in doc.paragraphs)
print(f"[written] {out.relative_to(RW)}  ({nw:,} words, {len(doc.paragraphs)} paragraphs)")
