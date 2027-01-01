#!/usr/bin/env python
"""Does the deep advantage on the Biogen set depend on distance from training?

Reviewer 2 asked us to separate a change of laboratory from a change of
chemistry. The Biogen set holds laboratory and protocol constant, so splitting
it by distance to the training data tests the chemistry axis on its own.

The table this writes is Table S32. It was computed interactively during the
revision and had no script; the quartile rule in particular had to be
recovered afterwards, since several plausible rules differ in how they assign
the values that sit exactly on a cut. The rule is stated explicitly here:
np.searchsorted on the three empirical quartiles with side="right", which
assigns a value equal to a cut to the stratum above it.

The bootstrap is reseeded from one stream, which reproduces the deterministic
columns exactly and the resampled ones to within the Monte Carlo error of 2,000
resamples. The documents quote this script's values.

    python src/89_biogen_distance_strata.py
        -> results/revision/revision_biogen_distance_strata.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

RW = Path(os.environ.get("HLM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(RW / "src"))
from revision_common import CLASSICAL, DEEP, FAMILIES, out_dir   # noqa: E402

N_BOOT, SEED = 2000, 20261225


def main() -> int:
    ext = pd.read_csv(RW / "data" / "HLM_biogen.csv")
    pdir = RW / "results" / "predictions_ext_biogen"
    if not pdir.exists():
        raise SystemExit(f"missing {pdir}; run vm/run_e4_biogen_external.sh first")
    P = {f: np.load(pdir / f"ext_pred_{f}.npy") for f in FAMILIES}
    y = ext["ln_t_half"].to_numpy()
    cens = ext["censored"].to_numpy().astype(bool)
    nn = ext["nn_tanimoto"].to_numpy()

    q = np.quantile(nn, [0.25, 0.50, 0.75])
    lab = np.searchsorted(q, nn, side="right")
    labels = [f"Q1 nearest (\u2264{q[0]:.3f})", f"Q2 ({q[0]:.3f}\u2013{q[1]:.3f})",
              f"Q3 ({q[1]:.3f}\u2013{q[2]:.3f})", f"Q4 farthest (>{q[2]:.3f})"]
    print(f"{len(ext)} compounds; quartile cuts {q.round(3)}")

    rng = np.random.default_rng(SEED)
    rows, draws = [], {}
    for k in range(4):
        m = lab == k
        ys = y[m]
        idx = rng.integers(0, len(ys), (N_BOOT, len(ys)))
        d = np.array([
            np.mean([st.spearmanr(ys[r], P[f][m][r]).statistic for f in DEEP])
            - np.mean([st.spearmanr(ys[r], P[f][m][r]).statistic for f in CLASSICAL])
            for r in idx])
        draws[k] = d
        rows.append({"stratum": labels[k], "n": int(m.sum()),
                     "cens_pct": 100 * cens[m].mean(),
                     "y_iqr": float(np.subtract(*np.percentile(ys, [75, 25]))),
                     "nn_mean": float(nn[m].mean()),
                     "contrast": float(d.mean()),
                     "lo": float(np.percentile(d, 2.5)),
                     "hi": float(np.percentile(d, 97.5))})
    T = pd.DataFrame(rows)

    # farthest minus nearest, on the shared resample count
    gap = draws[3] - draws[0]
    p_gap = 2 * min((gap <= 0).mean(), (gap >= 0).mean())
    trend = st.spearmanr(T["nn_mean"], T["contrast"])

    dst = out_dir() / "revision_biogen_distance_strata.csv"
    T.to_csv(dst, index=False)
    print("\n" + T.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nQ4 - Q1 = {gap.mean():+.4f} "
          f"[{np.percentile(gap, 2.5):+.4f}, {np.percentile(gap, 97.5):+.4f}], p = {p_gap:.3f}")
    print(f"trend across the four strata: rho = {trend.statistic:+.3f}, p = {trend.pvalue:.3f}")
    print(f"[written] {dst.relative_to(RW)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
