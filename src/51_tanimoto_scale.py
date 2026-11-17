#!/usr/bin/env python3
"""
51_tanimoto_scale.py

Reference scale for the Tanimoto coefficient on this dataset, quoted in the
Methods subsection "Applicability domain and chemical similarity" so that a
reader can read a similarity value without borrowing a threshold from another
fingerprint.

Two reference distributions are computed on the strict dataset, both with the
same representation the models use - a binary Morgan fingerprint of radius 2
folded to 2,048 bits (ECFP4):

    random pairs     20,000 pairs of distinct compounds drawn at random
    scaffold pairs   every pair sharing a Bemis-Murcko scaffold, for
                     scaffolds holding between 2 and 40 compounds

    python src/51_tanimoto_scale.py

Writes results/tanimoto_reference_scale_v2_strict.csv.

This computation previously lived inside the script that wrote the Methods
text. It is standalone here because the four numbers it produces appear in the
manuscript and nothing else in the repository regenerates them.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tanimoto_reference_scale_v2_strict.csv"
SEED = 20261114
N_BG = 20_000
MAX_SCAFFOLD = 40


def main():
    D = pd.read_csv(ROOT / "data" / "recurated_v2" / "HLM_v2_strict.csv")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in D.canonical_smiles]

    rng = np.random.default_rng(SEED)
    i = rng.integers(0, len(fps), 2 * N_BG)
    j = rng.integers(0, len(fps), 2 * N_BG)
    keep = i != j
    bg = np.array([DataStructs.TanimotoSimilarity(fps[a], fps[b])
                   for a, b in zip(i[keep][:N_BG], j[keep][:N_BG])])

    same = []
    for _, g in D.groupby("murcko_scaffold").groups.items():
        g = list(g)
        if 2 <= len(g) <= MAX_SCAFFOLD:
            for a in range(len(g)):
                for b in range(a + 1, len(g)):
                    same.append(DataStructs.TanimotoSimilarity(fps[g[a]], fps[g[b]]))
    same = np.array(same)

    row = pd.DataFrame([{
        "n_random_pairs": len(bg),
        "random_median": np.median(bg),
        "random_p95": np.percentile(bg, 95),
        "n_scaffold_pairs": len(same),
        "scaffold_median": np.median(same),
        "scaffold_p05": np.percentile(same, 5),
        "seed": SEED}])
    row.round(4).to_csv(OUT, index=False)

    print(f"random pairs   n = {len(bg):,}  median {np.median(bg):.3f}  "
          f"95th percentile {np.percentile(bg, 95):.3f}")
    print(f"scaffold pairs n = {len(same):,}  median {np.median(same):.3f}  "
          f"5th percentile {np.percentile(same, 5):.3f}")
    print(f"[written] {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
