#!/usr/bin/env python
"""
Step 4a - Molecular representations, with featurisation cost measured.

Feature-extraction time is reported separately from training time in this study,
because for classical models on a dataset this small it is a large fraction of the
total, and because it is the one cost a graph model and a fingerprint model do not
share. Every representation is therefore timed here and the timings are written
alongside the features.

Representations
    ecfp4     Morgan radius 2, 2048 bits, binary      -> RF, LightGBM, SVR, kNN, MLP
    rdkit2d   all RDKit 2D descriptors, cleaned       -> classical families
    maccs     MACCS keys, 167 bits                    -> classical families
    graph     (atom features [n,79], edge index[2,2m]) -> GCN, D-MPNN
    smiles    canonical SMILES strings                -> ChemBERTa

The atom featurisation is byte-identical to the previously validated PyTorch graph
model in HLM/new_codes/code/gnn.py -- same 44 atom types, same one-hot blocks -- so
graph results remain comparable with the archived DeepChem fold results.

Note on the dimension: that file's comment reads "# = 75", but 44 atom types + 11
degree + 11 implicit valence + 2 scalars + 5 hybridisations + 1 aromatic + 5 total-H
is 79, and the stored arrays are 79 wide. DeepChem's own ConvMolFeaturizer is 75-dim
because it uses 40 atom types; this reimplementation extended the list and the comment
was not updated. 79 is correct here and the two implementations still agree with each
other, which is what comparability requires.

Outputs:  data/features.npz, data/graphs.pkl, results/step4_featurisation_times.csv

Usage:  python 05_featurize.py
"""
from __future__ import annotations

import argparse
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

RW = Path("/Users/wangpeihua/Documents/HLM Claude Science")
DEFAULT_CLEAN = RW / "data" / "HLM_clean_1554.csv"

# --- atom featurisation, identical to new_codes/code/gnn.py -----------------
ATOM_TYPES = ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe',
              'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co',
              'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn',
              'Zr', 'Cr', 'Pt', 'Hg', 'Pb', 'Unknown']
HYBRIDIZATIONS = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
                  Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
                  Chem.rdchem.HybridizationType.SP3D2]
ATOM_FDIM = len(ATOM_TYPES) + 11 + 11 + 1 + 1 + len(HYBRIDIZATIONS) + 1 + 5   # 79


def _onehot(x, allowed, unknown_last=False):
    v = [0] * len(allowed)
    if x in allowed:
        v[allowed.index(x)] = 1
    elif unknown_last:
        v[-1] = 1
    return v


def atom_features(a) -> np.ndarray:
    return np.array(
        _onehot(a.GetSymbol(), ATOM_TYPES, unknown_last=True)
        + _onehot(a.GetDegree(), list(range(11)))
        + _onehot(a.GetImplicitValence(), list(range(11)))
        + [a.GetFormalCharge(), a.GetNumRadicalElectrons()]
        + _onehot(a.GetHybridization(), HYBRIDIZATIONS)
        + [int(a.GetIsAromatic())]
        + _onehot(a.GetTotalNumHs(), list(range(5))),
        dtype=np.float32)


# --- bond featurisation, Chemprop-style, needed for directed message passing ---
BOND_TYPES = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
              Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]
BOND_STEREO = [Chem.rdchem.BondStereo.STEREONONE, Chem.rdchem.BondStereo.STEREOANY,
               Chem.rdchem.BondStereo.STEREOZ, Chem.rdchem.BondStereo.STEREOE,
               Chem.rdchem.BondStereo.STEREOCIS, Chem.rdchem.BondStereo.STEREOTRANS]
BOND_FDIM = len(BOND_TYPES) + 1 + 1 + len(BOND_STEREO)   # 12


def bond_features(b) -> np.ndarray:
    return np.array(
        _onehot(b.GetBondType(), BOND_TYPES)
        + [int(b.GetIsConjugated()), int(b.IsInRing())]
        + _onehot(b.GetStereo(), BOND_STEREO),
        dtype=np.float32)


def mol_to_graph(mol):
    """-> (atom features [n,79], edge index [2,2m], bond features [2m,12]).

    Each undirected bond contributes two directed edges, in the order
    (begin->end, end->begin), with the same bond feature vector on both. The
    D-MPNN needs the reverse-edge index, which is recoverable as e^1 for even e.
    """
    X = np.stack([atom_features(a) for a in mol.GetAtoms()])
    src, dst, ef = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        f = bond_features(b)
        src += [i, j]
        dst += [j, i]
        ef += [f, f]
    E = np.array([src, dst], dtype=np.int64) if src else np.zeros((2, 0), np.int64)
    B = np.stack(ef).astype(np.float32) if ef else np.zeros((0, BOND_FDIM), np.float32)
    return X, E, B


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DEFAULT_CLEAN))
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    tag = f"_{args.tag}" if args.tag else ""
    df = pd.read_csv(args.dataset)
    smiles = df.canonical_smiles.tolist()
    print(f"compounds: {len(smiles)}")

    timings, feats = [], {}

    def timed(name, fn):
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        timings.append({"representation": name, "seconds": dt,
                        "ms_per_molecule": 1000 * dt / len(smiles)})
        print(f"  {name:10s} {dt:7.2f} s   ({1000*dt/len(smiles):.3f} ms/molecule)")
        return out

    print("\nfeaturising:")
    # parsing is charged once and reported, since every representation needs it
    mols = timed("parse", lambda: [Chem.MolFromSmiles(s) for s in smiles])
    assert all(m is not None for m in mols)

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    feats["ecfp4"] = timed("ecfp4", lambda: np.array(
        [gen.GetFingerprintAsNumPy(m) for m in mols], dtype=np.uint8))

    feats["maccs"] = timed("maccs", lambda: np.array(
        [np.array(MACCSkeys.GenMACCSKeys(m)) for m in mols], dtype=np.uint8))

    desc_names = [n for n, _ in Descriptors._descList]

    def calc_desc():
        rows = []
        for m in mols:
            vals = []
            for _, fn in Descriptors._descList:
                try:
                    vals.append(fn(m))
                except Exception:
                    vals.append(np.nan)
            rows.append(vals)
        A = np.array(rows, dtype=np.float64)
        A[~np.isfinite(A)] = np.nan
        # median-impute, then drop zero-variance columns
        med = np.nanmedian(A, axis=0)
        idx = np.where(np.isnan(A))
        A[idx] = np.take(med, idx[1])
        keep = A.std(axis=0) > 0
        return A[:, keep].astype(np.float32), [n for n, k in zip(desc_names, keep) if k]

    rdkit2d, kept = timed("rdkit2d", calc_desc)
    feats["rdkit2d"] = rdkit2d
    print(f"             -> {rdkit2d.shape[1]} of {len(desc_names)} descriptors retained "
          f"(zero-variance columns dropped)")

    graphs = timed("graph", lambda: [mol_to_graph(m) for m in mols])

    np.savez_compressed(RW / "data" / f"features{tag}.npz",
                        mol_id=df.mol_id.to_numpy(),
                        y_ln=df.ln_t_half.to_numpy(),
                        **feats)
    with open(RW / "data" / f"graphs{tag}.pkl", "wb") as fh:
        pickle.dump({"mol_id": df.mol_id.to_numpy(), "graphs": graphs,
                     "atom_fdim": ATOM_FDIM, "bond_fdim": BOND_FDIM}, fh)
    (RW / "data" / f"smiles{tag}.csv").write_text(
        df[["mol_id", "canonical_smiles"]].to_csv(index=False))

    T = pd.DataFrame(timings)
    T.to_csv(RW / "results" / f"step4_featurisation_times{tag}.csv", index=False)

    print(f"\nshapes: " + "  ".join(f"{k} {v.shape}" for k, v in feats.items()))
    print(f"graphs: {len(graphs)}  atom_fdim {ATOM_FDIM}  "
          f"atoms/molecule mean {np.mean([len(g[0]) for g in graphs]):.1f}")
    print(f"\n[written] data/features.npz, data/graphs.pkl, data/smiles.csv")
    print(f"[written] results/step4_featurisation_times.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
