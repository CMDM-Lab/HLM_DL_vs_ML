#!/usr/bin/env python
"""Publish the inner fold indices of the nested cross-validation (E3).

src/81_nested_cv.py builds its inner folds inside run_one and discards the
indices once the fits are done, so the experiment shipped without them: a
reader could see the outer splits in data/cv_splits_strict.json but had no
way to check the inner ones, or to confirm that no test compound reaches an
inner training fold.

The construction is deterministic given the outer pool, the target, k and the
seed, so the indices can be regenerated exactly without refitting anything.
This imports inner_folds from src/81 rather than restating it, so there is one
definition and the published indices cannot drift from the ones the experiment
used.

One property of the design is visible in the output and is worth stating
plainly: the seed is 1000*repeat + 10*fold + the family's position in
ALL_FAMILIES, and that seed is what StratifiedKFold shuffles with. Each family
therefore receives its own inner partition of the same outer pool. The outer
test fold is identical across families and is never touched, so this affects
which hyperparameters each family selects, not what it is scored on.

    python src/94_nested_fold_indices.py [--inner-folds 5] [--tag strict]
        -> data/cv_splits_nested<k>_<tag>.json
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RW = Path(os.environ.get("HLM_ROOT", Path(__file__).resolve().parents[1]))


def _from_source(path: Path, name: str):
    """Take one definition out of a module without importing it.

    src/hlm_models.py imports torch and src/81_nested_cv.py imports
    hlm_models, so importing either to reach a list of eight names and one
    twelve-line function would make this script need the whole deep-learning
    stack. Reading the definitions straight from the source keeps the single
    definition - these are the objects the experiment used, not copies of
    them - while letting a reader regenerate the indices with numpy, pandas
    and scikit-learn alone.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    consts: dict = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                nm = getattr(tgt, "id", None)
                if nm is None:
                    continue
                try:                                  # a plain literal
                    consts[nm] = ast.literal_eval(node.value)
                except ValueError:                    # composed, e.g. A + B
                    try:
                        consts[nm] = eval(compile(ast.Expression(node.value),
                                                  str(path), "eval"),
                                          {"__builtins__": {}}, dict(consts))
                    except Exception:
                        pass
                if nm == name and nm in consts:
                    return consts[nm]
        if isinstance(node, ast.FunctionDef) and node.name == name:
            ns: dict = {"np": np}
            exec(compile(ast.Module([node], []), str(path), "exec"), ns)
            return ns[name]
    raise SystemExit(f"{name} not found in {path}")


ALL_FAMILIES = _from_source(RW / "src" / "hlm_models.py", "ALL_FAMILIES")
inner_folds = _from_source(RW / "src" / "81_nested_cv.py", "inner_folds")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--tag", default="strict")
    ap.add_argument("--regimes", default="random")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()

    suf = "" if a.tag == "v1" else f"_{a.tag}"
    splits = json.loads((RW / "data" / f"cv_splits{suf}.json").read_text())["splits"]
    data = pd.read_csv(RW / "data" / "curated" / f"HLM_{a.tag}.csv")
    y = data["ln_t_half"].to_numpy()

    out = {"inner_folds": a.inner_folds, "tag": a.tag,
           "stratification": "deciles of ln t_half over the outer training pool",
           "seed_rule": "1000 * repeat + 10 * fold + ALL_FAMILIES.index(family)",
           "note": ("Validation indices only; the inner training fold is the rest "
                    "of the pool, and the pool is train + valid of the outer fold "
                    "in cv_splits file above. Each family has its own partition "
                    "because the seed carries the family's index."),
           "families": list(ALL_FAMILIES), "splits": {}}

    n_checked = 0
    for reg in a.regimes.split(","):
        for rep in range(a.repeats):
            for f in range(a.folds):
                key = f"{reg}_r{rep}_f{f}"
                s = splits[key]
                pool = np.concatenate([np.array(s["train"]), np.array(s["valid"])])
                out["splits"][key] = {}
                for fam in ALL_FAMILIES:
                    seed = 1000 * rep + 10 * f + ALL_FAMILIES.index(fam)
                    folds = inner_folds(pool, y, a.inner_folds, seed)
                    te = set(np.array(s["test"]).tolist())
                    for itr, iva in folds:
                        if te & set(itr.tolist()) or te & set(iva.tolist()):
                            raise SystemExit(
                                f"LEAK: a test compound of {key} is in an inner fold "
                                f"of {fam}")
                        n_checked += 1
                    out["splits"][key][fam] = [sorted(int(i) for i in iva)
                                               for _, iva in folds]

    dst = RW / "data" / f"cv_splits_nested{a.inner_folds}_{a.tag}.json"
    dst.write_text(json.dumps(out))
    sizes = {len(v) for k in out["splits"] for fam, vv in out["splits"][k].items()
             for v in vv}
    print(f"{len(out['splits'])} outer folds x {len(ALL_FAMILIES)} families "
          f"x {a.inner_folds} inner folds")
    print(f"inner validation fold sizes: {min(sizes)} to {max(sizes)}")
    print(f"checked {n_checked} inner folds; no outer test compound appears in any")
    first = out["splits"][next(iter(out["splits"]))]
    same = first[ALL_FAMILIES[0]][0] == first[ALL_FAMILIES[1]][0]
    print(f"first two families share their first inner fold: {same}"
          f"  (expected False: the seed carries the family index)")
    print(f"[written] {dst.relative_to(RW)}  ({dst.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
