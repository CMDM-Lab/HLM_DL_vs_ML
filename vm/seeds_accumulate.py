#!/usr/bin/env python3
"""Append one seed's external-validation rows to the accumulating results file.

    python seeds_accumulate.py <one_seed.csv> <accumulated.csv>

De-duplicates on (family, model_seed) keeping the newest row, so re-running a
seed overwrites rather than duplicates it. The accumulated file is the state
that run_seeds.sh pushes to the bucket after every seed.
"""
import pathlib
import sys

import pandas as pd

new, acc = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
d = pd.read_csv(new)
if acc.exists():
    d = pd.concat([pd.read_csv(acc), d], ignore_index=True)
    d = d.drop_duplicates(subset=["family", "model_seed"], keep="last")
tmp = acc.with_suffix(".tmp")
d.to_csv(tmp, index=False)
tmp.replace(acc)
print(f"accumulated {len(d)} refits in {acc.name}")
