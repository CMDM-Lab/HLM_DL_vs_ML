#!/usr/bin/env python3
"""Print the comma-separated model seeds already present in the accumulated
results file, or nothing if it is unreadable. Used by vm/run_seeds.sh to
resume; a read failure must look like "nothing done", never like "all done"."""
import sys

try:
    import pandas as pd
    d = pd.read_csv(sys.argv[1])
    print(",".join(str(s) for s in sorted(d["model_seed"].unique())))
except Exception:
    print("")
