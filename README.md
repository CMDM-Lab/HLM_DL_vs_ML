# Does deep learning pay off for human liver microsomal stability prediction?

Code, data and results for a benchmark of eight model families on human liver
microsomal (HLM) half-life, run under an identical hyperparameter tuning budget,
with learning curves, external validation and measured compute cost.

## What the study found

| | Result |
|---|---|
| In domain (5x5 CV) | Classical ML beats deep learning by +0.047 r2 (95% CI +0.041 to +0.054) |
| Why everything plateaus | All eight families mispredict the same compounds (mean residual r = 0.91); the best model reaches 69% of a 0.721 measurement ceiling |
| At scale | Every family still improving at n = 4,453, but no deep family gains faster (0.0928 vs 0.0838 r2 per doubling, p = 0.24) |
| Out of domain (NCATS) | The ranking **inverts**: deep leads by +0.129 Spearman rho; ChemBERTa goes from last to first |
| Practical reading | A random or scaffold split ranks the families in close to the opposite order from a genuinely external set |

## Layout

```
data/        curated datasets, fold indices, and the pinned ChEMBL source records
src/         curation, featurisation, benchmark, analysis and figure scripts
vm/          scripts that ran the benchmark on Google Cloud GPU instances
results/     every table behind every number in the paper
figures/     Figures 1-4 as PNG and PDF
docs/        curation protocol, split design, cloud run log, results outline
MANIFEST.csv path, size and SHA-256 prefix of every file here
```

## Datasets

| File | Compounds | Purpose |
|---|---|---|
| `data/recurated_v2/HLM_v2_strict.csv` | 2,603 | the benchmark dataset; substrate concentration restricted to 0.1-3.0 uM |
| `data/recurated_v2/HLM_v2_permissive.csv` | 6,959 | learning curves only; same 0.1-3.0 uM window, but a record is kept when no concentration is stated |
| `data/HLM_ncats.csv` | 894 | external test set, PubChem AID 1963597 |

Fold indices for both datasets and both split regimes are in
`data/cv_splits_*.json`, so the exact partitions can be reproduced without
re-running the split code.

## Reproducing

```bash
conda env create -f environment.yml && conda activate hlm
bash reproduce.sh            # see the file for the stage-by-stage order
```

`reproduce.sh` regenerates every table and figure from the released results.
Re-running the benchmark itself needs a GPU and about 15 GPU-hours; see
`docs/cloud_run_relay.md`. Molecular graphs and fingerprints are not shipped
because `src/05_featurize.py` rebuilds them in a few minutes.

## Licence

Code under MIT (`LICENSE`). Data and figures under CC BY 4.0
(`LICENSE-DATA`). The underlying records come from ChEMBL (CC BY-SA 3.0) and
PubChem (public domain); neither requires registration.

## Citation

See `CITATION.cff`. The manuscript is prepared for *Advanced Science*; the
supporting document is `manuscript/Supporting_Information.docx` (Tables S1-S20)
and the four supporting data files are released as Data S1-S4:

| Supporting item | File |
|---|---|
| Data S1 | per-record removal log, strict dataset |
| Data S2 | per-assay protocol record |
| Data S3 | per-record removal log, permissive dataset |
| Data S4 | cross-validation fold indices |
