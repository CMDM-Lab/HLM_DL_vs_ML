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
src/         curation, featurisation, benchmark and analysis scripts
results/     the curation record, and what the benchmark ran: per-fold
             results, prediction arrays, learning curve, external validation,
             budget curve, seed repeats, budget sweep, nested
             cross-validation. Tables derived from these are
             recomputed by reproduce.sh rather than shipped
MANIFEST.csv path, size and SHA-256 prefix of every file here (a static
             listing; the script that built it typeset the release and is not
             included)
```

## Datasets

| File | Compounds | Purpose |
|---|---|---|
| `data/curated/HLM_strict.csv` | 2,603 | the benchmark dataset; substrate concentration restricted to 0.1-3.0 uM |
| `data/curated/HLM_permissive.csv` | 6,959 | learning curves only; same 0.1-3.0 uM window, but a record is kept when no concentration is stated |
| `data/HLM_ncats.csv` | 894 | external test set, PubChem AID 1963597 |
| `data/HLM_biogen.csv` | 3,078 | second external test set, Biogen ADME (MIT); **ranking only** - see `data/README.md` |

Fold indices for both datasets and both split regimes are in
`data/cv_splits_*.json`, so the exact partitions can be reproduced without
re-running the split code. `data/cv_splits_nested5_strict.json`
holds the inner folds of the nested cross-validation added in revision, so the
tuning partitions can be inspected without refitting anything.

## Reproducing

```bash
conda env create -f environment.yml && conda activate hlm
bash reproduce.sh            # see the file for the stage-by-stage order
```

`reproduce.sh` recomputes every derived analysis table from the released run
outputs; it rebuilds the fingerprints first, which takes a few minutes. Use
the pinned versions in `requirements-lock.txt` for output identical to ours:
RDKit changed its Lipinski acceptor count between releases, which moves the
`HBA` column of `step6_properties_*.csv` and the two summaries that read it.
Everything else reproduces across versions.
Re-running the benchmark itself needs a GPU and about 15 GPU-hours. It was
run on Google Cloud `g2-standard-8` instances (8 vCPU, 32 GB, one NVIDIA L4)
with the package versions in `requirements-gpu.txt`; `src/08_benchmark.py` is
the runner, and how the work is split across instances is left to whoever
repeats it. Molecular graphs and fingerprints are not shipped because
`src/05_featurize.py` rebuilds them in a few minutes.

This repository carries what is needed to reproduce the numbers, and nothing
that only typesets them: the article, its Supporting Information and the
figures are available from the journal, and the scripts that produced those
documents are not included.

## Licence

Code under MIT (`LICENSE`). Data and figures under CC BY 4.0
(`LICENSE-DATA`). The underlying records come from ChEMBL (CC BY-SA 3.0) and
PubChem (public domain); neither requires registration.

## Citation

See `CITATION.cff`. The manuscript is prepared for *Advanced Science*. Its
Supporting Information carries Tables S1-S20, and four supporting data files
are released with the article as Data S1-S4; each is a copy of a file in this
repository:

| Supporting item | File here |
|---|---|
| Data S1 | `results/curation_removal_log_strict.csv.gz` |
| Data S2 | `results/step6_assay_provenance_strict.csv` |
| Data S3 | `results/curation_removal_log_permissive.csv.gz` |
| Data S4 | `data/cv_splits_strict.json` and `data/cv_splits_permissive.json` |
