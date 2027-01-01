# Datasets

## Columns

`HLM_strict.csv`, `HLM_permissive.csv`

| Column | Meaning |
|---|---|
| `mol_id` | row index, and the index used by the fold files |
| `canonical_smiles` | standardised parent structure (RDKit Cleanup, LargestFragmentChooser, Uncharger) |
| `t_half_hr` | half-life in hours; the mean when a parent had several concordant records |
| `ln_t_half` | natural log of `t_half_hr`; **the modelling target** |
| `log10_t_half` | base-10 log, for reference only |
| `class_3` | unstable (<0.5 h) / moderate (0.5-1 h) / stable (>=1 h) |
| `n_records` | records averaged into this row |
| `substrate_uM` | substrate concentration reported by the source assay |
| `molecule_chembl_id`, `assay_chembl_id`, `document_chembl_id` | provenance |
| `assay_description` | the source assay's description string |
| `inchikey`, `mw`, `max_ring_size`, `n_fragments` | structure descriptors used by the curation rules |
| `murcko_scaffold` | Bemis-Murcko scaffold, used by the scaffold split |

`HLM_ncats.csv` has the same target columns plus:

| Column | Meaning |
|---|---|
| `censored` | `True` when the measurement hit the 120-minute assay ceiling (335 of 894) |
| `spread_min` | spread between replicate measurements, in minutes |
| `nn_tanimoto` | ECFP4 Tanimoto to the nearest compound in `HLM_strict.csv` |
| `cid` | PubChem compound identifier |

`HLM_biogen.csv` is the second external set, 3,078 compounds curated from
`ADME_public_set_3521.csv` of the Biogen ADME release (MIT licence; Fang et
al., J. Chem. Inf. Model. 2023, 63, 3263-3274).

**Its target is a ranking surrogate, not a half-life.** Biogen reports
LOG HLM_CLint in mL/min/kg. `ln_t_half` here is `-ln(10) x log_hlm_clint`,
which inverts and rescales that quantity but cannot restore the microsomal
protein concentration and liver-weight scaling Biogen does not publish. The
column is therefore on an arbitrary additive offset from the training target.
Only rank statistics are meaningful on this set - Spearman, Kendall, AUC.
r-squared, RMSE, MAE and bias computed against this column are not
interpretable and are not reported anywhere in the study.

| Column | Meaning |
|---|---|
| `log_hlm_clint` | Biogen's published value, LOG HLM_CLint in mL/min/kg |
| `ln_t_half` | the rank surrogate above; **offset is arbitrary** |
| `censored` | `True` when the source value sat at the assay limit |
| `nn_tanimoto` | ECFP4 Tanimoto to the nearest compound in `HLM_strict.csv` |

## Fold indices

`cv_splits_strict.json` and `cv_splits_permissive.json` hold, under
`splits`, one entry per `<regime>_r<repeat>_f<fold>` with `train`, `valid` and
`test` lists of `mol_id` values. Five repeats of five folds for each of the
`random` and `scaffold` regimes. Every compound appears in exactly one test
fold per repeat and regime; no compounds are held out.

`cv_splits_nested5_strict.json` holds the inner folds used by the nested
cross-validation. Under `inner_folds`, one entry per outer fold and model
family gives the validation `mol_id` values of each of the five inner folds.
Each family has its own inner partition, because the seed that drives the
inner split carries the family's index; `src/94_nested_fold_indices.py`
re-derives these from the outer splits and re-checks that no outer test
compound reaches an inner fold.

## Pinned source records

`raw/chembl37_T12_hr.json.gz` is the ChEMBL_37 response for all T1/2 activity
records in hour units, as retrieved on 2026-10-25. It is the input to
`src/02_curate_protocol.py` and is shipped so the curation can be replayed
without querying ChEMBL, whose contents change between releases.
