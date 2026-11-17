# Datasets

## Columns

`HLM_v2_strict.csv`, `HLM_v2_permissive.csv`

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
| `nn_tanimoto` | ECFP4 Tanimoto to the nearest compound in `HLM_v2_strict.csv` |
| `cid` | PubChem compound identifier |

## Fold indices

`cv_splits_v2_strict.json` and `cv_splits_v2_permissive.json` hold, under
`splits`, one entry per `<regime>_r<repeat>_f<fold>` with `train`, `valid` and
`test` lists of `mol_id` values. Five repeats of five folds for each of the
`random` and `scaffold` regimes. Every compound appears in exactly one test
fold per repeat and regime; no compounds are held out.

## Pinned source records

`raw/chembl37_T12_hr.json.gz` is the ChEMBL_37 response for all T1/2 activity
records in hour units, as retrieved on 2026-10-25. It is the input to
`src/02_recurate_protocol_v2.py` and is shipped so the curation can be replayed
without querying ChEMBL, whose contents change between releases.
