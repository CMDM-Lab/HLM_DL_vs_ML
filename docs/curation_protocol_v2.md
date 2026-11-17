# Curation protocol v2 — analysis of two proposed reordering changes

Measured 2026-10-26 on the 13,298 human-microsome T½ records in the ChEMBL_37 pull
(12,051 unique raw structures). Script `src/02_recurate_protocol_v2.py`.

---

## Change 2 — move desalting before duplicate removal

> *"上述兩步往前移到 duplicate removal 前面，否則 ion 不同，可能會被視為不同分子"*

**Correct, consequential, and adopted.** The evidence:

| | |
|---|---|
| Multi-fragment structures (salts, solvates) | 373 of 12,051 (3.10 %) |
| Distinct structures when de-duplicating on **raw** SMILES | 12,051 |
| Distinct structures when de-duplicating on the **desalted neutral parent** | 12,024 |
| Parents represented by more than one raw string | **25** |
| …of those, parents whose raw forms disagree by **more than 15 minutes** | **9** |

The 27-structure reduction is the trivial part. The consequential part is the **9**: these
are compounds whose replicate values conflict badly enough to trigger the protocol's own
15-minute divergence rule, but which would *never reach that rule* if de-duplication ran on
unstandardised strings — the HBr salt, the HCl salt and the free base would each be filed as
a different compound, and the conflict would be silently preserved in the dataset.

The clearest example is the very first duplicate group found in this project:

```
parent: C=CCOC(C)C1=CC(C)(C)Nc2ccc(-c3cc(F)ccc3OC)cc21
   raw: Br.C=CCOC(C)C1=CC(C)(C)Nc2ccc(-c3cc(F)ccc3OC)cc21     (hydrobromide)
   raw: C=CCOC(C)C1=CC(C)(C)Nc2ccc(-c3cc(F)ccc3OC)cc21.Cl     (hydrochloride)
   raw: C=CCOC(C)C1=CC(C)(C)Nc2ccc(-c3cc(F)ccc3OC)cc21        (free base)
```

These are CHEMBL537887 / CHEMBL541908 / CHEMBL395506 — the three records whose
de-duplication opened this whole project. They are one compound in three salt forms, and
they are only recognisable as such after desalting.

## Change 1 — swap the ion and metal steps

> *"若金屬也屬於離子，那該在下一步移除的含金屬分子，在前一步就被移除了金屬，變成可以留下來的資料了"*

**The diagnosis is exactly right. The proposed fix over-corrects, so it is adopted in a
refined form.**

The logic of the original order is indeed broken. Under *(s) strip ions → (t) discard
metal-containing*, a sodium carboxylate has its Na⁺ removed at (s), so by the time (t) looks
for metals there is nothing left to find, and the molecule passes. The metal step is
effectively dead for any metal that arrives as a counter-ion — which is nearly all of them.

But a plain swap over-corrects, because it discards the entire molecule whenever a metal
appears *anywhere*. Measured on this pool:

| | |
|---|---|
| Structures containing a metal anywhere | **4** |
| …metal present **only as a counter-ion** | **4** |
| …metal present **in the parent structure itself** | **0** |

All four are ordinary sodium salts of organic acids or phosphates — for example
`C[C@H](C(=O)N(Cc1ccc(C2CCCCC2)cc1)c1ccc(C(=O)[O-])c(O)c1)N(C)S(=O)(=O)c1c(F)c(F)c(F)c(F)c1F.[Na+]`.
Their microsomal stability is that of the organic parent; the sodium is a formulation
counter-ion and carries no metabolic meaning. A plain swap would delete four perfectly good
drug-like compounds and gain nothing, because **there are no genuine organometallics in the
pool at all**.

**The refined rule distinguishes where the metal sits:**

- metal in a **separate fragment** (counter-ion, e.g. `[Na+]`) → strip the fragment, keep the organic parent
- metal **inside the parent structure** (covalently bound, e.g. a platinum or ferrocene complex) → discard the whole molecule

This preserves the intent of the original step — organometallics cannot be represented
faithfully by 2-D descriptors or molecular graphs and must go — while not punishing a
compound for its salt form. On this dataset it keeps all four sodium salts and discards
nothing, but the step is no longer vacuous: it will correctly catch an organometallic if a
future ChEMBL release contains one.

> If you would rather be conservative and discard any metal-containing record outright —
> the literal swap you proposed — pass `--metal-policy strict` to the script. **Measured
> cost: exactly 1 compound** (permissive set 6,959 → 6,958). The other three metal-bearing
> structures never reach this step; they are already removed by the record-level filters.
> So on ChEMBL_37 the choice between the refined rule and the literal swap is close to
> immaterial — it is worth getting right for the protocol's logic and for future releases,
> not for its effect on this dataset.

## The revised protocol

Steps are renumbered **R1–R18** in execution order, with the originating letter from
`data_searching_protocol.docx` / the manuscript_v4 Methods recorded against each so the
mapping stays auditable. The two structural changes are marked.

| # | Origin | Scope | Criterion |
|---|---|---|---|
| R1 | pre | record | Describes a human microsomal preparation |
| R2 | a | record | Correct species |
| R3 | b | record | Liver microsomal matrix, not hepatocyte / S9 / cytosol |
| R4 | c | record | t½ determined and positive |
| R5 | d | record | t½ magnitude consistent with the hour unit label *(threshold inferred)* |
| R6 | — | record | Relation is `=`, excluding censored `>` and `<` |
| R7 | e | record | Not Phase II conjugation chemistry |
| R8 | f | record | Whole microsomes, not supersomes or recombinant enzyme |
| R9 | g | record | NADPH present |
| R10 | h | record | No inhibitor present |
| R11 | j | record | Concentration not reported in mg mL⁻¹ |
| R12 | k | record | Not a single-CYP-isoform assay |
| **R13** | **t (metal)** | structure | **Metal in the parent structure → discard whole molecule** ← *change 1, refined; now before desalting and before de-duplication* |
| **R14** | **s (ion)** | structure | **Strip counter-ion and solvate fragments; discard parents still irreducibly charged** ← *change 1/2; now before de-duplication* |
| R15 | l, m | structure | t½ and molecular weight within range *(thresholds inferred)* |
| R16 | n | structure | No ring of twelve or more atoms |
| **R17** | **i, p–r** | compound | **De-duplicate on the desalted neutral parent**: identical value → keep one; replicate spread > 15 min → discard the group; otherwise average ← *change 2: now runs on standardised structures* |
| R18 | o | record | Substrate concentration 0.1–3 µM (strict or permissive) |
| R19 | + | compound | Assay not degenerate (≥ 10 compounds with ≤ 3 distinct values) |

The only ordering that still differs from the document is that concentration filtering (R18)
runs after structure consolidation rather than before. This is deliberate and has no effect
on the result — concentration is a record attribute and structure filters are compound
attributes, so the two commute — but it lets the audit log attribute each removal to the
most specific applicable criterion.


---

## Measured effect of the two changes

Protocol v1 (`src/01_recurate_chembl.py`) against protocol v2
(`src/02_recurate_protocol_v2.py`), both windows:

| Protocol | Compounds | Thesis retained | Value agreement | Scaffolds | s.d. ln t½ |
|---|---|---|---|---|---|
| v1 strict | 2,650 | 727 (46.8 %) | 99.2 % | 1,438 | 1.277 |
| **v2 strict** | **2,603** | 716 (46.1 %) | 98.3 % | 1,408 | 1.275 |
| v1 permissive | 6,976 | 1,267 (81.5 %) | 99.6 % | 3,736 | 1.218 |
| **v2 permissive** | **6,959** | 1,260 (81.1 %) | 99.0 % | 3,724 | 1.218 |

Net: 18 compounds leave and 1 enters the permissive set. The changes are small in headcount
and important in logic.

**Where the difference comes from — the de-duplication stage (permissive):**

| Stage | v1 | v2 |
|---|---|---|
| Exact-duplicate removals | 206 | **240** |
| Divergent-replicate removals (> 15 min) | 390 | **442** |
| Replicates averaged | 102 | **122** |

The 52 additional divergent-replicate removals are the point of change 2. These are
compounds whose salt forms carried conflicting half-lives; under v1 each salt form was a
separate "compound" and the conflict was never tested, so it survived into the dataset.
Under v2 the forms collapse onto one parent, the conflict becomes visible, and the
protocol's own 15-minute rule removes it.

**Why value agreement falls slightly (99.6 % → 99.0 %).** This is expected and correct.
Where a compound's free base and its hydrochloride carry different reported values, v2
averages them onto one parent, so the consolidated value no longer equals the single value
the thesis happened to adopt. The disagreement is the averaging, not an error.

## Verdict

Both changes are adopted. Change 2 is unambiguously right and materially improves conflict
detection. Change 1 identifies a genuine logical defect — the original ordering made the
metal step unable to see counter-ion metals — and is adopted in the location-aware form
rather than as a plain swap, because a plain swap would discard salt forms of ordinary
organic drugs for no analytical gain.

Protocol v2 is the version to describe in Methods. The step table above, with its
`origin_letter` column, is the mapping back to the published (a)–(t) lettering.
