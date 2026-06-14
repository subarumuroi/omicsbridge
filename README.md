# omicsbridge

A small, deliberately boring bridge between R-side omics preprocessing
pipelines (e.g. [IdeaBio / StandardOmicAnalyses][soa]) and Python-side
multi-omics ML pipelines ([MOFA+][mofa], [DIABLO][diablo]).

The R side writes a few CSV files in a fixed format. The Python side
reads them, aligns sample IDs across views, joins metadata, and returns
arrays in the exact shape MOFA+ and DIABLO expect.

No project-specific assumptions are baked in. Banana ripening, psilocybin
fermentation, mouse tissue panels — same code path.

[soa]: https://github.com/...  "StandardOmicAnalyses / IdeaBio R package"
[mofa]: https://biofam.github.io/MOFA2/
[diablo]: http://mixomics.org/mixdiablo/

---

## Install

```bash
pip install -e .                  # core
pip install -e '.[mofa,plot,dev]' # + mofapy2 + matplotlib + pytest
```

---

## The CSV contract

### View CSV (one per modality)

| sample_id | prot__P12345 | prot__Q67890 | … |
|-----------|--------------|--------------|---|
| sample01  | 1.23         | -0.41        | … |
| sample02  | 0.05         | NaN          | … |

Rules:

- First column is named exactly `sample_id`.
- Every other column is a numeric feature whose name carries a
  modality prefix terminated by `__`, e.g. `prot__`, `met__`,
  `met_int_psi__`, `rna__`. The prefix is what lets multiple views be
  concatenated without column collisions.
- Missing values are empty cells.
- One row per sample. Duplicate `sample_id` values are rejected.

### Metadata CSV (one, optional)

| sample_id | condition | batch | … |
|-----------|-----------|-------|---|
| sample01  | Green     | A     | … |

Rules:

- First column `sample_id`. Remaining columns are arbitrary.
- Non-feature columns retain their inferred dtype (strings stay strings).

### Producer side

Any tool can produce these files. The IdeaBio R package ships
`export_mofa_csv()`, `export_spectronaut_mofa_csv()`, and
`export_metabolomics_mofa_csv()` — see `examples/` and the IdeaBio
documentation. A pandas one-liner works equally well:

```python
df.assign(sample_id=ids).to_csv("met.csv", index=False)
```

---

## Quickstart

```python
from omicsbridge import assemble_views

bundle = assemble_views(
    views={
        "proteomics":     "data/prot.csv",
        "metabolomics":   "data/met.csv",
    },
    metadata="data/metadata.csv",
    join="inner",                       # samples present in every view + meta
    expect_prefixes={                   # optional safety check
        "proteomics":   "prot__",
        "metabolomics": "met__",
    },
)

print(bundle.summary())
# ViewBundle(n_samples=12, views=[proteomics=4012, metabolomics=71])
```

### → MOFA+

```python
from mofapy2.run.entry_point import entry_point

ent = entry_point()
ent.set_data_options(scale_views=False)
ent.set_data_matrix(
    bundle.mofa_data(),
    views_names=bundle.view_names,
    groups_names=["all"],
    samples_names=[bundle.sample_ids],
    features_names=[bundle.feature_names[v] for v in bundle.view_names],
)
ent.set_model_options(factors=10, spikeslab_weights=True, ard_weights=True)
ent.set_train_options(iter=500, convergence_mode="medium", seed=1)
ent.build(); ent.run()
```

### → DIABLO (ml_multiomics)

```python
from ml_multiomics.methods.multi_omics.diablo import DIABLO

model = DIABLO(n_components=3)
model.fit(
    blocks=bundle.diablo_blocks(),
    y=bundle.y("condition"),
    feature_names=bundle.feature_names,
    sample_ids=bundle.sample_ids,
)
```

---

## API surface

| Function / class | Purpose |
|---|---|
| `load_view_csv(path, expect_prefix=None)` | Read one view CSV, validate, return DataFrame |
| `load_metadata_csv(path)` | Read metadata CSV |
| `assemble_views(views, metadata=None, join="inner", ...)` | Multi-view assembly |
| `ViewBundle` | Aligned arrays + feature names + sample IDs + metadata |
| `ViewBundle.mofa_data()` | Shape for `mofapy2.entry_point.set_data_matrix` |
| `ViewBundle.diablo_blocks()` | Shape for mixOmics-style DIABLO |
| `ViewBundle.y(column)` | 1-D label array from a metadata column |
| `validate_view_dataframe(df, expect_prefix=None)` | Contract check for SWE-built producers |
| `validate_metadata_dataframe(df)` | Same, for metadata |
| `diagnostics.factor_scores_by_condition(...)` | Grouped boxplot |
| `diagnostics.variance_explained_heatmap(r2)` | R² heatmap |
| `diagnostics.top_loadings_bar(loadings, n=10)` | Top-|loading| bar chart |

---

## Examples

- `examples/banana_mofa.py` — IdeaBio R package → MOFA+, end-to-end.
- `examples/banana_diablo.py` — same data fed into DIABLO (ml_multiomics).

Both exercise only `omicsbridge` for the data-handoff step.

---

## Known issues (downstream, not omicsbridge)

### `ml_multiomics` DIABLO — `mixOmics::perf()` rownames crash

When `examples/banana_diablo.py` runs `DIABLO.fit()` on small or
single-view input (e.g. the banana data: 1 view × 12 samples × 3
classes), the R-side cross-validation step in `mixOmics::perf()`
crashes with:

```
Error in `rownames<-`(x, value):
    attempt to set 'rownames' on an object with no dimensions
Called from: perf -> ... -> row.names<-
```

This is **not** an omicsbridge bug. The bundle reaches `DIABLO.fit()` in
the correct shape (verified inline in the example via `assert
v.shape[0] == n_samples`). The failure is inside
`ML_multiomics/scripts/run_diablo.R`'s call to `mixOmics::perf()`.

**Fix lives in:** `/Users/s/PhD/gitrepo/ML_multiomics/scripts/run_diablo.R`
(and the matching call site in `ML_multiomics/src/ml_multiomics/methods/multi_omics/diablo.py`).

Until that's fixed, the example wraps `fit()` in try/except so the
bridge demonstration still completes and prints the validated bundle
shapes.

---

## Out of scope

- **Preprocessing.** QC, imputation, normalisation, batch correction
  belong upstream (IdeaBio in R; scanpy / ml_multiomics in Python).
  omicsbridge consumes already-clean matrices.
- **Model wrapping.** We hand bundles to MOFA+ / DIABLO / etc. but we
  don't wrap them. Convergence tuning, factor selection, CV — done in
  the consuming code.
- **Sample-ID parsing.** Project-specific regexes (`27-PSI_F\d+_…`) and
  metadata stay in project-specific code. omicsbridge requires sample
  IDs to be unique strings; what they encode is your business.
