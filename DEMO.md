# omicsbridge — end-to-end demo

This document walks through one complete run of the full handoff:

```
IdeaBio R package           omicsbridge                 mofapy2
(StandardOmicAnalyses)  →   (this repo)             →   (MOFA+ model)
```

Dataset: `banana_gc` (bundled with the IdeaBio R package) — GC-MS volatiles
from 12 banana samples across 3 ripening stages (Green / Ripe / Overripe),
109 raw features.

The point of the demo is to verify, with real plots, that data round-tripped
through omicsbridge produces meaningful downstream results — not just that
the file format is syntactically valid.

---

## How to reproduce

```bash
# 1. R side: IdeaBio preprocessing + CSV export
Rscript - <<'EOF'
library(missMDA)
pkg <- "/Users/s/PhD/gitrepo/StandardOmicAnalyses"
for (f in list.files(file.path(pkg, "R"), pattern = "\\.R$", full.names = TRUE)) source(f)
load(file.path(pkg, "data", "banana_gc.rda"))

groups <- as.character(banana_gc[, "Groups"])
x_char <- banana_gc[, colnames(banana_gc) != "Groups"]
x <- matrix(as.numeric(x_char), nrow = nrow(x_char),
            dimnames = list(rownames(x_char), colnames(x_char)))
x <- remove_matrix_rows_missing(x, grp = groups, threshold = 2)
x <- impute_matrix_by_group(x, grp = groups, method = "imputePCA")
x <- zscore(log2(x + 1), dim = 2)

export_mofa_csv(x, "/tmp/banana_metabolomics.csv", prefix = "met__")
write.csv(data.frame(sample_id = rownames(x), condition = groups),
          "/tmp/banana_groups.csv", row.names = FALSE)
EOF

# 2. Python side: omicsbridge + MOFA + plots
python examples/full_demo.py
```

---

## Stage outputs

### 1. R-side preprocessing (IdeaBio)

```
=== Raw banana_gc ===
dim:                12 110
groups:             Green, Ripe, Overripe
samples / features: 12 / 109

=== Preprocessing (IdeaBio) ===
remove_matrix_rows_missing     109 → 71 features  (38 dropped: ≥2 NA per condition)
impute_matrix_by_group         71 features × 12 samples, 0 NAs after imputePCA
log2(x + 1) + zscore(dim=2)    mean ≈ 0,  sd ≈ 0.96

→ exported /tmp/banana_metabolomics.csv   (12 × 72)
→ exported /tmp/banana_groups.csv         (sample_id + condition)
```

### 2. omicsbridge assembly

```python
from omicsbridge import assemble_views

bundle = assemble_views(
    views={"metabolomics": "/tmp/banana_metabolomics.csv"},
    metadata="/tmp/banana_groups.csv",
    join="inner",
    expect_prefixes={"metabolomics": "met__"},
)
```

```
ViewBundle(n_samples=12, views=[metabolomics=71])
conditions: {'Green': 4, 'Ripe': 4, 'Overripe': 4}
```

`bundle.arrays["metabolomics"]` is a `(12, 71)` float64 array, ready for
`mofapy2.entry_point.set_data_matrix(bundle.mofa_data(), ...)`.

### 3. MOFA+ training

5 factors initialised, ARD + spike-and-slab priors, 200 iterations,
seed 1, single group of n=12. Training converges in <1 s.

### 4. Variance explained per factor

| factor | R² (metabolomics) |
|-------:|------------------:|
| F1     |             0.571 |
| F2     |             0.273 |
| F3     |             0.042 |
| F4     |             0.007 |
| F5     |             0.000 |

![Variance explained heatmap](demo_outputs/02_variance_explained_heatmap.png)

Two factors carry essentially all the structure (84 % combined). The
remaining factors collapse to zero, which is what ARD is meant to do.

### 5. Factor scores by ripening stage

| condition | F1     | F2     | F3     |
|-----------|-------:|-------:|-------:|
| Green     | −1.91  | −0.28  | −0.13  |
| Overripe  | +1.08  | −1.09  | +0.10  |
| Ripe      | +0.83  | +1.37  | +0.03  |

![Factor scores by ripening stage](demo_outputs/01_factor_scores_by_condition.png)

- **F1 = ripening axis.** Green samples cluster at −1.9; both Ripe and
  Overripe sit near +1. Unsupervised separation of unripe from ripe.
- **F2 = Ripe vs Overripe.** F1 cannot tell the two ripe categories
  apart, but F2 does: Ripe at +1.37, Overripe at −1.09. Combined,
  (F1, F2) cleanly separate all three classes.
- **F3+** carry no condition signal — consistent with their near-zero R².

### 6. Top features driving F1 (the ripening axis)

![Top loadings on F1](demo_outputs/03_top_loadings_F1.png)

Almost all top loadings are positive — these volatiles **accumulate** as
the banana ripens. The set is biologically sensible:

- **2-methyl-1-butanol, isoamyl alcohol, 1-butanol** — fusel alcohols
  from amino-acid catabolism, classic ripening markers.
- **Acetoin** — yeast/bacterial fermentation by-product, rises as
  sugars are released.
- **Ethyl 3-methylbutanoate, butyl 2-methylbutyrate, geranyl butyrate** —
  fruity esters; the defining aroma of ripe banana.

The one negative loading (*trans*-2-heptenal) is a green-leaf aldehyde
that **declines** with ripening — also expected.

### 7. Top features driving F2 (Ripe vs Overripe)

![Top loadings on F2](demo_outputs/04_top_loadings_F2.png)

F2 contrasts pentenol / hexenol / hexyl-acetate-type compounds (Ripe-high)
against heptanal and ethyl octanoate (Overripe-high). Different chemistry
than F1, picked up as an orthogonal axis — exactly what MOFA is for.

---

## What was actually exercised

| Layer                         | Module / function                              | Verified by  |
|-------------------------------|------------------------------------------------|--------------|
| Format spec                   | `omicsbridge.spec.validate_view_dataframe`     | implicit on every load_view_csv call |
| CSV loader                    | `omicsbridge.load_view_csv`                    | 12 × 72 banana CSV → typed DataFrame |
| Metadata loader               | `omicsbridge.load_metadata_csv`                | 12-row conditions CSV |
| Multi-view assembler          | `omicsbridge.assemble_views`                   | inner-join on sample_id |
| MOFA shape adapter            | `ViewBundle.mofa_data()`                       | accepted by mofapy2 without reshape |
| Boxplot diagnostic            | `diagnostics.factor_scores_by_condition`       | plot 1 above |
| Heatmap diagnostic            | `diagnostics.variance_explained_heatmap`       | plot 2 above |
| Bar-chart diagnostic          | `diagnostics.top_loadings_bar`                 | plots 3 & 4 above |

The DIABLO branch (supervised path) is exercised in
`examples/banana_diablo.py`. The omicsbridge handoff there succeeds; the
downstream `mixOmics::perf()` call crashes — see **Known issues** in
[README.md](README.md). That bug is in `ML_multiomics`, not here.

---

## Source files

- Demo script: `examples/full_demo.py`
- Plot outputs: `demo_outputs/0[1-4]_*.png`
- Diagnostics module: `src/omicsbridge/diagnostics.py`
- Format spec: `src/omicsbridge/spec.py`
- Test suite (18 tests, ~0.5 s): `tests/test_banana.py`
