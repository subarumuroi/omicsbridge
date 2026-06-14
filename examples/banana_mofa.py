"""banana_gc → MOFA+ end-to-end using only omicsbridge.

Prerequisite: run the R-side export first to produce the CSVs:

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
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from omicsbridge import assemble_views

VIEW_CSV = "/tmp/banana_metabolomics.csv"
META_CSV = "/tmp/banana_groups.csv"


def main():
    # 1) Assemble — one view, one metadata file.
    bundle = assemble_views(
        views={"metabolomics": VIEW_CSV},
        metadata=META_CSV,
        join="inner",
        expect_prefixes={"metabolomics": "met__"},
    )
    print("bundle:", bundle.summary())
    print("conditions:", bundle.metadata["condition"].value_counts().to_dict())

    # 2) Fit MOFA+ from the bundle directly.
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
    ent.set_model_options(factors=5, spikeslab_weights=True, ard_weights=True)
    ent.set_train_options(iter=200, convergence_mode="medium", verbose=False, seed=1)
    ent.build()
    ent.run()

    # 3) Pull factors + show separation by condition.
    Z = ent.model.nodes["Z"].getExpectation()
    W = ent.model.nodes["W"].getExpectation()[0]

    factors = pd.DataFrame(Z, columns=[f"F{k+1}" for k in range(Z.shape[1])])
    factors["sample_id"] = bundle.sample_ids
    merged = factors.merge(bundle.metadata.reset_index(), on="sample_id")

    print("\nMean factor scores by condition:")
    print(merged.groupby("condition")[[f"F{k+1}" for k in range(Z.shape[1])]]
                .mean().round(2).to_string())

    # 4) Variance explained per factor.
    X = bundle.arrays["metabolomics"]
    print("\nR² per factor:")
    for k in range(Z.shape[1]):
        Xk = np.outer(Z[:, k], W[:, k])
        r2 = 1 - np.nansum((X - Xk) ** 2) / np.nansum(X ** 2)
        print(f"  F{k+1}: {r2:.3f}")


if __name__ == "__main__":
    main()
