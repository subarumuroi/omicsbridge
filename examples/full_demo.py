"""End-to-end demo: IdeaBio R preprocessing → omicsbridge → MOFA+ → plots.

Produces three PNGs in ./demo_outputs/:
    01_factor_scores_by_condition.png
    02_variance_explained_heatmap.png
    03_top_loadings_F1.png
    04_top_loadings_F2.png

Pre-requisites: run the R export step first (see examples/banana_mofa.py
docstring) to produce /tmp/banana_metabolomics.csv and /tmp/banana_groups.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # headless backend so this runs in any shell
import matplotlib.pyplot as plt

from omicsbridge import assemble_views
from omicsbridge.diagnostics import (
    factor_scores_by_condition,
    top_loadings_bar,
    variance_explained_heatmap,
)


# ── output dir ───────────────────────────────────────────────────────────────
OUT = Path(__file__).resolve().parent.parent / "demo_outputs"
OUT.mkdir(exist_ok=True)


def main():
    # ── 1. Assemble ──────────────────────────────────────────────────────────
    bundle = assemble_views(
        views={"metabolomics": "/tmp/banana_metabolomics.csv"},
        metadata="/tmp/banana_groups.csv",
        join="inner",
        expect_prefixes={"metabolomics": "met__"},
    )
    print(f"[1] {bundle.summary()}")
    print(f"    conditions: {bundle.metadata['condition'].value_counts().to_dict()}")

    # ── 2. Fit MOFA+ ────────────────────────────────────────────────────────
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

    Z = ent.model.nodes["Z"].getExpectation()                # (n_samples, K)
    W = ent.model.nodes["W"].getExpectation()[0]              # (n_features, K)
    K = Z.shape[1]
    factor_cols = [f"F{k+1}" for k in range(K)]

    # ── 3. Build factor + R² DataFrames ──────────────────────────────────────
    factors_df = pd.DataFrame(Z, columns=factor_cols)
    factors_df["sample_id"] = bundle.sample_ids

    X = bundle.arrays["metabolomics"]
    r2 = pd.DataFrame(
        index=factor_cols,
        columns=bundle.view_names,
        dtype=float,
    )
    for k in range(K):
        Xk = np.outer(Z[:, k], W[:, k])
        r2.iloc[k, 0] = 1 - np.nansum((X - Xk) ** 2) / np.nansum(X ** 2)

    print(f"[2] R² per factor:\n{r2.to_string()}")

    mean_by_cond = (
        factors_df.merge(bundle.metadata.reset_index(), on="sample_id")
                  .groupby("condition")[factor_cols].mean().round(2)
    )
    print(f"[3] Mean factor scores by condition:\n{mean_by_cond.to_string()}")

    # ── 4. Diagnostic plots ──────────────────────────────────────────────────
    # 4a. factor scores by condition
    ax = factor_scores_by_condition(
        factors=factors_df,
        metadata=bundle.metadata,
        condition_col="condition",
        factor_cols=factor_cols[:3],     # F1..F3 (F4/F5 ≈ 0)
    )
    ax.set_title("MOFA factor scores by ripening stage")
    plt.tight_layout()
    plt.savefig(OUT / "01_factor_scores_by_condition.png", dpi=130)
    plt.close()
    print(f"[4a] wrote {OUT / '01_factor_scores_by_condition.png'}")

    # 4b. variance explained heatmap
    ax = variance_explained_heatmap(r2)
    ax.set_title("Variance explained (R²)")
    plt.tight_layout()
    plt.savefig(OUT / "02_variance_explained_heatmap.png", dpi=130)
    plt.close()
    print(f"[4b] wrote {OUT / '02_variance_explained_heatmap.png'}")

    # 4c. top loadings on F1
    loadings_df = pd.DataFrame(
        W, index=bundle.feature_names["metabolomics"], columns=factor_cols
    )
    ax = top_loadings_bar(loadings_df["F1"], n=10)
    ax.set_title("Top 10 |loadings| on F1 (ripening axis)")
    plt.tight_layout()
    plt.savefig(OUT / "03_top_loadings_F1.png", dpi=130)
    plt.close()
    print(f"[4c] wrote {OUT / '03_top_loadings_F1.png'}")

    # 4d. top loadings on F2
    ax = top_loadings_bar(loadings_df["F2"], n=10)
    ax.set_title("Top 10 |loadings| on F2 (Ripe vs Overripe)")
    plt.tight_layout()
    plt.savefig(OUT / "04_top_loadings_F2.png", dpi=130)
    plt.close()
    print(f"[4d] wrote {OUT / '04_top_loadings_F2.png'}")

    print("\nDONE. All outputs in:", OUT)


if __name__ == "__main__":
    main()
