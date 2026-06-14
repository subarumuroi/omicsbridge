"""4-view banana → MOFA+ using omicsbridge.

Source data: ML_multiomics/data/badata-*.csv (4 modalities, 9–12 samples each,
3 ripening conditions: Green / Ripe / Overripe).  These CSVs do NOT follow the
omicsbridge contract (no sample_id column, no feature prefix); this script
converts them in-memory and then runs the standard omicsbridge pipeline.

Demonstrates two things:
  1. omicsbridge is sample-ID-agnostic (works with `Green-1` style IDs;
     no bioreactor F#C#R#T# assumption).
  2. True multi-view MOFA: 4 modalities aligned on shared samples and fit
     jointly.

Run:
    python examples/banana_4view_mofa.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from omicsbridge import assemble_views
from omicsbridge.diagnostics import (
    factor_scores_by_condition,
    top_loadings_bar,
    variance_explained_heatmap,
)


# ── source files (ML_multiomics format: Sample, Groups, <features...>) ──────
ML_DATA = Path("/Users/s/PhD/gitrepo/ML_multiomics/data")
SOURCES = {
    "aa":    ("badata-amino-acids.csv",       "aa__"),
    "aroma": ("badata-aromatics.csv",         "aroma__"),
    "met":   ("badata-metabolomics.csv",      "met__"),
    "prot":  ("badata-proteomics-imputed.csv", "prot__"),
}

OUT = Path(__file__).resolve().parent.parent / "demo_outputs"
OUT.mkdir(exist_ok=True)
TMP = Path("/tmp")


# ── 1. convert ML_multiomics CSVs → omicsbridge contract ────────────────────
def convert_ml_csv(src: Path, prefix: str) -> tuple[pd.DataFrame, pd.Series]:
    """Read an ML_multiomics-format banana CSV; return (view_df, condition_series).

    Input format:  Sample, Groups, feat1, feat2, ...
    Output format: sample_id, {prefix}feat1, {prefix}feat2, ...
    """
    # `utf-8-sig` strips the BOM character some of these files start with.
    df = pd.read_csv(src, encoding="utf-8-sig")
    # 'NaN' string in proteomics file → real NaN; leave numeric NA as-is.
    df = df.replace({"NaN": np.nan})

    sample_id = df["Sample"].astype(str)
    condition = pd.Series(df["Groups"].astype(str).values, index=sample_id,
                          name="condition")

    feat = df.drop(columns=["Sample", "Groups"])
    feat.columns = [f"{prefix}{c}" for c in feat.columns]

    # Coerce features to float so omicsbridge's validators accept them.
    for c in feat.columns:
        feat[c] = pd.to_numeric(feat[c], errors="coerce")

    # ── per-view preprocessing: log2(x+1) + per-feature z-score ──
    # Without this MOFA fits raw magnitudes (amino-acid peaks in the 50k
    # range, aromatic peaks in the 0-2 range) and the R² accounting becomes
    # meaningless.  Identical to the IdeaBio R pipeline used in the single-
    # view demo.
    arr = feat.to_numpy(dtype=float)
    arr = np.where(arr > -1, np.log2(arr.clip(min=0) + 1), np.nan)
    mu  = np.nanmean(arr, axis=0)
    sd  = np.nanstd(arr, axis=0)
    sd[sd == 0] = 1.0          # avoid divide-by-zero on constant features
    arr = (arr - mu) / sd
    feat = pd.DataFrame(arr, columns=feat.columns)

    feat.insert(0, "sample_id", sample_id.values)
    return feat, condition


def main():
    print(f"[1] Converting 4 ML_multiomics CSVs → omicsbridge format")
    view_dfs: dict[str, pd.DataFrame] = {}
    cond_series: list[pd.Series] = []
    for view_name, (fname, prefix) in SOURCES.items():
        df, cond = convert_ml_csv(ML_DATA / fname, prefix)
        view_dfs[view_name] = df
        cond_series.append(cond)
        print(f"    {view_name:6s}  {df.shape[0]:3d} samples × "
              f"{df.shape[1]-1:5d} features  (prefix '{prefix}')")

    # Reconcile condition labels across files (they agree).
    cond_all = pd.concat(cond_series).groupby(level=0).first()
    metadata = pd.DataFrame({
        "sample_id": cond_all.index.values,
        "condition": cond_all.values,
    })
    metadata.to_csv(TMP / "banana_4view_metadata.csv", index=False)
    print(f"\n[2] Metadata: {len(metadata)} samples, "
          f"conditions = {dict(metadata['condition'].value_counts())}")

    # ── 3. omicsbridge assembly ─────────────────────────────────────────────
    bundle = assemble_views(
        views=view_dfs,                      # pass DataFrames directly
        metadata=metadata,
        join="inner",                        # only samples present in ALL views
        expect_prefixes={k: p for k, (_, p) in SOURCES.items()},
    )
    print(f"\n[3] {bundle.summary()}")
    print(f"    samples used: {bundle.sample_ids}")

    # ── 4. fit MOFA+ ────────────────────────────────────────────────────────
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
    ent.set_train_options(iter=300, convergence_mode="medium",
                          verbose=False, seed=1)
    ent.build()
    ent.run()

    Z = ent.model.nodes["Z"].getExpectation()
    Ws = ent.model.nodes["W"].getExpectation()  # list, one per view
    K = Z.shape[1]
    factor_cols = [f"F{k+1}" for k in range(K)]

    # ── 5. variance explained per (view, factor) ────────────────────────────
    r2 = pd.DataFrame(index=factor_cols, columns=bundle.view_names, dtype=float)
    for v_idx, view_name in enumerate(bundle.view_names):
        X = bundle.arrays[view_name]
        W = Ws[v_idx]
        for k in range(K):
            Xk = np.outer(Z[:, k], W[:, k])
            denom = np.nansum(X ** 2)
            r2.iloc[k, v_idx] = (1 - np.nansum((X - Xk) ** 2) / denom) if denom else 0

    print(f"\n[4] R² per (view, factor):")
    print(r2.round(3).to_string())

    # ── 6. factor scores by condition ───────────────────────────────────────
    factors_df = pd.DataFrame(Z, columns=factor_cols)
    factors_df["sample_id"] = bundle.sample_ids
    by_cond = (factors_df.merge(bundle.metadata.reset_index(), on="sample_id")
                          .groupby("condition")[factor_cols].mean().round(2))
    print(f"\n[5] Mean factor scores by ripening stage:")
    print(by_cond.to_string())

    # ── 7. plots ────────────────────────────────────────────────────────────
    ax = factor_scores_by_condition(
        factors=factors_df, metadata=bundle.metadata,
        condition_col="condition", factor_cols=factor_cols[:3],
    )
    ax.set_title("4-view MOFA factor scores by ripening stage")
    plt.tight_layout(); plt.savefig(OUT / "05_4view_factor_scores.png", dpi=130); plt.close()

    ax = variance_explained_heatmap(r2)
    ax.set_title("Variance explained — 4-view banana MOFA")
    plt.tight_layout(); plt.savefig(OUT / "06_4view_variance_explained.png", dpi=130); plt.close()

    # F1 top loadings per view (which modality drives F1?)
    fig, axes = plt.subplots(1, len(bundle.view_names),
                              figsize=(4.5 * len(bundle.view_names), 4))
    for ax_, (v_idx, view_name) in zip(axes, enumerate(bundle.view_names)):
        W = Ws[v_idx]
        loadings = pd.Series(W[:, 0],
                              index=bundle.feature_names[view_name])
        top_loadings_bar(loadings, n=8, ax=ax_)
        ax_.set_title(f"F1 top — {view_name}", fontsize=10)
    plt.tight_layout()
    plt.savefig(OUT / "07_4view_F1_loadings_per_view.png", dpi=130)
    plt.close()

    print(f"\n[6] Plots written to {OUT}/")
    print("    05_4view_factor_scores.png")
    print("    06_4view_variance_explained.png")
    print("    07_4view_F1_loadings_per_view.png")


if __name__ == "__main__":
    main()
