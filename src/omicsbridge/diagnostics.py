"""Format-agnostic diagnostic helpers.

These operate on plain DataFrames / arrays and make no assumption about
which model produced the factors or loadings.  matplotlib / seaborn are
imported lazily so that ``omicsbridge`` itself is usable in environments
without a plotting stack.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd


# ── helpers ──────────────────────────────────────────────────────────────────

def _require_pyplot():
    try:
        import matplotlib.pyplot as plt  # noqa: F401
        return plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "matplotlib is required for plotting helpers. "
            "Install with: pip install 'omicsbridge[plot]'"
        ) from exc


# ── factor scores ────────────────────────────────────────────────────────────

def factor_scores_by_condition(
    factors: pd.DataFrame,
    metadata: pd.DataFrame,
    condition_col: str,
    factor_cols: Optional[Sequence[str]] = None,
    ax=None,
):
    """Boxplot factor scores grouped by ``condition_col``.

    Parameters
    ----------
    factors
        DataFrame with one column per factor and a ``sample_id`` column
        OR with samples on the index named ``sample_id``.
    metadata
        DataFrame indexed by ``sample_id`` (or carrying a ``sample_id``
        column) containing ``condition_col``.
    condition_col
        Metadata column to group by.
    factor_cols
        Subset of factor column names to plot.  ``None`` → all numeric
        columns in ``factors``.
    ax
        Existing matplotlib Axes.  ``None`` → new figure.

    Returns
    -------
    matplotlib.axes.Axes
    """
    plt = _require_pyplot()
    f = _ensure_sample_id_col(factors).copy()
    m = _ensure_sample_id_col(metadata)[["sample_id", condition_col]]
    merged = f.merge(m, on="sample_id")

    if factor_cols is None:
        factor_cols = [c for c in f.columns
                       if c != "sample_id" and np.issubdtype(f[c].dtype, np.number)]

    long = merged.melt(
        id_vars=["sample_id", condition_col],
        value_vars=list(factor_cols),
        var_name="factor",
        value_name="score",
    )
    if ax is None:
        _, ax = plt.subplots(figsize=(1.6 * len(factor_cols) + 2, 4))

    # Hand-rolled grouped boxplot — avoids a seaborn dependency.
    factor_order = list(factor_cols)
    cond_order = list(long[condition_col].dropna().unique())
    width = 0.8 / max(1, len(cond_order))
    for i, cond in enumerate(cond_order):
        positions = []
        data = []
        for j, fac in enumerate(factor_order):
            sub = long[(long["factor"] == fac) & (long[condition_col] == cond)]["score"]
            data.append(sub.dropna().to_numpy())
            positions.append(j + (i - (len(cond_order) - 1) / 2) * width)
        ax.boxplot(data, positions=positions, widths=width * 0.85,
                   patch_artist=True,
                   boxprops=dict(facecolor=f"C{i}", alpha=0.5),
                   medianprops=dict(color="black"))
    ax.set_xticks(range(len(factor_order)))
    ax.set_xticklabels(factor_order)
    ax.set_ylabel("factor score")
    ax.set_xlabel("")
    # Legend
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=f"C{i}", alpha=0.5,
                             edgecolor="black")
               for i in range(len(cond_order))]
    ax.legend(handles, cond_order, title=condition_col, frameon=False,
              loc="best", fontsize="small")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


# ── variance explained ───────────────────────────────────────────────────────

def variance_explained_heatmap(
    r2: pd.DataFrame,
    ax=None,
    cmap: str = "viridis",
):
    """Heatmap of variance explained (R²) per factor × view.

    Parameters
    ----------
    r2
        DataFrame with rows = factors, columns = views, values = R² in [0, 1].
    """
    plt = _require_pyplot()
    if ax is None:
        _, ax = plt.subplots(figsize=(1.2 * len(r2.columns) + 2,
                                       0.4 * len(r2) + 2))
    im = ax.imshow(r2.to_numpy(), aspect="auto", cmap=cmap, vmin=0)
    ax.set_xticks(range(len(r2.columns)))
    ax.set_xticklabels(r2.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(r2.index)))
    ax.set_yticklabels(r2.index)
    for i in range(r2.shape[0]):
        for j in range(r2.shape[1]):
            v = r2.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if v > 0.5 else "black", fontsize=8)
    plt.colorbar(im, ax=ax, label="R²", fraction=0.04, pad=0.02)
    ax.set_xlabel("view")
    ax.set_ylabel("factor")
    return ax


# ── top loadings ─────────────────────────────────────────────────────────────

def top_loadings_bar(
    loadings: pd.DataFrame,
    n: int = 10,
    ax=None,
):
    """Horizontal bar chart of the top-|loading| features.

    Parameters
    ----------
    loadings
        Single-column DataFrame (one factor's loadings) or a Series
        indexed by feature name.
    n
        Number of features to show.
    """
    plt = _require_pyplot()
    if isinstance(loadings, pd.DataFrame):
        if loadings.shape[1] != 1:
            raise ValueError("Pass a single-factor loadings Series/DataFrame.")
        s = loadings.iloc[:, 0]
    else:
        s = loadings
    top = s.reindex(s.abs().sort_values(ascending=False).index).head(n)[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 0.32 * len(top) + 1))
    colors = ["#d62728" if v < 0 else "#1f77b4" for v in top]
    ax.barh(range(len(top)), top.to_numpy(), color=colors)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index, fontsize=8)
    ax.axvline(0, color="black", lw=0.5)
    ax.set_xlabel("loading")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


# ── internal ─────────────────────────────────────────────────────────────────

def _ensure_sample_id_col(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` guaranteed to have a ``sample_id`` column."""
    if "sample_id" in df.columns:
        return df
    if df.index.name == "sample_id":
        return df.reset_index()
    raise ValueError("DataFrame must carry a 'sample_id' column or index.")
