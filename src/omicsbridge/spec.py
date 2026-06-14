"""omicsbridge format contract — single source of truth.

A *view CSV* is a sample-by-feature table:
  - first column ``sample_id`` (string)
  - remaining columns numeric features, all sharing a single prefix
    (e.g. ``prot__``, ``met__``, ``rna__``).  The prefix labels the modality
    so that multiple views can be concatenated without column collisions.
  - missing values encoded as empty cells.

A *metadata CSV* is a sample-by-attribute table:
  - first column ``sample_id`` (string)
  - any number of additional columns (condition labels, batches, covariates).
  - one row per sample.

These conventions are intentionally minimal so that any producer (R, Python,
hand-curated spreadsheet) can emit compatible files without depending on a
specific upstream pipeline.
"""
from __future__ import annotations

from typing import Iterable

import pandas as pd

SAMPLE_ID_COL: str = "sample_id"


# ── view CSV validation ───────────────────────────────────────────────────────

def validate_view_dataframe(
    df: pd.DataFrame,
    expect_prefix: "str | None" = None,
    *,
    name: str = "view",
) -> None:
    """Raise ``ValueError`` if ``df`` does not satisfy the view contract.

    Parameters
    ----------
    df
        DataFrame loaded from a view CSV.
    expect_prefix
        If given, every feature column must start with this prefix.  If
        ``None``, the prefix is inferred from the columns (must be unique
        and non-empty) and only checked for consistency.
    name
        Human-readable identifier used in error messages.
    """
    if SAMPLE_ID_COL not in df.columns:
        raise ValueError(
            f"{name}: expected a '{SAMPLE_ID_COL}' column. "
            f"Got columns: {df.columns.tolist()[:8]}"
        )

    feature_cols = [c for c in df.columns if c != SAMPLE_ID_COL]
    if not feature_cols:
        raise ValueError(f"{name}: no feature columns alongside '{SAMPLE_ID_COL}'.")

    # Duplicate sample IDs would silently break inner joins.
    dup = df[SAMPLE_ID_COL][df[SAMPLE_ID_COL].duplicated()].unique().tolist()
    if dup:
        raise ValueError(
            f"{name}: duplicate sample_id values: {dup[:5]}"
            + (f"  (+{len(dup) - 5} more)" if len(dup) > 5 else "")
        )

    if expect_prefix is not None:
        bad = [c for c in feature_cols if not c.startswith(expect_prefix)]
        if bad:
            raise ValueError(
                f"{name}: {len(bad)} feature column(s) lack the expected "
                f"prefix '{expect_prefix}'. First offenders: {bad[:5]}"
            )
    else:
        # Infer + sanity-check consistency.
        prefix = _infer_prefix(feature_cols)
        if prefix is None:
            raise ValueError(
                f"{name}: feature columns do not share a common prefix. "
                f"Pass `expect_prefix=...` explicitly or rename the columns. "
                f"Got: {feature_cols[:5]}"
            )


def _infer_prefix(columns: Iterable[str]) -> "str | None":
    """Return the shared ``<modality>__`` prefix or ``None`` if absent."""
    cols = list(columns)
    if not cols:
        return None
    candidates = {c.split("__", 1)[0] + "__" for c in cols if "__" in c}
    if len(candidates) != 1:
        return None
    prefix = next(iter(candidates))
    if not all(c.startswith(prefix) for c in cols):
        return None
    return prefix


# ── metadata CSV validation ───────────────────────────────────────────────────

def validate_metadata_dataframe(df: pd.DataFrame, *, name: str = "metadata") -> None:
    """Raise ``ValueError`` if ``df`` does not satisfy the metadata contract."""
    if SAMPLE_ID_COL not in df.columns:
        raise ValueError(
            f"{name}: expected a '{SAMPLE_ID_COL}' column. "
            f"Got columns: {df.columns.tolist()[:8]}"
        )
    dup = df[SAMPLE_ID_COL][df[SAMPLE_ID_COL].duplicated()].unique().tolist()
    if dup:
        raise ValueError(
            f"{name}: duplicate sample_id values: {dup[:5]}"
            + (f"  (+{len(dup) - 5} more)" if len(dup) > 5 else "")
        )
