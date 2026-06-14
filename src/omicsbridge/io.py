"""CSV loaders for view and metadata files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .spec import (
    SAMPLE_ID_COL,
    validate_metadata_dataframe,
    validate_view_dataframe,
)


def load_view_csv(
    fpath: "str | Path",
    expect_prefix: "str | None" = None,
) -> pd.DataFrame:
    """Read a view CSV (sample_id + prefixed numeric feature columns).

    Parameters
    ----------
    fpath
        Path to the CSV file.
    expect_prefix
        If supplied, validate that every feature column starts with this
        prefix (e.g. ``"prot__"``).  If ``None``, the prefix is inferred
        and required to be consistent across all feature columns.

    Returns
    -------
    pd.DataFrame
        ``sample_id`` column plus float-valued feature columns.  Empty
        cells become ``NaN``.

    Raises
    ------
    FileNotFoundError
        If ``fpath`` does not exist.
    ValueError
        If the file violates the omicsbridge view contract (see
        :mod:`omicsbridge.spec`).
    """
    fpath = Path(fpath)
    if not fpath.exists():
        raise FileNotFoundError(f"view CSV not found: {fpath}")

    # Read everything as str so empty cells stay distinguishable until
    # we explicitly cast feature columns to float.
    df = pd.read_csv(fpath, dtype=str)
    validate_view_dataframe(df, expect_prefix=expect_prefix, name=fpath.name)

    feature_cols = [c for c in df.columns if c != SAMPLE_ID_COL]
    df[feature_cols] = (
        df[feature_cols].replace("", np.nan).astype(float)
    )
    return df


def load_metadata_csv(fpath: "str | Path") -> pd.DataFrame:
    """Read a metadata CSV (``sample_id`` + arbitrary attribute columns).

    Attribute columns are returned with their inferred dtypes (no type
    coercion is performed — categorical labels stay as strings, numeric
    covariates stay numeric).

    Raises
    ------
    FileNotFoundError, ValueError
        See :func:`load_view_csv`.
    """
    fpath = Path(fpath)
    if not fpath.exists():
        raise FileNotFoundError(f"metadata CSV not found: {fpath}")
    df = pd.read_csv(fpath)
    validate_metadata_dataframe(df, name=fpath.name)
    return df
