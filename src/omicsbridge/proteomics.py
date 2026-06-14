"""Protein-group disambiguation for proteomics enrichment workflows.

Spectronaut and similar DIA tools report some proteins as *protein groups* —
a single row of evidence labelled with multiple UniProt accessions joined by
a delimiter (``"A0A0S1RRG8;A0A4S8I5J9"``).  Downstream enrichment tools
(clusterProfiler, fgsea, …) operate per-accession and need the group
exploded into individual rows.

The protocol implemented here mirrors the IdeaBio R helper
``split_candidates_uniprotids()`` in ``StandardOmicAnalyses/R/clusterprofiler.R``,
with one explicit addition: deduplication.

IdeaBio convention (from the R vignettes)
-----------------------------------------
1. **Expand**: each protein-group row → N rows, one per accession.
2. **Replicate**: the value column (fold-change, MOFA loading, …) is copied
   verbatim onto each of the N expanded rows.  No dilution by group size, no
   canonical-accession selection.  Philosophy: every accession in the group
   is "credited" with the full group-level signal.

What IdeaBio leaves unspecified
-------------------------------
Dedup.  If accession ``A`` appears in two different protein groups (say
``A;B`` and ``A;C``), the IdeaBio long table contains ``A`` twice with two
different values.  The vignettes pass this named vector with duplicates
straight to clusterProfiler; behaviour there depends on engine version
(``fgsea`` historically silently kept the last value).

:func:`expand_protein_groups` makes the choice explicit via the ``dedup``
argument.  The default ``"max_abs"`` keeps the row with the largest absolute
value (preserves sign of the strongest signal — matches the "credit the
strongest evidence" spirit of the IdeaBio expansion step).
"""
from __future__ import annotations

from typing import Iterable, Literal, Union

import numpy as np
import pandas as pd

DedupStrategy = Literal["max_abs", "mean", "first", "none"]
_VALID_DEDUP = ("max_abs", "mean", "first", "none")


def expand_protein_groups(
    df: pd.DataFrame,
    accession_col: str,
    value_col: str,
    *,
    delimiter: str = ";",
    dedup: DedupStrategy = "max_abs",
    drop_empty: bool = True,
    strip_prefix: "str | None" = None,
) -> pd.DataFrame:
    """Explode protein-group rows into per-accession rows (IdeaBio protocol).

    Parameters
    ----------
    df
        Input DataFrame.  Must contain ``accession_col`` and ``value_col``.
    accession_col
        Name of the column holding the (possibly delimiter-joined)
        accessions.  Typical values: ``"UniProtIds"`` (Spectronaut),
        ``"feature"`` (MOFA loading_summary with the ``prot__`` prefix).
    value_col
        Name of the column whose value should be replicated across each
        expanded row.  Typical values: ``"AVG Log2 Ratio"``,
        ``"mean_loading"``.
    delimiter
        Separator inside ``accession_col``.  Spectronaut uses ``";"``.
    dedup
        How to collapse repeated accessions that appear in more than one
        group after expansion:

        - ``"max_abs"`` *(default)*: keep the row with the largest absolute
          ``value_col`` (preserves sign of the strongest signal).
        - ``"mean"``: average the values (signed mean — may cancel).
        - ``"first"``: keep the first occurrence (input order).
        - ``"none"``: leave duplicates in place (matches IdeaBio's
          un-deduplicated vignette behaviour — use only if the downstream
          tool tolerates duplicates).
    drop_empty
        If ``True`` (default), drop rows where the accession parses to an
        empty string (e.g. trailing delimiters or single-empty-token rows).
    strip_prefix
        If supplied, strip this prefix from each accession after splitting
        (e.g. ``"prot__"`` for MOFA loading_summary feature names).  Only
        the prefix is removed; the remainder of the column is left as the
        delimiter-joined string and split as usual.

    Returns
    -------
    pd.DataFrame
        Long-format DataFrame with at least the columns
        ``[accession_col, value_col]``.  All other columns from ``df`` are
        carried through (replicated for each expanded row), then collapsed
        by the dedup rule using ``accession_col`` as the key.

    Notes
    -----
    The expansion mirrors the R one-liner from
    ``StandardOmicAnalyses/R/clusterprofiler.R``:

        c1 <- split_candidates_uniprotids(candidates, "AVG Log2 Ratio")
        prot_list <- c1$vals
        names(prot_list) <- c1$uniprot_ids

    with the dedup step added explicitly.
    """
    if dedup not in _VALID_DEDUP:
        raise ValueError(f"dedup must be one of {_VALID_DEDUP}; got {dedup!r}.")
    if accession_col not in df.columns:
        raise KeyError(f"accession_col {accession_col!r} not in DataFrame columns.")
    if value_col not in df.columns:
        raise KeyError(f"value_col {value_col!r} not in DataFrame columns.")

    work = df.copy()

    # Optionally strip a leading prefix (e.g. 'prot__') from each cell.
    if strip_prefix:
        work[accession_col] = (
            work[accession_col].astype(str)
                                .str.replace(f"^{strip_prefix}", "", regex=True)
        )

    # Explode delimiter-joined accessions.  pandas .str.split + .explode does
    # exactly what split_candidates_uniprotids does in R: one row per token,
    # value column carried (replicated) automatically by .explode().
    work[accession_col] = work[accession_col].astype(str).str.split(delimiter)
    long = work.explode(accession_col, ignore_index=True)
    long[accession_col] = long[accession_col].str.strip()

    if drop_empty:
        long = long[long[accession_col].str.len() > 0].reset_index(drop=True)

    # Dedup.  ``"none"`` returns the long table verbatim.
    if dedup == "none":
        return long

    if dedup == "max_abs":
        # Pick the row index whose |value| is largest, per accession.
        idx = (
            long.assign(_abs=long[value_col].abs())
                .groupby(accession_col, sort=False, dropna=False)["_abs"]
                .idxmax()
        )
        out = long.loc[idx].drop(columns=[]).reset_index(drop=True)
        return out

    if dedup == "first":
        return long.drop_duplicates(subset=accession_col, keep="first").reset_index(drop=True)

    if dedup == "mean":
        # Mean numeric value per accession; for non-numeric columns keep the
        # first observation (mirrors how clusterProfiler users typically reduce).
        numeric_cols = long.select_dtypes(include=[np.number]).columns.tolist()
        agg: dict = {c: ("mean" if c in numeric_cols else "first")
                     for c in long.columns if c != accession_col}
        return long.groupby(accession_col, sort=False, as_index=False).agg(agg)

    raise AssertionError("unreachable")  # pragma: no cover


def expansion_report(
    df_before: pd.DataFrame,
    df_after: pd.DataFrame,
    accession_col: str,
) -> str:
    """Return a one-line summary of what an expansion did.

    Useful to log next to the call so users can see how many rows changed
    and how many accessions were absorbed by dedup.

    Example output:
        "Expanded 487 rows → 1213 accessions (max_abs dedup kept 1187 unique)"
    """
    n_in = len(df_before)
    n_long = (
        df_before[accession_col].astype(str).str.split(";").apply(len).sum()
    )
    n_out = len(df_after)
    n_unique = df_after[accession_col].nunique()
    return (
        f"Expanded {n_in} group(s) → {n_long} accession occurrence(s); "
        f"dedup kept {n_out} row(s) covering {n_unique} unique accession(s)."
    )
