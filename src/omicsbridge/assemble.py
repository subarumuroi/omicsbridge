"""Multi-view assembler — joins per-modality CSVs + metadata into a bundle
that downstream ML models (MOFA+, DIABLO, etc.) can consume directly.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .io import load_metadata_csv, load_view_csv
from .spec import SAMPLE_ID_COL


# Caller-supplied view input: either a path to a view CSV or a DataFrame
# that already satisfies the view contract (sample_id + prefixed features).
ViewInput = Union[str, Path, pd.DataFrame]


@dataclass
class ViewBundle:
    """Aligned multi-view data ready for a downstream model.

    Attributes
    ----------
    arrays
        ``{view_name: np.ndarray}`` of shape ``(n_samples, n_features_view)``.
        Sample order is identical across all arrays and matches ``sample_ids``.
    feature_names
        ``{view_name: list[str]}`` — column names, prefix retained
        (e.g. ``"prot__P12345"``).
    sample_ids
        Ordered sample IDs, aligned with every array's row order and with
        ``metadata`` (if non-empty).
    metadata
        Per-sample metadata indexed by ``sample_id``.  Empty DataFrame if
        no metadata file was supplied.
    view_names
        Ordered view labels.  Same as ``list(arrays.keys())`` but explicit
        for downstream APIs that need a positional order (e.g. mofapy2).
    """

    arrays: Dict[str, np.ndarray]
    feature_names: Dict[str, List[str]]
    sample_ids: List[str]
    metadata: pd.DataFrame
    view_names: List[str] = field(default_factory=list)

    # ── convenience accessors for downstream models ─────────────────────────

    def y(self, column: str) -> np.ndarray:
        """Return a 1-D label array from ``metadata[column]``, aligned with samples."""
        if self.metadata.empty:
            raise ValueError("Bundle has no metadata — cannot extract labels.")
        if column not in self.metadata.columns:
            raise KeyError(
                f"Metadata column '{column}' not found. "
                f"Available: {self.metadata.columns.tolist()}"
            )
        return self.metadata[column].to_numpy()

    def mofa_data(self) -> List[List[np.ndarray]]:
        """Return data shaped for ``mofapy2.entry_point.set_data_matrix``.

        mofapy2 expects ``list[view][group]`` of ``(n_samples, n_features)``
        arrays.  We always emit a single group ("all").
        """
        return [[self.arrays[v]] for v in self.view_names]

    def diablo_blocks(self) -> Dict[str, np.ndarray]:
        """Return data shaped for mixOmics-style DIABLO (``blocks`` kwarg).

        DIABLO expects a flat ``{view_name: array}`` dict — identical to
        :attr:`arrays`, exposed under a method name so call sites read as
        intent rather than implementation.
        """
        return dict(self.arrays)

    def summary(self) -> str:
        """One-line shape summary, useful in logs and notebooks."""
        view_part = ", ".join(
            f"{v}={a.shape[1]}" for v, a in zip(self.view_names, self.arrays.values())
        )
        return f"ViewBundle(n_samples={len(self.sample_ids)}, views=[{view_part}])"


# ── assembly ──────────────────────────────────────────────────────────────────

def assemble_views(
    views: Mapping[str, ViewInput],
    metadata: Optional[Union[str, Path, pd.DataFrame]] = None,
    *,
    join: str = "inner",
    expect_prefixes: Optional[Mapping[str, str]] = None,
    sample_order: Optional[Sequence[str]] = None,
) -> ViewBundle:
    """Load multiple view CSVs, align them on ``sample_id``, return a bundle.

    Parameters
    ----------
    views
        Mapping of view-name → CSV path or already-loaded DataFrame.
        Insertion order is preserved in :attr:`ViewBundle.view_names`.
    metadata
        Optional metadata CSV path or DataFrame.  Joined on ``sample_id``.
        When ``join="inner"`` the metadata sample set further restricts
        the bundle's samples to those present in every view *and* in
        the metadata.
    join
        ``"inner"`` (default): keep only samples present in every view
        (and metadata, if supplied).  ``"outer"``: keep the union; cells
        missing in a given view become ``NaN``.
    expect_prefixes
        Optional mapping ``{view_name: required_prefix}``.  When a view
        is loaded from a CSV its feature columns are validated against
        this prefix.  Pre-loaded DataFrames are validated too.  Views not
        listed are validated by prefix-inference.
    sample_order
        Optional explicit ordering of ``sample_id`` values.  If supplied,
        the bundle's samples are filtered to this list (in this order).
        Otherwise sample order follows the first view's row order.

    Returns
    -------
    ViewBundle
    """
    if join not in {"inner", "outer"}:
        raise ValueError("join must be 'inner' or 'outer'.")
    if not views:
        raise ValueError("`views` must contain at least one view.")

    expect_prefixes = dict(expect_prefixes or {})

    # ── load each view (path → DataFrame) and validate ──────────────────────
    loaded: Dict[str, pd.DataFrame] = {}
    feature_names: Dict[str, List[str]] = {}
    for view_name, src in views.items():
        prefix = expect_prefixes.get(view_name)
        if isinstance(src, pd.DataFrame):
            # Validate even pre-loaded DataFrames so users can't slip in
            # something off-contract.
            from .spec import validate_view_dataframe
            validate_view_dataframe(src, expect_prefix=prefix, name=view_name)
            df = src.copy()
        else:
            df = load_view_csv(src, expect_prefix=prefix)
        loaded[view_name] = df
        feature_names[view_name] = [c for c in df.columns if c != SAMPLE_ID_COL]

    # ── load metadata (optional) ────────────────────────────────────────────
    if metadata is None:
        meta_df = pd.DataFrame({SAMPLE_ID_COL: []})
    elif isinstance(metadata, pd.DataFrame):
        from .spec import validate_metadata_dataframe
        validate_metadata_dataframe(metadata, name="metadata")
        meta_df = metadata.copy()
    else:
        meta_df = load_metadata_csv(metadata)

    # ── determine sample set ────────────────────────────────────────────────
    view_sample_sets = [set(df[SAMPLE_ID_COL]) for df in loaded.values()]
    if join == "inner":
        sample_set = set.intersection(*view_sample_sets)
        if metadata is not None:
            sample_set &= set(meta_df[SAMPLE_ID_COL])
    else:
        sample_set = set.union(*view_sample_sets)
        if metadata is not None:
            sample_set |= set(meta_df[SAMPLE_ID_COL])

    if not sample_set:
        raise ValueError(
            "No samples survive the join. Check sample_id values across "
            "views and metadata."
        )

    # Preserve a deterministic order. Use the first view's order, filtered.
    first_view_order = list(loaded[next(iter(loaded))][SAMPLE_ID_COL])
    ordered = [s for s in first_view_order if s in sample_set]
    # Any samples present only in later views / metadata (possible in outer joins)
    # are appended in stable encountered order.
    for df in list(loaded.values())[1:]:
        for s in df[SAMPLE_ID_COL]:
            if s in sample_set and s not in ordered:
                ordered.append(s)
    if metadata is not None:
        for s in meta_df[SAMPLE_ID_COL]:
            if s in sample_set and s not in ordered:
                ordered.append(s)

    if sample_order is not None:
        bad = [s for s in sample_order if s not in sample_set]
        if bad:
            raise ValueError(
                f"sample_order contains IDs absent from the joined set: {bad[:5]}"
            )
        ordered = [s for s in sample_order if s in sample_set]

    # ── reindex each view to the ordered sample list ────────────────────────
    arrays: Dict[str, np.ndarray] = {}
    for view_name, df in loaded.items():
        feat_cols = feature_names[view_name]
        reindexed = (
            df.set_index(SAMPLE_ID_COL)[feat_cols].reindex(ordered)
        )
        arrays[view_name] = reindexed.to_numpy(dtype=float)

    # ── reindex metadata ─────────────────────────────────────────────────────
    if metadata is None:
        meta_aligned = pd.DataFrame(index=pd.Index(ordered, name=SAMPLE_ID_COL))
    else:
        meta_aligned = (
            meta_df.drop_duplicates(SAMPLE_ID_COL)
                   .set_index(SAMPLE_ID_COL)
                   .reindex(ordered)
        )

    return ViewBundle(
        arrays=arrays,
        feature_names=feature_names,
        sample_ids=ordered,
        metadata=meta_aligned,
        view_names=list(loaded.keys()),
    )
