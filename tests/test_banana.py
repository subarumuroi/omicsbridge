"""End-to-end contract tests using small synthetic data + the real banana
export when present. Run with: pytest -q
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from omicsbridge import (
    ViewBundle,
    assemble_views,
    load_metadata_csv,
    load_view_csv,
    validate_metadata_dataframe,
    validate_view_dataframe,
)


# ── fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_views(tmp_path: Path):
    """Two small synthetic view CSVs + a metadata CSV in a temp dir."""
    prot = pd.DataFrame({
        "sample_id":      ["s1", "s2", "s3", "s4"],
        "prot__P00001":   [1.0, 2.0, 3.0, 4.0],
        "prot__P00002":   [0.1, 0.2, 0.3, np.nan],
    })
    met = pd.DataFrame({
        "sample_id":      ["s1", "s2", "s3", "s5"],   # s5 only in met
        "met__glucose":   [10.0, 11.0, 12.0, 13.0],
        "met__lactate":   [0.5, np.nan, 0.7, 0.8],
    })
    meta = pd.DataFrame({
        "sample_id": ["s1", "s2", "s3", "s4", "s5"],
        "condition": ["A", "A", "B", "B", "C"],
        "batch":     [1, 2, 1, 2, 1],
    })

    prot_path = tmp_path / "prot.csv"
    met_path  = tmp_path / "met.csv"
    meta_path = tmp_path / "metadata.csv"
    prot.to_csv(prot_path, index=False)
    met.to_csv(met_path, index=False)
    meta.to_csv(meta_path, index=False)
    return {"prot": prot_path, "met": met_path, "meta": meta_path}


# ── format spec ──────────────────────────────────────────────────────────────

class TestSpec:
    def test_validate_view_accepts_well_formed(self):
        df = pd.DataFrame({
            "sample_id":     ["s1", "s2"],
            "prot__P00001":  [1.0, 2.0],
            "prot__P00002":  [3.0, 4.0],
        })
        validate_view_dataframe(df, expect_prefix="prot__")

    def test_validate_view_rejects_missing_sample_id(self):
        df = pd.DataFrame({"prot__P1": [1.0]})
        with pytest.raises(ValueError, match="sample_id"):
            validate_view_dataframe(df)

    def test_validate_view_rejects_wrong_prefix(self):
        df = pd.DataFrame({
            "sample_id":  ["s1"],
            "prot__P1":   [1.0],
            "met__X":     [2.0],
        })
        with pytest.raises(ValueError, match="prefix"):
            validate_view_dataframe(df, expect_prefix="prot__")

    def test_validate_view_rejects_inconsistent_inferred_prefix(self):
        df = pd.DataFrame({
            "sample_id": ["s1"],
            "prot__a":   [1.0],
            "met__b":    [2.0],
        })
        with pytest.raises(ValueError, match="common prefix"):
            validate_view_dataframe(df)

    def test_validate_view_rejects_duplicate_sample_ids(self):
        df = pd.DataFrame({
            "sample_id": ["s1", "s1"],
            "prot__a":   [1.0, 2.0],
        })
        with pytest.raises(ValueError, match="duplicate"):
            validate_view_dataframe(df)

    def test_validate_metadata_rejects_missing_sample_id(self):
        df = pd.DataFrame({"condition": ["A"]})
        with pytest.raises(ValueError, match="sample_id"):
            validate_metadata_dataframe(df)


# ── io ───────────────────────────────────────────────────────────────────────

class TestIO:
    def test_load_view_csv_parses_types(self, tmp_views):
        df = load_view_csv(tmp_views["prot"], expect_prefix="prot__")
        assert list(df.columns) == ["sample_id", "prot__P00001", "prot__P00002"]
        assert df["prot__P00001"].dtype.kind == "f"
        assert pd.isna(df.loc[df.sample_id == "s4", "prot__P00002"]).item()

    def test_load_view_csv_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_view_csv(tmp_path / "nope.csv")

    def test_load_metadata_csv_preserves_dtypes(self, tmp_views):
        meta = load_metadata_csv(tmp_views["meta"])
        # Pandas may return either `object` or the newer `StringDtype` here —
        # both are valid string representations. What matters is the values
        # are strings, not numeric.
        assert all(isinstance(v, str) for v in meta["condition"])
        assert np.issubdtype(meta["batch"].dtype, np.integer)


# ── assemble ─────────────────────────────────────────────────────────────────

class TestAssemble:
    def test_inner_join_keeps_intersection(self, tmp_views):
        bundle = assemble_views(
            views={"prot": tmp_views["prot"], "met": tmp_views["met"]},
            metadata=tmp_views["meta"],
            join="inner",
            expect_prefixes={"prot": "prot__", "met": "met__"},
        )
        assert isinstance(bundle, ViewBundle)
        # s1,s2,s3 are in both views; s4 only in prot; s5 only in met
        assert bundle.sample_ids == ["s1", "s2", "s3"]
        assert bundle.arrays["prot"].shape == (3, 2)
        assert bundle.arrays["met"].shape == (3, 2)
        assert bundle.view_names == ["prot", "met"]
        assert list(bundle.metadata.index) == ["s1", "s2", "s3"]
        assert list(bundle.metadata["condition"]) == ["A", "A", "B"]

    def test_outer_join_keeps_union(self, tmp_views):
        bundle = assemble_views(
            views={"prot": tmp_views["prot"], "met": tmp_views["met"]},
            metadata=tmp_views["meta"],
            join="outer",
        )
        assert set(bundle.sample_ids) == {"s1", "s2", "s3", "s4", "s5"}
        # prot has no s5, so the s5 row should be NaN in the prot array
        i = bundle.sample_ids.index("s5")
        assert np.all(np.isnan(bundle.arrays["prot"][i, :]))
        # symmetrically for met / s4
        j = bundle.sample_ids.index("s4")
        assert np.all(np.isnan(bundle.arrays["met"][j, :]))

    def test_sample_order_is_consistent_across_views(self, tmp_views):
        bundle = assemble_views(
            views={"prot": tmp_views["prot"], "met": tmp_views["met"]},
            join="inner",
        )
        # Row 0 of every array corresponds to bundle.sample_ids[0]
        for i, sid in enumerate(bundle.sample_ids):
            # construct the "expected value" from the source CSVs
            prot = pd.read_csv(tmp_views["prot"])
            met  = pd.read_csv(tmp_views["met"])
            expected_p = prot.loc[prot.sample_id == sid, "prot__P00001"].iloc[0]
            expected_m = met .loc[met .sample_id == sid, "met__glucose" ].iloc[0]
            assert bundle.arrays["prot"][i, 0] == expected_p
            assert bundle.arrays["met"][i, 0]  == expected_m

    def test_mofa_data_shape(self, tmp_views):
        bundle = assemble_views(
            views={"prot": tmp_views["prot"], "met": tmp_views["met"]},
            join="inner",
        )
        data = bundle.mofa_data()
        # list[view][group] of (n_samples, n_features)
        assert len(data) == 2
        assert len(data[0]) == 1
        assert data[0][0].shape == (3, 2)

    def test_diablo_blocks_shape(self, tmp_views):
        bundle = assemble_views(
            views={"prot": tmp_views["prot"], "met": tmp_views["met"]},
            join="inner",
        )
        blocks = bundle.diablo_blocks()
        assert set(blocks.keys()) == {"prot", "met"}
        assert blocks["prot"].shape == (3, 2)

    def test_y_extraction(self, tmp_views):
        bundle = assemble_views(
            views={"prot": tmp_views["prot"]},
            metadata=tmp_views["meta"],
            join="inner",
        )
        y = bundle.y("condition")
        # Inner join with prot only → s1..s4
        assert list(y) == ["A", "A", "B", "B"]

    def test_empty_intersection_raises(self, tmp_path):
        a = pd.DataFrame({"sample_id": ["x"], "v__a": [1.0]})
        b = pd.DataFrame({"sample_id": ["y"], "v__a": [1.0]})
        pa, pb = tmp_path / "a.csv", tmp_path / "b.csv"
        a.to_csv(pa, index=False); b.to_csv(pb, index=False)
        with pytest.raises(ValueError, match="No samples survive"):
            assemble_views(views={"a": pa, "b": pb}, join="inner")

    def test_accepts_preloaded_dataframes(self, tmp_views):
        prot_df = load_view_csv(tmp_views["prot"])
        met_df  = load_view_csv(tmp_views["met"])
        bundle = assemble_views(
            views={"prot": prot_df, "met": met_df},
            join="inner",
        )
        assert bundle.sample_ids == ["s1", "s2", "s3"]


# ── banana smoke test (real R-exported data, if available) ───────────────────

@pytest.mark.skipif(
    not Path("/tmp/banana_metabolomics.csv").exists(),
    reason="banana export not present — run /tmp/banana_export.R first",
)
def test_banana_real_export():
    bundle = assemble_views(
        views={"met": "/tmp/banana_metabolomics.csv"},
        metadata="/tmp/banana_groups.csv",
        join="inner",
        expect_prefixes={"met": "met__"},
    )
    assert len(bundle.sample_ids) == 12
    assert bundle.arrays["met"].shape[1] == 71
    assert set(bundle.metadata["condition"].unique()) == {"Green", "Ripe", "Overripe"}
