"""Tests for omicsbridge.proteomics.expand_protein_groups.

Includes synthetic-input correctness tests and a parity test against
IdeaBio's ``split_candidates_uniprotids`` running on the real
``banana_candidates`` dataset, when R is available.
"""
from __future__ import annotations

import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from omicsbridge import expand_protein_groups, expansion_report


# ── synthetic-input tests ────────────────────────────────────────────────────

@pytest.fixture
def small_groups():
    """Three protein groups; accession 'A' appears in two groups."""
    return pd.DataFrame({
        "UniProtIds":     ["A;B", "A;C", "D"],
        "AVG Log2 Ratio": [ 0.5,   -0.3, 1.2],
        "Comparison":     ["g1",  "g1", "g1"],
    })


class TestExpansion:
    def test_explodes_groups_one_row_per_accession_no_dedup(self, small_groups):
        out = expand_protein_groups(
            small_groups, "UniProtIds", "AVG Log2 Ratio", dedup="none"
        )
        # 2 + 2 + 1 = 5 rows
        assert len(out) == 5
        assert list(out["UniProtIds"]) == ["A", "B", "A", "C", "D"]
        # values replicated across each group
        assert list(out["AVG Log2 Ratio"]) == [0.5, 0.5, -0.3, -0.3, 1.2]
        # other columns carried through
        assert list(out["Comparison"]) == ["g1"] * 5

    def test_max_abs_picks_strongest_signed(self, small_groups):
        out = expand_protein_groups(
            small_groups, "UniProtIds", "AVG Log2 Ratio", dedup="max_abs"
        )
        # A appeared twice (+0.5, -0.3); max_abs keeps +0.5 (|0.5| > |0.3|)
        rows = out.set_index("UniProtIds")
        assert rows.loc["A", "AVG Log2 Ratio"] == 0.5
        assert rows.loc["B", "AVG Log2 Ratio"] == 0.5
        assert rows.loc["C", "AVG Log2 Ratio"] == -0.3
        assert rows.loc["D", "AVG Log2 Ratio"] == 1.2
        # 4 unique accessions, 4 rows
        assert len(out) == 4

    def test_mean_can_cancel_signs(self, small_groups):
        out = expand_protein_groups(
            small_groups, "UniProtIds", "AVG Log2 Ratio", dedup="mean"
        )
        rows = out.set_index("UniProtIds")
        # mean of +0.5 and -0.3 = +0.1
        assert rows.loc["A", "AVG Log2 Ratio"] == pytest.approx(0.1)

    def test_first_preserves_input_order(self, small_groups):
        out = expand_protein_groups(
            small_groups, "UniProtIds", "AVG Log2 Ratio", dedup="first"
        )
        rows = out.set_index("UniProtIds")
        # A's first occurrence in the long table is from the first row → +0.5
        assert rows.loc["A", "AVG Log2 Ratio"] == 0.5

    def test_strip_prefix(self):
        df = pd.DataFrame({
            "feature":      ["prot__A;B", "prot__C"],
            "mean_loading": [0.7, -0.4],
        })
        out = expand_protein_groups(
            df, "feature", "mean_loading", strip_prefix="prot__"
        )
        assert set(out["feature"]) == {"A", "B", "C"}

    def test_drop_empty_handles_trailing_delimiters(self):
        df = pd.DataFrame({
            "ids": ["A;B;", ";C", "D"],
            "val": [1.0, 2.0, 3.0],
        })
        out = expand_protein_groups(df, "ids", "val", drop_empty=True)
        assert set(out["ids"]) == {"A", "B", "C", "D"}

    def test_invalid_dedup_raises(self, small_groups):
        with pytest.raises(ValueError, match="dedup"):
            expand_protein_groups(small_groups, "UniProtIds", "AVG Log2 Ratio",
                                  dedup="weird")

    def test_missing_columns_raise(self, small_groups):
        with pytest.raises(KeyError, match="accession_col"):
            expand_protein_groups(small_groups, "nope", "AVG Log2 Ratio")
        with pytest.raises(KeyError, match="value_col"):
            expand_protein_groups(small_groups, "UniProtIds", "nope")


def test_expansion_report_describes_dedup(small_groups):
    out = expand_protein_groups(
        small_groups, "UniProtIds", "AVG Log2 Ratio", dedup="max_abs"
    )
    msg = expansion_report(small_groups, out, "UniProtIds")
    assert "3 group" in msg
    assert "5 accession occurrence" in msg
    assert "4 unique" in msg


# ── parity test against IdeaBio's R function on real banana_candidates ──────

R_AVAILABLE = shutil.which("Rscript") is not None
BANANA_RDA = Path("/Users/s/PhD/gitrepo/StandardOmicAnalyses/data/banana_candidates.rda")


@pytest.mark.skipif(
    not R_AVAILABLE or not BANANA_RDA.exists(),
    reason="Rscript or banana_candidates.rda not available",
)
def test_parity_with_ideabio_split_candidates_uniprotids(tmp_path):
    """Python expansion should produce the same long table as IdeaBio's R one
    (with dedup='none').  This pins us to the published protocol."""

    out_r_csv = tmp_path / "ideabio_split.csv"
    out_pyref_csv = tmp_path / "ideabio_input.csv"

    # Run IdeaBio R function on banana_candidates → write the long table to CSV.
    r_script = textwrap.dedent(f"""
        suppressPackageStartupMessages({{
            library(assertthat); library(data.table)
        }})
        source("/Users/s/PhD/gitrepo/StandardOmicAnalyses/R/clusterprofiler.R")
        load("{BANANA_RDA}")
        # Filter to a single comparison so the test is deterministic & cheap.
        comp <- unique(banana_candidates$`Comparison (group1/group2)`)[1]
        sub  <- banana_candidates[banana_candidates$`Comparison (group1/group2)` == comp, ]
        write.csv(data.frame(UniProtIds = sub$UniProtIds,
                             value      = sub$`AVG Log2 Ratio`),
                  "{out_pyref_csv}", row.names = FALSE)
        out <- split_candidates_uniprotids(sub, "AVG Log2 Ratio")
        write.csv(out, "{out_r_csv}", row.names = FALSE)
    """)
    res = subprocess.run(
        ["Rscript", "-e", r_script], capture_output=True, text=True
    )
    assert res.returncode == 0, f"R failed:\n{res.stderr}"

    # Python side: read the original (un-expanded) subset and run our function.
    pyref = pd.read_csv(out_pyref_csv)
    py_long = expand_protein_groups(
        pyref, "UniProtIds", "value", dedup="none", drop_empty=False
    )

    r_long = pd.read_csv(out_r_csv).rename(
        columns={"uniprot_ids": "UniProtIds", "vals": "value"}
    )

    # Compare as multisets (order may differ between R and pandas paths).
    py_pairs = sorted(zip(py_long["UniProtIds"], py_long["value"].round(8)))
    r_pairs  = sorted(zip(r_long ["UniProtIds"], r_long ["value"].round(8)))
    assert py_pairs == r_pairs, (
        f"Parity mismatch: Python has {len(py_pairs)} pairs, R has {len(r_pairs)}.\n"
        f"Diff (first 5 only in Py): {sorted(set(py_pairs) - set(r_pairs))[:5]}\n"
        f"Diff (first 5 only in R):  {sorted(set(r_pairs) - set(py_pairs))[:5]}"
    )
