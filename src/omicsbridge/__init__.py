"""omicsbridge — handoff format between R omics pipelines and Python ML pipelines.

See README.md for the CSV contract.
"""
from .io import load_view_csv, load_metadata_csv
from .assemble import ViewBundle, assemble_views
from .proteomics import expand_protein_groups, expansion_report
from .spec import (
    SAMPLE_ID_COL,
    validate_view_dataframe,
    validate_metadata_dataframe,
)

__all__ = [
    "SAMPLE_ID_COL",
    "ViewBundle",
    "assemble_views",
    "expand_protein_groups",
    "expansion_report",
    "load_view_csv",
    "load_metadata_csv",
    "validate_view_dataframe",
    "validate_metadata_dataframe",
]

__version__ = "0.1.0"
