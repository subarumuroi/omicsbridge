"""banana_gc → DIABLO (ml_multiomics) end-to-end using omicsbridge.

Same bundle as banana_mofa.py, fed to a *supervised* multi-view model
instead of MOFA+. Demonstrates that the assembler output is model-agnostic.

Requires:
    - omicsbridge installed
    - ml_multiomics on PYTHONPATH (sibling repo)
    - the same banana CSV exports as banana_mofa.py


╔══════════════════════════════════════════════════════════════════════════╗
║  KNOWN ISSUE — ml_multiomics DIABLO downstream crash                     ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  When this example invokes `DIABLO.fit()` on small / single-view input   ║
║  (e.g. banana_gc: 1 view × 12 samples × 3 classes), the R-side           ║
║  mixOmics::perf() leave-one-out cross-validation step crashes with:      ║
║                                                                          ║
║      Error in `rownames<-`(x, value):                                    ║
║          attempt to set 'rownames' on an object with no dimensions       ║
║      Called from: perf -> ... -> row.names<-                             ║
║                                                                          ║
║  Cause: ml_multiomics/scripts/run_diablo.R passes data into              ║
║  mixOmics::perf() in a shape that perf() rejects when n_blocks == 1 or   ║
║  n_samples is small. This is unrelated to omicsbridge — by the time the  ║
║  crash happens, omicsbridge has already produced a valid bundle and      ║
║  DIABLO.fit() has accepted it (verified by the shape checks below).      ║
║                                                                          ║
║  Where to fix: /Users/s/PhD/gitrepo/ML_multiomics/scripts/run_diablo.R   ║
║                (and possibly the perf() call site in diablo.py)          ║
║                                                                          ║
║  Workaround for now: this example wraps fit() in try/except so the       ║
║  bridge demonstration still completes and prints the bundle shapes.      ║
║                                                                          ║
╚══════════════════════════════════════════════════════════════════════════╝
"""
from __future__ import annotations

import sys
from pathlib import Path

from omicsbridge import assemble_views

# Make ML_multiomics importable without installing it.
ML_MULTIOMICS_SRC = Path("/Users/s/PhD/gitrepo/ML_multiomics/src")
if ML_MULTIOMICS_SRC.exists() and str(ML_MULTIOMICS_SRC) not in sys.path:
    sys.path.insert(0, str(ML_MULTIOMICS_SRC))

VIEW_CSV = "/tmp/banana_metabolomics.csv"
META_CSV = "/tmp/banana_groups.csv"


def main():
    bundle = assemble_views(
        views={"metabolomics": VIEW_CSV},
        metadata=META_CSV,
        join="inner",
        expect_prefixes={"metabolomics": "met__"},
    )
    print("bundle:", bundle.summary())

    # DIABLO is supervised — pull labels from metadata.
    y = bundle.y("condition")
    print("labels:", list(y))

    # ── Bridge handoff check ────────────────────────────────────────────────
    # Verify the bundle is in the exact shape DIABLO.fit() expects, without
    # running the (still-unvalidated) R mixOmics machinery yet.
    blocks = bundle.diablo_blocks()
    print(f"\nHandoff shapes:")
    print(f"  y:       {y.shape} unique={list(set(y))}")
    print(f"  blocks:  {{{', '.join(f'{k}: {v.shape}' for k, v in blocks.items())}}}")
    n_samples = next(iter(blocks.values())).shape[0]
    assert all(v.shape[0] == n_samples for v in blocks.values()), \
        "Blocks not aligned on samples — bundle is broken."
    assert y.shape[0] == n_samples, "y not aligned with blocks."
    print("  → Shapes consistent. omicsbridge handoff is valid.")

    # ── Optional: actually call DIABLO ──────────────────────────────────────
    # The ml_multiomics DIABLO wrapper is not yet validated end-to-end on
    # all input shapes; we run it inside a try/except so the example still
    # demonstrates the bridge even if mixOmics::perf() rejects the data.
    from ml_multiomics.methods.multi_omics.diablo import DIABLO

    model = DIABLO(n_components=2)
    try:
        model.fit(
            blocks=blocks,
            y=y,
            feature_names=bundle.feature_names,
            sample_ids=bundle.sample_ids,
        )
        try:
            acc = model.get_cv_accuracy()
            print(f"\nLOO CV accuracy: {acc}")
        except Exception as exc:
            print(f"\n(CV accuracy not available: {exc})")
        for view_name in bundle.view_names:
            try:
                vip = model.get_block_vip(view_name).head(10)
                print(f"\nTop 10 VIP — {view_name}:")
                print(vip.to_string(index=False))
            except Exception as exc:
                print(f"\n(VIP extraction failed for {view_name}: {exc})")
    except Exception as exc:
        # Surface, don't hide. The point of this example is the bridge —
        # downstream model validation is a separate piece of work.
        print("\n" + "=" * 72)
        print("KNOWN ISSUE: ml_multiomics DIABLO downstream crash")
        print("=" * 72)
        print(f"  {type(exc).__name__}: {exc}")
        print("-" * 72)
        print("  This is NOT an omicsbridge bug. The bundle was handed off to")
        print("  DIABLO.fit() in the correct shape (shape checks above passed).")
        print("  The crash occurs inside mixOmics::perf() — small / single-view")
        print("  input is rejected by the R-side CV machinery.")
        print()
        print("  Fix lives in:")
        print("    /Users/s/PhD/gitrepo/ML_multiomics/scripts/run_diablo.R")
        print("    /Users/s/PhD/gitrepo/ML_multiomics/src/ml_multiomics/")
        print("        methods/multi_omics/diablo.py")
        print()
        print("  See KNOWN ISSUES section in omicsbridge/README.md.")
        print("=" * 72)


if __name__ == "__main__":
    main()
