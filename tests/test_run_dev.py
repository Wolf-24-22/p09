"""Tests for eval.run_dev (refuses test split & produces stamped smoke outputs)."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.repro import SMOKE_STAMP
from eval.run_dev import run_dev_pipeline

REQUIRED_TABLES = (
    "table_main_detection",
    "table_leadtime",
    "table_transfer",
    "table_noise_d3",
    "table_popularity",
    "table_cost",
    "table_failure_cases",
)
REQUIRED_FIGS = (
    "fig_layer_sweep.png",
    "fig_calibration.png",
    "fig_selective_prediction.png",
    "fig_leadtime.png",
    "fig_transfer_heatmap.png",
    "fig_noise_robustness.png",
    "fig_popularity.png",
    "fig_cost.png",
)


def test_run_dev_refuses_test_split() -> None:
    with pytest.raises(ValueError, match="only allows split='dev'"):
        run_dev_pipeline("config/tiny.yaml", split="test")


def test_run_dev_tiny_smoke_outputs_all_tables_and_figures(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_out"
    summary = run_dev_pipeline("config/tiny.yaml", output_dir_override=out_dir)
    assert summary["banner"] == SMOKE_STAMP
    assert (out_dir / "audit_blind_100.csv").exists()
    assert (out_dir / "audit_key_private.csv").exists()
    assert (out_dir / "run_snapshot.json").exists()

    for stem in REQUIRED_TABLES:
        csv_p = out_dir / "tables" / f"{stem}.csv"
        md_p = out_dir / "tables" / f"{stem}.md"
        assert csv_p.exists() and SMOKE_STAMP in csv_p.read_text(encoding="utf-8")
        assert md_p.exists() and SMOKE_STAMP in md_p.read_text(encoding="utf-8")

    for fig_name in REQUIRED_FIGS:
        assert (out_dir / "figures" / fig_name).exists()
        assert (out_dir / "figures" / fig_name).stat().st_size > 1000

    main_csv = (out_dir / "tables" / "table_main_detection.csv").read_text(encoding="utf-8")
    assert "baseline_semantic_entropy_subset" in main_csv
    assert "se_ridge_probe" in main_csv
    assert "se_weak_logreg" in main_csv

    noise_csv = (out_dir / "tables" / "table_noise_d3.csv").read_text(encoding="utf-8")
    assert "se_ridge_weak" in noise_csv
    assert "se_binary_weak" in noise_csv
