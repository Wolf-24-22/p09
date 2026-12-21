"""Tests for notebooks/stageA_colab.ipynb validity and eval.stage_a packaging/ingestion."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path

import nbformat
import pytest

from eval.repro import DEFAULT_REPO_ROOT
from eval.stage_a import StageAIngestError, ingest_stageA_bundle, package_stageA_bundle
from probes.train import ProtocolViolationH5Error


def _strip_notebook_magics(source: str) -> str:
    lines: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            lines.append("pass")
        else:
            lines.append(line)
    return "\n".join(lines)


def test_stageA_notebook_valid_ast_and_no_test_eval() -> None:
    nb_path = DEFAULT_REPO_ROOT / "notebooks" / "stageA_colab.ipynb"
    assert nb_path.exists(), "notebooks/stageA_colab.ipynb must exist"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 10
    for idx, cell in enumerate(code_cells):
        cleaned = _strip_notebook_magics(cell.source)
        ast.parse(cleaned, filename=f"stageA_cell_{idx}.py")
        low = cell.source.lower()
        assert "eval.run_test" not in low, f"Cell {idx} must NOT run test evaluation"
        assert "split='test'" not in low and 'split="test"' not in low


def _build_synthetic_stageA_dir(src: Path, shuffled_auc: float = 0.51, leaked_test_id: bool = False) -> None:
    src.mkdir(parents=True, exist_ok=True)
    # Create a dummy heavy shard that MUST be excluded from the bundle
    (src / "activations_cache").mkdir(exist_ok=True)
    (src / "activations_cache" / "shard_00000.safetensors").write_bytes(b"heavy")

    (src / "split_manifest.json").write_text(
        json.dumps(
            {
                "train_ids": ["tr_0", "tr_1"],
                "dev_ids": ["dv_0", "dv_1"],
                "test_ids": ["te_0"],
                "test_ids_sha256": "abc123",
            }
        ),
        encoding="utf-8",
    )
    pred_id = "te_0" if leaked_test_id else "dv_0"
    (src / "dev_predictions_qwen25_3b.json").write_text(
        json.dumps([{"question_id": pred_id, "is_wrong": 1, "logreg_cal": 0.8}]),
        encoding="utf-8",
    )
    (src / "stageA_summary.json").write_text(
        json.dumps({"controls": {"shuffled_label": {"mean_auroc": shuffled_auc}}}),
        encoding="utf-8",
    )
    with (src / "audit_key_private.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row_idx", "question_id", "auto_is_correct", "match_type"])
        w.writerow([0, "dv_0", 1, "exact"])
        w.writerow([1, "dv_1", 0, "no_match"])


def _write_annotated_audit(path: Path) -> Path:
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["row_idx", "question_id", "dataset", "question", "model_answer", "gold_answers", "annotator_1_correct", "annotator_2_correct", "notes"])
        w.writerow([0, "dv_0", "popqa", "Q0?", "a", "a", 1, 1, ""])
        w.writerow([1, "dv_1", "popqa", "Q1?", "x", "b", 1, 1, "EM false negative"])
    return path


def test_stageA_package_and_ingest_roundtrip_and_guards(tmp_path: Path) -> None:
    src = tmp_path / "stageA_raw"
    _build_synthetic_stageA_dir(src)
    audit_csv = _write_annotated_audit(tmp_path / "audit_annotated.csv")

    # Uncommitted git rejected on packaging
    with pytest.raises(StageAIngestError, match="uncommitted"):
        package_stageA_bundle(src, tmp_path / "bad.tar.gz", git_hash="uncommitted")

    tar_path, manifest = package_stageA_bundle(src, tmp_path / "stageA_bundle.tar.gz", git_hash="a" * 40)
    assert all(not f.endswith(".safetensors") for f in manifest["files_sha256"])

    report = ingest_stageA_bundle(tar_path, audit_csv_path=audit_csv, dest_dir=tmp_path / "ingested")
    assert report["status"] == "VERIFIED"
    assert report["audit_summary"]["em_false_negatives"] == 1
    assert report["audit_summary"]["empirical_label_noise_rate"] == pytest.approx(0.5)

    # SHA-256 tamper rejected
    (src / "stageA_summary.json").write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(StageAIngestError, match="SHA-256 mismatch"):
        ingest_stageA_bundle(src, dest_dir=tmp_path / "tampered_out")

    # Test-ID leakage rejected
    leak_dir = tmp_path / "stageA_leak"
    _build_synthetic_stageA_dir(leak_dir, leaked_test_id=True)
    leak_tar, _ = package_stageA_bundle(leak_dir, tmp_path / "leak.tar.gz", git_hash="b" * 40)
    with pytest.raises(StageAIngestError, match="leaked"):
        ingest_stageA_bundle(leak_tar, dest_dir=tmp_path / "leak_out")

    # H5 shuffled-label control violation rejected
    h5_dir = tmp_path / "stageA_h5"
    _build_synthetic_stageA_dir(h5_dir, shuffled_auc=0.72)
    h5_tar, _ = package_stageA_bundle(h5_dir, tmp_path / "h5.tar.gz", git_hash="c" * 40)
    with pytest.raises(ProtocolViolationH5Error, match="H5"):
        ingest_stageA_bundle(h5_tar, dest_dir=tmp_path / "h5_out")
