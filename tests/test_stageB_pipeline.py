"""Tests for notebooks/stageB_colab.ipynb and eval.run_test Stage B bundle packaging/ingestion."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import nbformat
import pytest

from eval.repro import DEFAULT_REPO_ROOT, compute_file_sha256
from eval.run_test import (
    OneShotTestGuardError,
    ingest_stageB_bundle,
    package_stageB_bundle,
)
from probes.train import ProtocolViolationH5Error


def _strip_magics(src: str) -> str:
    return "\n".join(
        "pass" if ln.lstrip().startswith(("!", "%")) else ln
        for ln in src.splitlines()
    )


def test_stageB_notebook_valid_ast_and_frozen_hash() -> None:
    nb_path = DEFAULT_REPO_ROOT / "notebooks" / "stageB_colab.ipynb"
    assert nb_path.exists(), "notebooks/stageB_colab.ipynb must exist"
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    proto_hash = compute_file_sha256(DEFAULT_REPO_ROOT / "docs" / "PROTOCOL.md")
    full_src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert proto_hash in full_src, "Stage B notebook must embed exact frozen PROTOCOL_HASH"
    assert "confirm_one_shot_test=True" in full_src

    for idx, cell in enumerate(c for c in nb.cells if c.cell_type == "code"):
        ast.parse(_strip_magics(cell.source), filename=f"stageB_cell_{idx}.py")


def _make_stageB_dir(d: Path, shuf_auc: float = 0.50, bad_pred_id: bool = False) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "activations_cache").mkdir(exist_ok=True)
    (d / "activations_cache" / "shard_00000.safetensors").write_bytes(b"heavy")
    (d / "stageB_summary.json").write_text(
        json.dumps({"controls": {"shuffled_label": {"mean_auroc": shuf_auc}}}),
        encoding="utf-8",
    )
    qid = "tr_0" if bad_pred_id else "te_0"
    (d / "test_predictions_qwen25_3b.json").write_text(
        json.dumps([{"question_id": qid, "is_wrong": 1, "logreg_cal": 0.9}]),
        encoding="utf-8",
    )


def test_stageB_package_and_ingest_guards(tmp_path: Path) -> None:
    proto_hash = "8603f5181b73b50b9009c8931bfd1e83f0ca279dd358f16ee4ee8e222ee69dfe"
    split_man = tmp_path / "split_manifest.json"
    split_man.write_text(json.dumps({"train_ids": ["tr_0"], "dev_ids": ["dv_0"]}), encoding="utf-8")

    src = tmp_path / "rawB"
    _make_stageB_dir(src)

    # Uncommitted rejected
    with pytest.raises(OneShotTestGuardError, match="uncommitted"):
        package_stageB_bundle(src, tmp_path / "bad.tar.gz", git_hash="uncommitted", protocol_hash=proto_hash)

    tar_p, man = package_stageB_bundle(src, tmp_path / "stageB_bundle.tar.gz", git_hash="a" * 40, protocol_hash=proto_hash)
    assert all(not f.endswith(".safetensors") for f in man["files_sha256"])

    # Protocol hash mismatch rejected
    with pytest.raises(OneShotTestGuardError, match="protocol_hash mismatch"):
        ingest_stageB_bundle(tar_p, expected_protocol_hash="0" * 64, dest_dir=tmp_path / "out_bad", split_manifest_path=split_man)

    # Valid ingest
    out = tmp_path / "out_ok"
    rep = ingest_stageB_bundle(tar_p, expected_protocol_hash=proto_hash, dest_dir=out, split_manifest_path=split_man)
    assert rep["status"] == "VERIFIED" and rep["n_test_predictions_checked"] == 1

    # Second ingest refused (one-shot rule)
    with pytest.raises(OneShotTestGuardError, match="already exists"):
        ingest_stageB_bundle(tar_p, expected_protocol_hash=proto_hash, dest_dir=out, split_manifest_path=split_man)

    # Non-test ID rejected
    leak = tmp_path / "leakB"
    _make_stageB_dir(leak, bad_pred_id=True)
    leak_tar, _ = package_stageB_bundle(leak, tmp_path / "leak.tar.gz", git_hash="b" * 40, protocol_hash=proto_hash)
    with pytest.raises(OneShotTestGuardError, match="Non-test"):
        ingest_stageB_bundle(leak_tar, expected_protocol_hash=proto_hash, dest_dir=tmp_path / "out_leak", split_manifest_path=split_man)

    # H5 violation rejected
    h5 = tmp_path / "h5B"
    _make_stageB_dir(h5, shuf_auc=0.71)
    h5_tar, _ = package_stageB_bundle(h5, tmp_path / "h5.tar.gz", git_hash="c" * 40, protocol_hash=proto_hash)
    with pytest.raises(ProtocolViolationH5Error, match="H5"):
        ingest_stageB_bundle(h5_tar, expected_protocol_hash=proto_hash, dest_dir=tmp_path / "out_h5", split_manifest_path=split_man)
