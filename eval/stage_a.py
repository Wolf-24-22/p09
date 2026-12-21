"""Compact Stage A bundle packaging, SHA-256 verification, leakage/H5 checks, and audit ingestion."""

from __future__ import annotations

import json
import shutil
import tarfile
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data.labels import score_audit_agreement
from eval.repro import compute_file_sha256
from probes.train import ProtocolViolationH5Error

EXCLUDED_SUFFIXES = (".safetensors", ".pt", ".pth", ".bin", ".ckpt", ".gguf", ".onnx")
EXCLUDED_DIR_NAMES = {"activations_cache", "__pycache__", ".ipynb_checkpoints"}


class StageAIngestError(RuntimeError):
    """Raised when a Stage A artifact bundle fails integrity, provenance, or leakage checks."""


def _should_exclude(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if any(part in EXCLUDED_DIR_NAMES for part in rel.parts):
        return True
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    if path.name == "stageA_manifest.json":
        return True
    return False


def package_stageA_bundle(
    stageA_dir: Path | str,
    bundle_tar_path: Path | str,
    git_hash: str,
    max_bundle_mb: float = 25.0,
) -> tuple[Path, dict[str, Any]]:
    """Package compact Stage A artifacts (excluding heavy shards) with SHA-256 manifest."""
    if not git_hash or git_hash == "uncommitted":
        raise StageAIngestError(
            "Refusing to package real Stage A bundle with git_hash='uncommitted'."
        )

    src = Path(stageA_dir)
    if not src.exists():
        raise StageAIngestError(f"Stage A directory not found: {src}")

    files_sha: dict[str, str] = {}
    included_paths: list[Path] = []
    for p in sorted(src.rglob("*")):
        if not p.is_file() or _should_exclude(p, src):
            continue
        rel = p.relative_to(src).as_posix()
        files_sha[rel] = compute_file_sha256(p)
        included_paths.append(p)

    test_ids_sha256 = None
    split_manifest_path = src / "split_manifest.json"
    if split_manifest_path.exists():
        split_data = json.loads(split_manifest_path.read_text(encoding="utf-8"))
        test_ids_sha256 = split_data.get("test_ids_sha256")

    manifest: dict[str, Any] = {
        "schema_version": "stageA-v1",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_hash": git_hash,
        "test_ids_sha256": test_ids_sha256,
        "n_files": len(files_sha),
        "files_sha256": files_sha,
    }
    manifest_path = src / "stageA_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    out_tar = Path(bundle_tar_path)
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(manifest_path, arcname="stageA_manifest.json")
        for p in included_paths:
            tf.add(p, arcname=p.relative_to(src).as_posix())

    size_mb = out_tar.stat().st_size / (1024 * 1024)
    if size_mb > max_bundle_mb:
        raise StageAIngestError(
            f"Stage A bundle exceeds {max_bundle_mb:.1f} MB ({size_mb:.2f} MB). "
            "Check that activation shards were excluded."
        )
    return out_tar, manifest


def _safe_extract_tar(tar_path: Path, dest: Path) -> None:
    """Safely extract a tar.gz archive preventing path traversal."""
    dest_resolved = dest.resolve()
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            target = (dest / member.name).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise StageAIngestError(f"Unsafe archive member path detected: {member.name}")
        tf.extractall(dest)


def _check_no_test_id_leakage(src_dir: Path) -> int:
    """Ensure no dev prediction file contains any ID outside split_manifest['dev_ids']."""
    split_path = src_dir / "split_manifest.json"
    if not split_path.exists():
        return 0
    split_data = json.loads(split_path.read_text(encoding="utf-8"))
    allowed_dev = set(split_data.get("dev_ids", []))
    locked_test_ids = set(split_data.get("test_ids", []))
    n_checked = 0
    for pred_file in sorted(src_dir.glob("dev_predictions_*.json")):
        rows = json.loads(pred_file.read_text(encoding="utf-8"))
        for r in rows:
            qid = str(r.get("question_id", ""))
            n_checked += 1
            if locked_test_ids and qid in locked_test_ids:
                raise StageAIngestError(
                    f"Test-split question_id '{qid}' leaked into {pred_file.name}!"
                )
            if allowed_dev and qid not in allowed_dev:
                raise StageAIngestError(
                    f"Unexpected non-dev question_id '{qid}' found in {pred_file.name}!"
                )
    return n_checked


def _check_h5_controls(src_dir: Path, h5_limit: float) -> dict[str, Any]:
    checked: dict[str, Any] = {}
    summary_files = sorted(src_dir.glob("stageA_summary*.json"))
    for sf in summary_files:
        data = json.loads(sf.read_text(encoding="utf-8"))
        shuf = data.get("controls", {}).get("shuffled_label", {})
        if "mean_auroc" in shuf:
            auc = float(shuf["mean_auroc"])
            checked[sf.name] = auc
            if auc > h5_limit:
                raise ProtocolViolationH5Error(
                    f"[H5] Ingested {sf.name} has shuffled-label control AUROC={auc:.4f} > {h5_limit:.2f}. "
                    "Stop and investigate potential leakage before freezing protocol."
                )
    return checked


def ingest_stageA_bundle(
    bundle_or_dir: Path | str,
    audit_csv_path: Path | str | None = None,
    dest_dir: Path | str = "results/dev",
    h5_limit: float = 0.60,
) -> dict[str, Any]:
    """Verify and ingest a Stage A GPU bundle (and optional annotated blind audit CSV)."""
    source = Path(bundle_or_dir)
    if not source.exists():
        raise StageAIngestError(f"Stage A source not found: {source}")

    tmp_ctx = tempfile.TemporaryDirectory() if source.is_file() else None
    try:
        if tmp_ctx is not None:
            work_dir = Path(tmp_ctx.name)
            _safe_extract_tar(source, work_dir)
        else:
            work_dir = source

        manifest_path = work_dir / "stageA_manifest.json"
        if not manifest_path.exists():
            raise StageAIngestError(f"Missing stageA_manifest.json in {source}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        git_hash = str(manifest.get("git_hash", ""))
        if not git_hash or git_hash == "uncommitted":
            raise StageAIngestError(
                f"Refusing Stage A ingest: invalid git_hash={git_hash!r}."
            )

        # Verify every declared file exists and matches SHA-256 exactly.
        files_sha = manifest.get("files_sha256", {})
        if not files_sha:
            raise StageAIngestError("stageA_manifest.json contains no files_sha256 entries.")
        for rel, expected_sha in files_sha.items():
            fp = work_dir / rel
            if not fp.exists():
                raise StageAIngestError(f"Missing file declared in manifest: {rel}")
            actual_sha = compute_file_sha256(fp)
            if actual_sha != expected_sha:
                raise StageAIngestError(
                    f"SHA-256 mismatch for {rel}: expected={expected_sha} actual={actual_sha}"
                )

        n_checked_dev = _check_no_test_id_leakage(work_dir)
        h5_checked = _check_h5_controls(work_dir, h5_limit=h5_limit)

        out = Path(dest_dir)
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(manifest_path, out / "stageA_manifest.json")
        for rel in files_sha.keys():
            dst_file = out / rel
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(work_dir / rel, dst_file)

        audit_summary: dict[str, Any] | None = None
        if audit_csv_path is not None:
            key_path = out / "audit_key_private.csv"
            if not key_path.exists():
                raise StageAIngestError(
                    f"Missing audit_key_private.csv in ingested bundle; cannot score {audit_csv_path}."
                )
            audit_summary = score_audit_agreement(audit_csv_path, key_path)
            (out / "audit_summary.json").write_text(
                json.dumps(audit_summary, indent=2), encoding="utf-8"
            )

        report = {
            "status": "VERIFIED",
            "ingested_at_utc": datetime.now(timezone.utc).isoformat(),
            "git_hash": git_hash,
            "test_ids_sha256": manifest.get("test_ids_sha256"),
            "n_files_verified": len(files_sha),
            "n_dev_predictions_checked": n_checked_dev,
            "h5_shuffled_controls_checked": h5_checked,
            "audit_summary": audit_summary,
        }
        (out / "ingest_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
