"""Tests for eval.repro (configs, dirty git guard, hashing, snapshots, hygiene)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from eval.repro import (
    DEFAULT_REPO_ROOT,
    SMOKE_STAMP,
    check_repo_size_and_hygiene,
    compute_file_sha256,
    get_git_hash,
    load_yaml_config,
    read_protocol_info,
    run_utf8_subprocess,
    write_run_snapshot,
)


def test_all_project_yaml_configs_load() -> None:
    for name in ("models.yaml", "datasets.yaml", "tiny.yaml", "full.yaml"):
        cfg = load_yaml_config(DEFAULT_REPO_ROOT / "config" / name)
        assert isinstance(cfg, dict) and len(cfg) > 0


def test_load_yaml_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_yaml_config(tmp_path / "does_not_exist.yaml")


def test_compute_file_sha256_deterministic(tmp_path: Path) -> None:
    f = tmp_path / "sample.txt"
    f.write_text("hello uncertainty", encoding="utf-8")
    h1 = compute_file_sha256(f)
    h2 = compute_file_sha256(f)
    assert h1 == h2 and len(h1) == 64


def test_run_utf8_subprocess_handles_unicode() -> None:
    proc = run_utf8_subprocess(
        [sys.executable, "-c", "print('café-α-✓')"]
    )
    assert proc.returncode == 0
    assert "café-α-✓" in proc.stdout


def test_get_git_hash_refuses_dirty_repo(tmp_path: Path) -> None:
    run_utf8_subprocess(["git", "init", "-b", "main"], cwd=tmp_path)
    run_utf8_subprocess(["git", "config", "user.name", "Test"], cwd=tmp_path)
    run_utf8_subprocess(["git", "config", "user.email", "test@example.com"], cwd=tmp_path)
    (tmp_path / "a.txt").write_text("v1", encoding="utf-8")

    # No commit yet -> dirty/uncommitted
    assert get_git_hash(tmp_path, allow_dirty=True) == "uncommitted"
    with pytest.raises(RuntimeError, match="uncommitted"):
        get_git_hash(tmp_path, allow_dirty=False)

    run_utf8_subprocess(["git", "add", "a.txt"], cwd=tmp_path)
    run_utf8_subprocess(["git", "commit", "-m", "init"], cwd=tmp_path)
    clean_hash = get_git_hash(tmp_path, allow_dirty=False)
    assert len(clean_hash) == 40

    # Modify tracked file -> dirty again
    (tmp_path / "a.txt").write_text("v2", encoding="utf-8")
    assert get_git_hash(tmp_path, allow_dirty=True) == "uncommitted"
    with pytest.raises(RuntimeError, match="uncommitted"):
        get_git_hash(tmp_path, allow_dirty=False)


def test_write_run_snapshot_stamps_smoke_and_blocks_uncommitted_real(tmp_path: Path) -> None:
    proto = tmp_path / "PROTOCOL.md"
    proto.write_text("# Protocol\nFROZEN: false\n", encoding="utf-8")

    smoke_path = write_run_snapshot(
        output_dir=tmp_path / "smoke",
        config={"run_name": "tiny"},
        smoke=True,
        git_hash="uncommitted",
        model_ids=["tiny_random"],
        seeds=[42, 43, 44],
        protocol_path=proto,
    )
    data = json.loads(smoke_path.read_text(encoding="utf-8"))
    assert data["banner"] == SMOKE_STAMP
    assert data["is_smoke"] is True
    assert data["protocol_frozen"] is False
    assert data["protocol_hash"] == read_protocol_info(proto)["sha256"]

    with pytest.raises(RuntimeError, match="uncommitted"):
        write_run_snapshot(
            output_dir=tmp_path / "real",
            config={"run_name": "full"},
            smoke=False,
            git_hash="uncommitted",
            model_ids=["Qwen/Qwen2.5-3B-Instruct"],
            seeds=[42, 43, 44],
            protocol_path=proto,
        )


def test_check_repo_size_and_hygiene_detects_forbidden_files(tmp_path: Path) -> None:
    run_utf8_subprocess(["git", "init", "-b", "main"], cwd=tmp_path)
    run_utf8_subprocess(["git", "config", "user.name", "Test"], cwd=tmp_path)
    run_utf8_subprocess(["git", "config", "user.email", "test@example.com"], cwd=tmp_path)
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "bad.safetensors").write_bytes(b"123")
    run_utf8_subprocess(["git", "add", "."], cwd=tmp_path)
    violations = check_repo_size_and_hygiene(tmp_path)
    assert any("bad.safetensors" in v for v in violations)
