"""Tests for eval.run_test (all 5 one-shot TEST refusal guards)."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.repro import compute_file_sha256, run_utf8_subprocess
from eval.run_test import OneShotTestGuardError, run_test_once, verify_one_shot_test_guards


def _init_clean_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    run_utf8_subprocess(["git", "init", "-b", "main"], cwd=repo)
    run_utf8_subprocess(["git", "config", "user.name", "Test"], cwd=repo)
    run_utf8_subprocess(["git", "config", "user.email", "test@example.com"], cwd=repo)
    proto = repo / "PROTOCOL.md"
    proto.write_text("# Frozen Protocol\nFROZEN: true\n", encoding="utf-8")
    run_utf8_subprocess(["git", "add", "PROTOCOL.md"], cwd=repo)
    run_utf8_subprocess(["git", "commit", "-m", "freeze"], cwd=repo)
    return proto, compute_file_sha256(proto)


def test_run_test_all_five_guards(tmp_path: Path) -> None:
    proto, h = _init_clean_repo(tmp_path)
    repo = proto.parent
    out = tmp_path / "test_results"

    # 1. Missing confirmation flag
    with pytest.raises(OneShotTestGuardError, match="confirm-one-shot-test"):
        verify_one_shot_test_guards(out, proto, h, confirm_one_shot_test=False, repo_root=repo)

    # 2. Wrong protocol hash
    with pytest.raises(OneShotTestGuardError, match="does not match"):
        verify_one_shot_test_guards(out, proto, "deadbeef", confirm_one_shot_test=True, repo_root=repo)

    # 3. Valid first run creates immutable snapshot
    snap = run_test_once({"k": "v"}, out, proto, h, True, ["m"], [42], repo_root=repo)
    assert snap.exists()

    # 4. Second run refused (already evaluated once)
    with pytest.raises(OneShotTestGuardError, match="already exists"):
        verify_one_shot_test_guards(out, proto, h, confirm_one_shot_test=True, repo_root=repo)

    # 5. Unfrozen or dirty protocol refused
    out2 = tmp_path / "test_results_2"
    proto.write_text("# Protocol\nFROZEN: false\n", encoding="utf-8")
    h_unfrozen = compute_file_sha256(proto)
    with pytest.raises(OneShotTestGuardError, match="not frozen"):
        verify_one_shot_test_guards(out2, proto, h_unfrozen, confirm_one_shot_test=True, repo_root=repo)
    proto.write_text("# Frozen Protocol\nFROZEN: true\n# dirty\n", encoding="utf-8")
    h_dirty = compute_file_sha256(proto)
    with pytest.raises(OneShotTestGuardError, match="uncommitted"):
        verify_one_shot_test_guards(out2, proto, h_dirty, confirm_one_shot_test=True, repo_root=repo)
