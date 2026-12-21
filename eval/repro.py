"""Reproducibility, provenance, UTF-8 subprocess, and repository hygiene utilities."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

SMOKE_STAMP = "SMOKE - NOT RESULTS"
MAX_TRACKED_FILE_BYTES = 50 * 1024 * 1024  # 50 MB hard limit
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]


def run_utf8_subprocess(
    cmd: list[str],
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
    check: bool = True,
    timeout: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a subprocess safely on Windows/Linux with UTF-8 decoding and PYTHONUTF8=1."""
    merged_env = os.environ.copy()
    merged_env["PYTHONUTF8"] = "1"
    if env:
        merged_env.update(env)
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        env=merged_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
        timeout=timeout,
    )


def get_git_hash(
    repo_root: Path | str = DEFAULT_REPO_ROOT,
    allow_dirty: bool = False,
) -> str:
    """Return the current HEAD commit hash.

    Raises RuntimeError if the working tree has uncommitted changes (or no commit)
    when ``allow_dirty=False``. Real experimental runs must refuse to start when
    ``git_hash`` would be ``"uncommitted"``.
    """
    root = Path(repo_root)
    status_proc = run_utf8_subprocess(
        ["git", "status", "--porcelain"],
        cwd=root,
        check=False,
    )
    if status_proc.returncode != 0:
        if allow_dirty:
            return "uncommitted"
        raise RuntimeError(
            f"Unable to read git status in {root}: {status_proc.stderr.strip()}"
        )

    is_dirty = bool(status_proc.stdout.strip())
    head_proc = run_utf8_subprocess(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=False,
    )
    has_commit = head_proc.returncode == 0 and bool(head_proc.stdout.strip())

    if is_dirty or not has_commit:
        if allow_dirty:
            return "uncommitted"
        reason = "uncommitted changes" if is_dirty else "no HEAD commit"
        raise RuntimeError(
            f"Refusing real run: repository at {root} has {reason} "
            "(git_hash would be 'uncommitted'). Commit changes first."
        )
    return head_proc.stdout.strip()


def compute_file_sha256(path: Path | str) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_yaml_config(path: Path | str) -> dict[str, Any]:
    """Load a YAML configuration file and validate that the root is a mapping."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Config at {cfg_path} must be a YAML mapping.")
    return data


def read_protocol_info(protocol_path: Path | str) -> dict[str, Any]:
    """Parse FROZEN flag and SHA-256 digest of docs/PROTOCOL.md."""
    p = Path(protocol_path)
    if not p.exists():
        return {"exists": False, "frozen": False, "sha256": None}
    text = p.read_text(encoding="utf-8")
    frozen = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.upper().startswith("FROZEN:"):
            val = stripped.split(":", 1)[1].strip().lower()
            frozen = val in {"true", "yes", "1"}
            break
    return {
        "exists": True,
        "frozen": frozen,
        "sha256": compute_file_sha256(p),
    }


def write_run_snapshot(
    output_dir: Path | str,
    config: dict[str, Any],
    smoke: bool,
    git_hash: str,
    model_ids: list[str],
    seeds: list[int],
    protocol_path: Path | str | None = None,
    extra: dict[str, Any] | None = None,
    filename: str = "run_snapshot.json",
) -> Path:
    """Write a provenance snapshot JSON for a smoke or real run.

    Refuses to write a non-smoke snapshot if ``git_hash == "uncommitted"``.
    Stamps ``SMOKE - NOT RESULTS`` when ``smoke=True``.
    """
    if not smoke and git_hash == "uncommitted":
        raise RuntimeError(
            "Refusing to write a real (non-smoke) run snapshot with git_hash='uncommitted'."
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    proto = (
        read_protocol_info(protocol_path)
        if protocol_path is not None
        else {"exists": False, "frozen": False, "sha256": None}
    )
    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "is_smoke": smoke,
        "banner": SMOKE_STAMP if smoke else "REAL RUN",
        "git_hash": git_hash,
        "protocol_hash": proto["sha256"],
        "protocol_frozen": proto["frozen"],
        "model_ids": list(model_ids),
        "seeds": [int(s) for s in seeds],
        "config": config,
    }
    if extra:
        payload["extra"] = extra

    out_path = out_dir / filename
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return out_path


def check_repo_size_and_hygiene(
    repo_root: Path | str = DEFAULT_REPO_ROOT,
    max_bytes: int = MAX_TRACKED_FILE_BYTES,
) -> list[str]:
    """Return a list of hygiene violations among git-tracked files."""
    root = Path(repo_root)
    ls_proc = run_utf8_subprocess(["git", "ls-files"], cwd=root, check=True)
    forbidden_suffixes = (".safetensors", ".pt", ".pth", ".bin", ".sqlite", ".sqlite3", ".db")
    violations: list[str] = []
    for rel in ls_proc.stdout.splitlines():
        rel_clean = rel.strip()
        if not rel_clean:
            continue
        p = root / rel_clean
        norm = rel_clean.replace("\\", "/")
        if norm == ".env" or norm.startswith("results_smoke/") or norm.startswith(".swarm/"):
            violations.append(f"Forbidden tracked path: {norm}")
        if norm.lower().endswith(forbidden_suffixes):
            violations.append(f"Forbidden tracked artifact suffix: {norm}")
        if p.exists() and p.is_file() and p.stat().st_size > max_bytes:
            violations.append(f"Tracked file exceeds {max_bytes} bytes: {norm} ({p.stat().st_size})")
    return violations
