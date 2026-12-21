"""One-shot TEST-split evaluation guard (runs ONCE after Phase 7 protocol freeze).

Enforces ALL five safety guards before touching the held-out test split:
  1. Clean ``git_hash`` (refuses ``"uncommitted"``).
  2. ``docs/PROTOCOL.md`` explicitly declares ``FROZEN: true``.
  3. ``--expected-protocol-hash`` matches the exact SHA-256 of ``docs/PROTOCOL.md``.
  4. Explicit ``--confirm-one-shot-test`` confirmation flag.
  5. ``output_dir / "run_snapshot.json"`` does NOT already exist (prevents reruns).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from eval.repro import (
    DEFAULT_REPO_ROOT,
    get_git_hash,
    read_protocol_info,
    write_run_snapshot,
)


class OneShotTestGuardError(RuntimeError):
    """Raised whenever any precondition for the one-shot TEST evaluation fails."""


def verify_one_shot_test_guards(
    output_dir: Path | str,
    protocol_path: Path | str,
    expected_protocol_hash: str | None,
    confirm_one_shot_test: bool,
    repo_root: Path | str = DEFAULT_REPO_ROOT,
) -> dict[str, str]:
    """Validate all 5 one-shot TEST guards and return verified provenance hashes."""
    if not confirm_one_shot_test:
        raise OneShotTestGuardError(
            "Refusing TEST run: missing explicit --confirm-one-shot-test flag."
        )

    out_dir = Path(output_dir)
    prior_snapshot = out_dir / "run_snapshot.json"
    if prior_snapshot.exists():
        raise OneShotTestGuardError(
            f"Refusing TEST rerun: {prior_snapshot} already exists. "
            "The held-out test split may only be evaluated ONCE."
        )

    proto = read_protocol_info(protocol_path)
    if not proto["exists"]:
        raise OneShotTestGuardError(f"Refusing TEST run: protocol file missing at {protocol_path}.")
    if not proto["frozen"]:
        raise OneShotTestGuardError(
            "Refusing TEST run: docs/PROTOCOL.md is not frozen (requires 'FROZEN: true')."
        )
    if not expected_protocol_hash or expected_protocol_hash.strip() != proto["sha256"]:
        raise OneShotTestGuardError(
            "Refusing TEST run: expected_protocol_hash does not match SHA-256 of docs/PROTOCOL.md "
            f"(actual={proto['sha256']})."
        )

    try:
        git_hash = get_git_hash(repo_root=repo_root, allow_dirty=False)
    except RuntimeError as exc:
        raise OneShotTestGuardError(f"Refusing TEST run: {exc}") from exc

    return {"git_hash": git_hash, "protocol_hash": str(proto["sha256"])}


def run_test_once(
    config: dict[str, Any],
    output_dir: Path | str,
    protocol_path: Path | str,
    expected_protocol_hash: str,
    confirm_one_shot_test: bool,
    model_ids: list[str],
    seeds: list[int],
    repo_root: Path | str = DEFAULT_REPO_ROOT,
) -> Path:
    """Verify all guards and record the immutable one-shot TEST snapshot."""
    verified = verify_one_shot_test_guards(
        output_dir=output_dir,
        protocol_path=protocol_path,
        expected_protocol_hash=expected_protocol_hash,
        confirm_one_shot_test=confirm_one_shot_test,
        repo_root=repo_root,
    )
    return write_run_snapshot(
        output_dir=output_dir,
        config=config,
        smoke=False,
        git_hash=verified["git_hash"],
        model_ids=model_ids,
        seeds=seeds,
        protocol_path=protocol_path,
        extra={"one_shot_test": True},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One-shot held-out TEST evaluator (guarded).")
    parser.add_argument("--config", required=True, help="YAML run config.")
    parser.add_argument("--protocol", default="docs/PROTOCOL.md", help="Frozen PROTOCOL.md path.")
    parser.add_argument("--expected-protocol-hash", required=True, help="Expected SHA-256 of PROTOCOL.md.")
    parser.add_argument("--output-dir", default="results/test", help="TEST output directory.")
    parser.add_argument("--confirm-one-shot-test", action="store_true", help="Confirm single test evaluation.")
    args = parser.parse_args(argv)

    verified = verify_one_shot_test_guards(
        output_dir=args.output_dir,
        protocol_path=args.protocol,
        expected_protocol_hash=args.expected_protocol_hash,
        confirm_one_shot_test=args.confirm_one_shot_test,
    )
    print(f"All 5 one-shot TEST guards verified: {verified}")
    print("Actual GPU Stage B test inference runs via notebooks/stageB_colab.ipynb (Phase 8).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
