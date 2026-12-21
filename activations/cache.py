"""Resumable float16 safetensors shard cache for residual-stream activations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file


def compute_fingerprint(
    model_id: str,
    layers: list[int],
    prompt_template: str,
    seed: int,
    max_new_tokens: int,
) -> str:
    """Compute a deterministic SHA-256 fingerprint for cache compatibility checks."""
    payload = {
        "model_id": model_id,
        "layers": sorted(int(l) for l in layers),
        "prompt_template": prompt_template,
        "seed": int(seed),
        "max_new_tokens": int(max_new_tokens),
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ActivationShardStore:
    """Manages float16 safetensors shards, index.jsonl, and resume manifest.json."""

    def __init__(self, cache_dir: Path | str, fingerprint: str, shard_size: int = 64) -> None:
        self.cache_dir = Path(cache_dir)
        self.fingerprint = fingerprint
        self.shard_size = int(shard_size)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.cache_dir / "manifest.json"
        self.index_path = self.cache_dir / "index.jsonl"
        self._init_or_validate_manifest()

    def _init_or_validate_manifest(self) -> None:
        if self.manifest_path.exists():
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            existing_fp = data.get("fingerprint")
            if existing_fp != self.fingerprint:
                raise ValueError(
                    f"Activation cache fingerprint mismatch in {self.cache_dir}: "
                    f"existing={existing_fp!r} vs requested={self.fingerprint!r}. "
                    "Use a different cache_dir or delete the stale cache."
                )
            self._manifest = data
        else:
            self._manifest = {
                "fingerprint": self.fingerprint,
                "shard_size": self.shard_size,
                "completed_shards": [],
                "dtype": "float16",
            }
            self._save_manifest()

    def _save_manifest(self) -> None:
        self.manifest_path.write_text(
            json.dumps(self._manifest, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def shard_path(self, shard_idx: int) -> Path:
        return self.cache_dir / f"shard_{shard_idx:05d}.safetensors"

    def is_shard_done(self, shard_idx: int) -> bool:
        """Return True only if shard is recorded in manifest AND file exists on disk."""
        return shard_idx in self._manifest["completed_shards"] and self.shard_path(shard_idx).exists()

    def write_shard(self, shard_idx: int, examples: list[Any]) -> Path:
        """Write a batch of ExampleActivations into a float16 safetensors shard."""
        tensors: dict[str, np.ndarray] = {}
        index_rows: list[dict[str, Any]] = []

        for item in examples:
            qid = item.question_id
            tensors[f"{qid}::pre_gen"] = np.asarray(item.pre_gen, dtype=np.float16)
            tensors[f"{qid}::streaming"] = np.asarray(item.streaming, dtype=np.float16)
            tensors[f"{qid}::post_hoc_mean"] = np.asarray(item.post_hoc_mean, dtype=np.float16)
            tensors[f"{qid}::last_token"] = np.asarray(item.last_token, dtype=np.float16)
            index_rows.append(
                {
                    "question_id": qid,
                    "shard_idx": shard_idx,
                    "layers": [int(l) for l in item.layers],
                    "n_answer_tokens": int(item.streaming.shape[1]),
                    "hidden_size": int(item.streaming.shape[2]),
                    "streaming_positions": list(range(int(item.streaming.shape[1]))),
                    "dtype": "float16",
                }
            )

        out_path = self.shard_path(shard_idx)
        save_file(tensors, str(out_path))

        # Deduplicate existing index rows for this shard if rewriting, then append.
        existing = [r for r in self.load_index() if r["shard_idx"] != shard_idx]
        all_rows = existing + index_rows
        with self.index_path.open("w", encoding="utf-8") as fh:
            for row in all_rows:
                fh.write(json.dumps(row, sort_keys=True) + "\n")

        if shard_idx not in self._manifest["completed_shards"]:
            self._manifest["completed_shards"].append(shard_idx)
            self._manifest["completed_shards"].sort()
            self._save_manifest()
        return out_path

    def load_index(self) -> list[dict[str, Any]]:
        """Load all index records across completed shards."""
        if not self.index_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        for line in self.index_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def load_shard(self, shard_idx: int) -> dict[str, dict[str, Any]]:
        """Load all examples from a single shard keyed by question_id."""
        raw = load_file(str(self.shard_path(shard_idx)))
        idx_map = {r["question_id"]: r for r in self.load_index() if r["shard_idx"] == shard_idx}
        result: dict[str, dict[str, Any]] = {}
        for qid, meta in idx_map.items():
            result[qid] = {
                "question_id": qid,
                "layers": meta["layers"],
                "pre_gen": raw[f"{qid}::pre_gen"],
                "streaming": raw[f"{qid}::streaming"],
                "post_hoc_mean": raw[f"{qid}::post_hoc_mean"],
                "last_token": raw[f"{qid}::last_token"],
            }
        return result

    def load_example(self, question_id: str) -> dict[str, Any]:
        """Load activations for a single question_id."""
        for row in self.load_index():
            if row["question_id"] == question_id:
                raw = load_file(str(self.shard_path(row["shard_idx"])))
                return {
                    "question_id": question_id,
                    "layers": row["layers"],
                    "pre_gen": raw[f"{question_id}::pre_gen"],
                    "streaming": raw[f"{question_id}::streaming"],
                    "post_hoc_mean": raw[f"{question_id}::post_hoc_mean"],
                    "last_token": raw[f"{question_id}::last_token"],
                }
        raise KeyError(f"question_id {question_id!r} not found in {self.cache_dir}")

    def load_all(self) -> dict[str, dict[str, Any]]:
        """Load all indexed examples across all completed shards."""
        combined: dict[str, dict[str, Any]] = {}
        for s_idx in self._manifest["completed_shards"]:
            if self.shard_path(s_idx).exists():
                combined.update(self.load_shard(s_idx))
        return combined
