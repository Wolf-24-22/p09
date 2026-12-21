"""Causal residual-stream activation extraction and dry-run resource estimator.

CAUSAL FEATURE RULE (critical for D1 streaming validity & viva explanation):
For a prompt of length P and generated answer of length T:
  - ``pre_gen``       : h[P - 1]         -> streaming_valid = True (before token 0)
  - ``streaming``     : h[P + t], 0<=t<T -> streaming_valid = True (causal mask ensures
                        token P+t only attends to positions <= P+t; changing any future
                        token > P+t leaves h[P+t] strictly invariant)
  - ``post_hoc_mean`` : mean(h[P:P+T])   -> streaming_valid = False (POST-HOC; FORBIDDEN
                        in lead-time evaluation)
  - ``last_token``    : h[P + T - 1]     -> streaming_valid = False for early lead time
                        (SAPLMA-style end-of-answer representation)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from activations.cache import ActivationShardStore, compute_fingerprint
from eval.repro import DEFAULT_REPO_ROOT, get_git_hash, load_yaml_config, write_run_snapshot
from generate.generate import (
    generate_greedy_with_trace,
    get_num_hidden_layers,
    load_model_and_tokenizer,
    resolve_layers,
)


@dataclass
class ExampleActivations:
    """Extracted residual-stream activations stored in float16."""

    question_id: str
    layers: list[int]
    pre_gen: np.ndarray        # shape (L, H), float16, streaming_valid=True
    streaming: np.ndarray      # shape (L, T, H), float16, streaming_valid=True
    post_hoc_mean: np.ndarray  # shape (L, H), float16, streaming_valid=False ("post_hoc")
    last_token: np.ndarray     # shape (L, H), float16, streaming_valid=False ("post_hoc")


def extract_activations_for_example(
    model: Any,
    question_id: str,
    prompt_ids: list[int],
    answer_ids: list[int],
    layers: list[int],
    device: str | torch.device | None = None,
) -> ExampleActivations:
    """Run one teacher-forced causal forward pass and capture residual-stream states.

    Because decoder-only LMs use a strictly causal attention mask, slicing
    ``hidden_states[layer_idx + 1]`` at ``P - 1`` (``pre_gen``) and at
    ``P : P + T`` (``streaming``) guarantees zero future-token leakage.
    """
    if not prompt_ids:
        raise ValueError("prompt_ids must be non-empty")
    if not answer_ids:
        raise ValueError("answer_ids must be non-empty")

    if device is None:
        device = next(model.parameters()).device
    target_device = torch.device(device)

    p_len = len(prompt_ids)
    t_len = len(answer_ids)
    full_ids = torch.tensor([prompt_ids + answer_ids], dtype=torch.long, device=target_device)

    model.eval()
    with torch.no_grad():
        outputs = model(input_ids=full_ids, output_hidden_states=True, use_cache=False)

    hidden_states = outputs.hidden_states
    pre_list: list[np.ndarray] = []
    stream_list: list[np.ndarray] = []
    mean_list: list[np.ndarray] = []
    last_list: list[np.ndarray] = []

    for layer_idx in layers:
        # hidden_states[0] is the embedding output; block l is at index l + 1.
        hs = hidden_states[layer_idx + 1][0].detach().to(torch.float32).cpu().numpy()
        pre_vec = hs[p_len - 1]
        ans_vecs = hs[p_len : p_len + t_len]
        mean_vec = ans_vecs.mean(axis=0)
        last_vec = ans_vecs[-1]

        pre_list.append(pre_vec.astype(np.float16))
        stream_list.append(ans_vecs.astype(np.float16))
        mean_list.append(mean_vec.astype(np.float16))
        last_list.append(last_vec.astype(np.float16))

    return ExampleActivations(
        question_id=question_id,
        layers=list(layers),
        pre_gen=np.stack(pre_list, axis=0),
        streaming=np.stack(stream_list, axis=0),
        post_hoc_mean=np.stack(mean_list, axis=0),
        last_token=np.stack(last_list, axis=0),
    )


def estimate_extraction_resources(
    n_examples: int,
    num_selected_layers: int,
    hidden_size: int,
    avg_answer_tokens: float = 16.0,
    model_params_b: float = 3.0,
    load_in_4bit: bool = False,
    shard_size: int = 64,
) -> dict[str, Any]:
    """Estimate float16 disk footprint, shard count, VRAM, and T4 wall-clock time."""
    bytes_per_elem = 2  # float16
    vectors_per_example = 1 + avg_answer_tokens + 2  # pre_gen + streaming + post_hoc_mean + last_token
    bytes_per_example = num_selected_layers * hidden_size * vectors_per_example * bytes_per_elem
    total_bytes = int(n_examples * bytes_per_example)
    index_bytes = int(n_examples * 260)  # conservative JSONL metadata per row
    n_shards = max(1, int(np.ceil(n_examples / max(shard_size, 1))))

    weight_gb = model_params_b * (0.65 if load_in_4bit else 2.0)
    kv_overhead_gb = 1.6
    est_peak_vram_gb = round(weight_gb + kv_overhead_gb, 2)

    # Conservative T4 throughput estimates (s/example for greedy decode + 1 trace pass)
    sec_per_example = (0.35 if model_params_b <= 3.5 else 0.75) * (avg_answer_tokens / 16.0)
    est_gpu_minutes = round((n_examples * sec_per_example) / 60.0, 2)

    return {
        "n_examples": n_examples,
        "num_selected_layers": num_selected_layers,
        "hidden_size": hidden_size,
        "avg_answer_tokens": avg_answer_tokens,
        "shard_size": shard_size,
        "n_shards": n_shards,
        "estimated_activation_disk_mb": round(total_bytes / (1024 * 1024), 2),
        "estimated_index_disk_mb": round(index_bytes / (1024 * 1024), 3),
        "estimated_peak_vram_gb": est_peak_vram_gb,
        "estimated_t4_minutes": est_gpu_minutes,
        "fits_free_t4_15gb": est_peak_vram_gb <= 14.5,
    }


def _build_smoke_prompts(n: int = 8) -> list[tuple[str, str]]:
    templates = [
        "Question: What is the capital of france ? Answer:",
        "Question: What is the chemical symbol of gold ? Answer:",
        "Question: What is the capital of japan ? Answer:",
        "Question: What is the atomic number of carbon ? Answer:",
        "Question: What is the capital of india ? Answer:",
        "Question: What is the chemical symbol of oxygen ? Answer:",
        "Question: What is the capital of germany ? Answer:",
        "Question: What is the planet closest to sun ? Answer:",
    ]
    return [(f"smoke_{i:03d}", templates[i % len(templates)]) for i in range(n)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract causal residual-stream activations.")
    parser.add_argument("--config", required=True, help="Path to YAML run config (e.g. config/tiny.yaml).")
    parser.add_argument("--models-config", default="config/models.yaml", help="Path to models YAML.")
    parser.add_argument("--output-dir", default=None, help="Override cache output directory.")
    parser.add_argument("--dry-run", action="store_true", help="Estimate disk/VRAM/time only.")
    parser.add_argument("--n-examples", type=int, default=8, help="Number of smoke examples for CLI run.")
    args = parser.parse_args(argv)

    cfg = load_yaml_config(args.config)
    models_cfg = load_yaml_config(args.models_config)["models"]
    primary_key = cfg["primary_model"]
    mcfg = models_cfg[primary_key]
    is_smoke = bool(cfg.get("is_smoke", False))

    git_hash = get_git_hash(
        DEFAULT_REPO_ROOT,
        allow_dirty=bool(cfg.get("allow_dirty_git", False)) or is_smoke or args.dry_run,
    )
    layers = resolve_layers(int(mcfg["num_layers"]), str(cfg.get("layers_spec", "every_4th_plus_last")))
    out_dir = Path(args.output_dir or cfg.get("cache_dir", "results_smoke/activations_cache"))

    if args.dry_run:
        n_total = int(cfg.get("n_per_dataset", 1200)) * 3
        params_b = 0.001 if mcfg["model_id"] == "tiny_random" else (7.0 if "7b" in primary_key.lower() else 3.0)
        est = estimate_extraction_resources(
            n_examples=n_total,
            num_selected_layers=len(layers),
            hidden_size=int(mcfg["hidden_size"]),
            avg_answer_tokens=float(cfg.get("max_new_tokens", 16)) * 0.65,
            model_params_b=params_b,
            load_in_4bit=bool(mcfg.get("load_in_4bit", False)),
            shard_size=int(cfg.get("shard_size", 64)),
        )
        print(json.dumps(est, indent=2))
        if args.output_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "dry_run_estimate.json").write_text(json.dumps(est, indent=2), encoding="utf-8")
        return 0

    model, tokenizer = load_model_and_tokenizer(mcfg, seed=int(cfg["seeds"][0]))
    layers = resolve_layers(get_num_hidden_layers(model), str(cfg.get("layers_spec", "every_4th_plus_last")))
    fp = compute_fingerprint(
        model_id=str(mcfg["model_id"]),
        layers=layers,
        prompt_template="v1",
        seed=int(cfg["seeds"][0]),
        max_new_tokens=int(cfg.get("max_new_tokens", 12)),
    )
    store = ActivationShardStore(out_dir, fingerprint=fp, shard_size=int(cfg.get("shard_size", 32)))
    prompts = _build_smoke_prompts(args.n_examples)
    max_new = int(cfg.get("max_new_tokens", 12))

    shard_idx = 0
    if not store.is_shard_done(shard_idx):
        batch: list[ExampleActivations] = []
        for qid, prompt in prompts:
            trace = generate_greedy_with_trace(model, tokenizer, prompt, max_new_tokens=max_new)
            if not trace.answer_ids:
                continue
            batch.append(
                extract_activations_for_example(
                    model, qid, trace.prompt_ids, trace.answer_ids, layers
                )
            )
        store.write_shard(shard_idx, batch)

    write_run_snapshot(
        output_dir=out_dir,
        config=cfg,
        smoke=is_smoke,
        git_hash=git_hash,
        model_ids=[str(mcfg["model_id"])],
        seeds=list(cfg["seeds"]),
        protocol_path=DEFAULT_REPO_ROOT / "docs" / "PROTOCOL.md",
        extra={"fingerprint": fp, "layers": layers, "n_saved": len(store.load_index())},
    )
    print(f"Saved {len(store.load_index())} examples to {out_dir} (fingerprint={fp[:12]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
