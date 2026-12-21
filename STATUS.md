# Project Status Log

Chronological phase log (updated after each phase gate passes).

<!-- Entries appended below -->

## 2026-12-21 — Phase 0: Setup & Reproducibility Foundation [PASS]
- Initialized git repo (`main`), Python 3.11.15 `.venv` via `uv`, installed CPU-only PyTorch (`2.16.0+cpu`), `transformers==5.27.1`, and all core dependencies (`UV_LINK_MODE=copy` for OneDrive compatibility).
- Verified ungated Hugging Face models (`Qwen/Qwen2.5-3B-Instruct`, `tiiuae/Falcon3-3B-Instruct`, `Qwen/Qwen2.5-7B-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`, `cross-encoder/nli-deberta-v3-small`) and datasets (`mandarjoshi/trivia_qa`, `akariasai/PopQA`, `allenai/sciq`).
- Created repo layout, YAML configs, docs stubs (`RELATED_WORK.md` strictly TODO rows), `eval/repro.py` (dirty-git guard, SHA-256, smoke stamping, UTF-8 subprocess helper), and `tests/test_repro.py`.
- Gate: `.venv\Scripts\pytest.exe` -> `7 passed in 1.35s`. Added `.claude-flow/` to `.gitignore`.

## 2026-12-21 — Phase 1: Model & Activation Utilities [PASS]
- Implemented `generate/generate.py` (`TinyTokenizer`, offline tiny random GPT-2 loader, HF fp16/4-bit loader with `[H1]` gated-model error, `resolve_layers`, greedy trace, deterministic sampling).
- Implemented `activations/extract.py` (strictly causal `pre_gen`, `streaming`, plus explicitly post-hoc `post_hoc_mean` and `last_token`, float16 output, `--dry-run` estimator, CLI).
- Implemented `activations/cache.py` (SHA-256 fingerprint check, resumable float16 `safetensors` shards, `index.jsonl`, `manifest.json`).
- Tests: `tests/test_generate.py`, `tests/test_extract.py` (incl. strict future-token causal invariance), `tests/test_cache.py` (incl. resume & fingerprint mismatch).
- Gate: `.venv\Scripts\pytest.exe` -> `17 passed in 15.44s`. Dry-run `config/full.yaml` -> 2,615.62 MB disk, 7.6 GB VRAM, ~20.48 min on T4. Tiny CPU extraction -> 8 examples saved in `results_smoke/phase1_extract/`.
