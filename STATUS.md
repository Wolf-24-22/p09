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

## 2026-12-21 — Phase 2: Data, Entity-Grouped Splits, Labeling & Audit Tool [PASS]
- Implemented `data/prompts.py` (`v1` template + fingerprint), `data/loaders.py` (TriviaQA, PopQA JSON `possible_answers` + `s_pop`, open-ended SciQ, loud `DatasetLoadError`, offline tiny synthetic data), `data/splits.py` (trigram Jaccard dedup, global entity-grouped split, LODO views, `assert_no_leakage()`), `data/labels.py` (exact + alias + word-boundary containment, optional cached Groq judge with hard \$2.00 cap + JSONL log, difficulty check, blind audit export & Cohen's kappa scorer), and `data/noise.py` (train-only label noise injection).
- Finalized `docs/LABELING_RULE.md`.
- Tests: `test_prompts.py`, `test_loaders.py`, `test_splits.py`, `test_labels.py`, `test_noise.py`.
- Gate: `.venv\Scripts\pytest.exe` -> `34 passed in 7.60s`. Tiny smoke pipeline verified dedup (`60 -> 56`, splits `34/11/11`), `assert_no_leakage()`, honest `< 15%` difficulty warning on random model, and blind audit CSV export.

## 2026-12-21 — Phase 3: Uncertainty Baselines [PASS]
- Implemented `baselines/logprob.py` (mean/min logprob, perplexity, causal streaming variants), `baselines/entropy.py` (mean/max entropy, causal streaming variants), `baselines/p_true.py` (single-pass P(True) self-evaluation), `baselines/verbalized.py` (0–100 parser with explicit `parse_failed` flag), and `baselines/semantic_entropy.py` (lexical + bidirectional NLI clustering via `cross-encoder/nli-deberta-v3-small` with dynamic `id2label` lookup, plus cost dry-run CLI).
- Tests: `test_logprob.py`, `test_entropy.py`, `test_p_true.py`, `test_verbalized.py`, `test_semantic_entropy.py`.
- Gate: `.venv\Scripts\pytest.exe` -> `43 passed in 6.51s`. SE dry-run (`config/full.yaml`, 600 dev questions, `k=8`, NLI) -> 1,051.392 TFLOPs, ~25.36 min T4, \$0.00 API cost (`results_smoke/phase3_se_dryrun.json`).

## 2026-12-21 — Phase 4: Probes, OOF Calibration, Sweeps & Controls [PASS]
- Implemented `probes/features.py` (strict causal-feature enforcement via `assert_streaming_valid`), `probes/logreg.py` (L2 LogReg w/ optional `sample_weight`, safe `.npz`+`.json` serialization, SAPLMA post-hoc wrapper, `SELinearProbe`, `SEWeakLogisticProbe` with discrete-tie handling), `probes/massmean.py`, `probes/mlp.py` (entity-grouped internal validation early stopping), `probes/calibrate.py` (Platt, isotonic, and out-of-fold DEV calibration), `probes/layer_sweep.py`, and `probes/train.py` (3-seed training + shuffled-label w/ H5 guard, random-direction, and question-length controls).
- Bug caught and fixed during gate: `SEWeakLogisticProbe.fit_from_se` collapsed to all-zeros when discrete SE values tied at the median; now handles ties cleanly without editing tests.
- Tests: `test_features.py`, `test_logreg.py`, `test_massmean.py`, `test_mlp.py`, `test_calibrate.py` (incl. OOF calibration), `test_layer_sweep.py`, `test_train.py`.
- Gate: `.venv\Scripts\pytest.exe` -> `56 passed in 8.96s`. Tiny probe training + sweep + controls smoke saved to `results_smoke/phase4_probes/` (`flagged_h5: false`).
