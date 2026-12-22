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

## 2026-12-21 — Phase 5: Evaluation Suite (D1, D2, D3, Tables, Figures, One-Shot Test Guard) [PASS]
- Implemented `eval/stats.py` (question-clustered bootstrap CIs, paired cluster bootstrap diffs, seed aggregation), `eval/metrics.py` (AUROC, AUPRC, TPR@5%FPR, ECE, Brier, probe vs SE cost comparison), `eval/selective.py` (accuracy-coverage, AURC, E-AURC), `eval/leadtime.py` (D1 strictly streaming-valid, trajectory-level FPR calibration, token-weighted `1/T_i` probe), `eval/transfer.py` (D2 pairwise + LODO raw vs recalibrated, normalized-depth cross-model alignment, PopQA popularity buckets), `eval/noise_exp.py` (D3 train-only noise sweep + EM-only + SE weak supervision), `eval/run_dev.py` (full DEV runner refusing `split='test'`, 7 tables + 8 PNG figures stamped `SMOKE - NOT RESULTS`), and `eval/run_test.py` (all 5 one-shot TEST guards).
- Tests: `test_stats.py`, `test_metrics.py`, `test_selective.py`, `test_leadtime.py`, `test_transfer.py`, `test_noise_exp.py`, `test_run_dev.py`, `test_run_test.py`.
- Gate: `.venv\Scripts\pytest.exe` -> `69 passed in 26.32s`. Full tiny smoke `eval.run_dev --config config/tiny.yaml` produced all 14 table files (CSV+MD) and all 8 PNG figures in `results_smoke/`.

## 2026-12-21 — Phase 6: Stage A Colab/Kaggle Notebook, Ingestor & H2+H3 Handoff [PASS — STOPPED AT H2+H3]
- Implemented `eval/stage_a.py` (`package_stageA_bundle` excluding heavy shards + SHA-256 manifest, and `ingest_stageA_bundle` verifying clean `git_hash`, SHA-256 integrity, zero test-ID leakage, H5 shuffled-label control `<= 0.60`, and scoring dual-annotator blind audit CSV).
- Built and validated `notebooks/stageA_colab.ipynb` (12 cells, Colab/Kaggle T4 auto-detect, train/dev only, resumable, primary `Qwen/Qwen2.5-3B-Instruct`, cross-model `tiiuae/Falcon3-3B-Instruct`, optional `Qwen/Qwen2.5-7B-Instruct` 4-bit, exports compact `stageA_bundle.tar.gz` + `audit_blind_100.csv`).
- Added `tests/test_stageA_pipeline.py` (nbformat validation, AST parsing of every code cell, no test-eval assertion, bundle tampering/leakage/H5/audit round-trip tests).
- Updated `README.md` and wrote `NEEDS_HUMAN.md` detailing exact **H2 (GPU Stage A)** and **H3 (100-row blind human audit)** steps and PowerShell resume command.
- Gate: `.venv\Scripts\pytest.exe` -> `71 passed in 25.14s`; tiny `eval.run_dev` smoke OK; `HYGIENE OK`.
- **Status: STOPPED waiting for H2 + H3 human handoff (`NEEDS_HUMAN.md`).**

## 2026-12-21 — Pre-Colab T4 Readiness Fixes [PASS]
- Enabled KV-cache (`past_key_values`, `use_cache=True` w/ fallback for mock models) and model-device default in `generate/generate.py` for faster greedy decoding and `k=8` semantic entropy sampling on T4.
- Updated `eval/run_dev.py`: `tqdm` shard progress bar; DEV-only `P(True)` & verbalized confidence; independent TRAIN and DEV Semantic Entropy subset budgets (seeded on resume); partial-subset SE support in `probes/train.py` and `eval/noise_exp.py`; added `se_ridge_probe` & `se_weak_logreg` to main detection table.
- Updated `notebooks/stageA_colab.ipynb` Cell 2 with `REPO_SLUG="Wolf-24-22/p09"`, optional `GH_TOKEN` Secret auto-detection for private repos, and explicit `sys.path.insert(0, str(REPO_DIR))`.
- Added regression checks in `tests/test_run_dev.py` asserting SE baseline and SE-weak probe rows appear in `table_main_detection.csv` and `table_noise_d3.csv`.
- Verification: `.venv\Scripts\pytest.exe` -> `71 passed`; `eval.run_dev --config config/tiny.yaml` -> OK; `HYGIENE OK`.

## 2026-12-21 — Fix Colab System RAM OOM & Idempotent Run All [PASS]
- `generate/generate.py`: direct-to-GPU weight streaming (`device_map={"": target_device}`) with `dtype` (fallback to `torch_dtype` for older `transformers`) to avoid buffering 3B weights in Colab's 12.7 GB System RAM.
- `eval/run_dev.py`: per-shard `torch.cuda.empty_cache()`, explicit unload of `model`, `tokenizer`, and `nli_scorer` before loading float16 activation shards into RAM, and cleanup of `acts` at end.
- `notebooks/stageA_colab.ipynb`: Cell 1 hard-asserts `torch.cuda.is_available()` (prevents silent CPU reconnect OOM); Cells 7 & 9 auto-skip if `stageA_summary.json` already exists on Drive/Kaggle and clear GPU cache between models.

## 2026-12-22 — Phase 7: Stage A Ingestion, Human Audit Scoring & Protocol FREEZE [PASS]
- Converted `results/stageA_incoming/audit_blind_100.xlsx` (100/100 dual-annotated rows) to UTF-8 CSV and ingested `stageA_bundle.tar.gz` (`0ac74a34b12e`, 39 files SHA-256 verified, 717 DEV predictions checked, zero test-ID leakage) into `results/dev/`.
- Blind human audit (`results/dev/audit_summary.json`): inter-annotator Cohen's kappa = `0.9185` (96/100 consensus, 4 disagreements), human-vs-auto EM kappa = `0.8254`, empirical label noise rate = `0.0833` (`8` EM false negatives, `0` EM false positives).
- H5 shuffled-label controls clean: `qwen25_3b = 0.5116`, `falcon3_3b = 0.4849` (both `<= 0.60`).
- Froze `docs/PROTOCOL.md` (`FROZEN: true`, `PROTOCOL_VERSION: v1-frozen`, SHA-256 = `8603f5181b73b50b9009c8931bfd1e83f0ca279dd358f16ee4ee8e222ee69dfe`).
- Key frozen DEV settings: `qwen25_3b` Layer `24` (`token_causal_mean`, `C=0.01`, Platt cal, 5%-FPR primary thr `0.897434`, D1 traj thr `0.9492364168066252`); `falcon3_3b` Layer `12` (`token_causal_mean`, `C=0.01`, 5%-FPR primary thr `0.903816`, D1 traj thr `0.9851464488606365`).

## 2026-12-22 — Phase 8: Stage B One-Shot TEST Pipeline, Notebook & H2 Handoff [PASS — STOPPED AT H2]
- Expanded `eval/run_test.py` with `run_stageB_test_pipeline`, `package_stageB_bundle`, `ingest_stageB_bundle`, and `--ingest-stageB` CLI while keeping all 5 one-shot guards intact.
- Built and validated `notebooks/stageB_colab.ipynb` (8 cells, embeds exact frozen `PROTOCOL_HASH = 8603f5181b73b50b9009c8931bfd1e83f0ca279dd358f16ee4ee8e222ee69dfe`, extracts single frozen layer per model: `L24` for `qwen25_3b`, `L12` for `falcon3_3b`, reuses Stage A `data_jsonl/` and saved `qwen25_3b` probes + Platt calibrator).
- Added `tests/test_stageB_pipeline.py` (nbformat + AST checks, frozen hash check, package/ingest round-trip, tamper/protocol-mismatch/uncommitted/non-test-ID/H5/rerun guards).
- Updated `NEEDS_HUMAN.md` for **H2 — GPU Stage B One-Shot TEST**.
- Gate: `docs/PROTOCOL.md` hash UNCHANGED (`8603f5181b73...`); `.venv\Scripts\pytest.exe` -> `73 passed in 42.71s`; `HYGIENE OK`.
- **Status: STOPPED waiting for H2 one-shot GPU Stage B (`NEEDS_HUMAN.md`).**

## 2026-12-22 — Phase 9: Stage B TEST Ingest, Final Analysis, Streamlit Demo & Docs [PASS — FINISHED Case A]
- Ingested verified Stage B one-shot TEST bundle (`cfb7cb0bc95ad797443c0b74f5f79ee3464da37b`, `29` files SHA-256 verified, `1434` TEST predictions checked, frozen `PROTOCOL_HASH = 8603f5181b73b50b9009c8931bfd1e83f0ca279dd358f16ee4ee8e222ee69dfe` unchanged) into `results/test/`.
- H5 shuffled-label controls clean on TEST: `qwen25_3b = 0.4557`, `falcon3_3b = 0.4979` (both `<= 0.60`).
- Headline Qwen2.5-3B TEST: `logreg_primary_raw` AUROC `0.8126` `[0.7777, 0.8424]`, `logreg_primary_cal` ECE `0.0334`, Brier `0.1639`, frozen DEV thr TPR/FPR `0.3573 / 0.0451`; D1 streaming lead-time recall `0.3763` at traj FPR `0.0451` (median `2.0` tokens early, `0.3333` fraction); `small_mlp` `0.8381`; `saplma_last_token` `0.6645`; question-length control `0.6324`.
- Built and executed `notebooks/analysis.ipynb` in-place via `nbclient` reading exclusively from `results/dev/` and `results/test/` (`9/9` code cells executed with outputs, `0` errors).
- Implemented `demo/helpers.py`, `demo/app.py` (Streamlit 1.68, offline real Qwen2.5-3B DEV examples + live tiny CPU model, zero `unsafe_allow_html`, zero `use_container_width`, `alt=` on all charts/tables, non-color text risk labels), and `tests/test_demo.py` (AppTest + notebook checks).
- Verified Streamlit demo headless via `/_stcore/health` and `/_stcore/agent/interact`.
- Finalized `README.md`, `FINAL_STATUS.md`, and `NEEDS_HUMAN.md` (marked resolved). `docs/RELATED_WORK.md` intentionally preserved as human TODO stub.
