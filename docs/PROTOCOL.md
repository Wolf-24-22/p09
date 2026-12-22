# Experimental Protocol (FROZEN — Phase 7)

FROZEN: true
PROTOCOL_VERSION: v1-frozen
FROZEN_DATE_UTC: 2026-12-22
STAGE_A_GIT_HASH: 0ac74a34b12e152d94a7c37f5a6e3050cfe3bc27

> [!IMPORTANT]
> This protocol was frozen in **Phase 7** after Stage A (train/dev) verification
> and the 100-row dual-annotator blind human audit (H3). Do **NOT** modify this
> file before the one-shot held-out TEST evaluation (Stage B / `eval/run_test.py`).
> Every hash-checked Stage B snapshot must match the SHA-256 of this exact file.

## 1. Datasets & Global Entity-Grouped Splits
- **Datasets (all verified `gated=False`)**:
  - `triviaqa`: `mandarjoshi/trivia_qa` (`rc.nocontext`, splits `validation` + `train` slice; HF `test` excluded)
  - `popqa`: `akariasai/PopQA` (`default`, split `test`, JSON `possible_answers` parsed, `s_pop` kept for popularity stratification)
  - `sciq`: `allenai/sciq` (`default`, pooled open-ended `question` + `correct_answer` only; distractors & support excluded)
- **Splitting Protocol** (verified `assert_no_leakage()`):
  - Global deduplication across datasets (`trigram_jaccard >= 0.85`).
  - Global entity-grouped 60/20/20 split (`seed=42`): `train = 2151`, `dev = 717`, `locked_test = 717`.
  - **Locked Test IDs SHA-256**: `96c263be8d7c152daf94067dcde5efe0290dae545dc09ea08b490e6f96babc90`
  - **Prompt Template**: `v1` (fixed across Stage A and Stage B).

## 2. Frozen Models, Layers, Feature Modes & Hyperparameters (Selected on DEV Only)
- **Seeds**: `[42, 43, 44]`
- **Primary Model (`qwen25_3b`)**: `Qwen/Qwen2.5-3B-Instruct` (36 layers, hidden 2048, fp16)
  - Frozen Layer: `layer_idx = 24` (`layer_pos = 6` in Stage A grid; normalized depth `24/35 = 0.6857`)
  - Frozen Feature Mode: `token_causal_mean` (`streaming_valid = True`)
  - Frozen Regularization: `C = 0.01` (L2-regularized logistic regression on standardized activations, `class_weight="balanced"`)
  - Frozen Calibrator: Platt scaling (`results/dev/probes/qwen25_3b/calibrator_platt.json`)
  - Frozen DEV 5%-FPR Primary Threshold (calibrated): `0.897434`
  - Frozen DEV 5%-Trajectory-FPR D1 Streaming Lead-Time Threshold: `0.9492364168066252`
  - Saved Stage A Probe Weights: `results/dev/probes/qwen25_3b/primary_logreg_seed{42,43,44}.npz`
- **Cross-Model (`falcon3_3b`)**: `tiiuae/Falcon3-3B-Instruct` (22 layers, hidden 3072, fp16)
  - Frozen Layer: `layer_idx = 12` (`layer_pos = 3` in Stage A grid; normalized depth `12/21 = 0.5714`)
  - Frozen Feature Mode: `token_causal_mean` (`streaming_valid = True`)
  - Frozen Regularization: `C = 0.01`
  - Frozen Calibrator: Platt scaling
  - Frozen DEV 5%-FPR Primary Threshold: `0.903816`
  - Frozen DEV 5%-Trajectory-FPR D1 Streaming Lead-Time Threshold: `0.9851464488606365`
- **NLI Clustering Model (Semantic Entropy)**: `cross-encoder/nli-deberta-v3-small` (`k = 8`, `max_subset_per_dataset = 200`)

## 3. Metrics & Statistical Protocol
- **Detection**: AUROC, AUPRC, TPR at frozen 5% FPR threshold, selective prediction (AURC, E-AURC), calibration (ECE, Brier).
- **Confidence Intervals**: 95% bootstrap CIs clustered by `question_id` (`1000` resamples); paired cluster bootstrap for differences; 3 seeds.
- **D1 (Streaming Early-Warning Lead Time)**: strictly `streaming_valid=True` features only (post-hoc excluded); trajectory-level FPR threshold frozen on DEV (`target_fpr = 0.05`); compared against `pre_gen`, `stream_min_logprob`, and `stream_max_entropy`.
- **D2 (Transfer & Calibration)**: pairwise Train(A)->Eval(B) and Leave-One-Dataset-Out (LODO), raw vs Platt-recalibrated ECE/Brier, generalization gap, PopQA popularity tertiles (`s_pop`), cross-model normalized-depth comparison.
- **D3 (Label Noise & Weak Supervision)**: training-only symmetric noise `[0.0, 0.1, 0.2, 0.3]` across 3 seeds vs `se_ridge_weak` and `se_binary_weak`, evaluated on clean target split; anchored by empirical human-audit noise rate below.
- **Mandatory Controls**: shuffled-label probe (H5 limit `<= 0.60`), random-direction probe, question-length-only probe.

## 4. Blind Human Audit Results (H3 — From `results/dev/audit_summary.json`)
- Dual-annotated rows: `100` (consensus: `96`, annotator disagreements: `4`)
- Inter-annotator Cohen's kappa: `0.9185`
- Human-vs-automatic EM Cohen's kappa: `0.8254`
- Empirical automatic label noise rate: `0.0833` (8.33%)
- Error breakdown: `em_false_negatives = 8`, `em_false_positives = 0`

## 5. Key Stage A DEV Summary & Honest Limitations (From `results/dev/`)
- **Primary L2 LogReg (DEV)**: raw AUROC `0.8313` `[0.7959, 0.8617]`, ECE `0.1063`, Brier `0.1659`; OOF Platt-calibrated AUROC `0.8271` `[0.7908, 0.8583]`, ECE `0.0394`, Brier `0.1545`.
- **Comparison Probes / Baselines (DEV)**: `small_mlp` `0.8736`, `saplma_last_token` (post-hoc) `0.8549`, `baseline_mean_entropy` `0.8135`, `baseline_p_true` `0.8005`, `baseline_mean_logprob` `0.7924`, `baseline_semantic_entropy_subset` `0.7629`, `baseline_verbalized` `0.6867` (ECE `0.4344`).
- **Controls (DEV)**: shuffled-label `0.5116` (`falcon3_3b`: `0.4849`, both clean `<= 0.60`), random-direction `0.5371`, **question-length-only `0.6169`** (honest confound to discuss).
- **Difficulty Warning (Honest Limitation)**: PopQA greedy accuracy is `14.98%` (`qwen25_3b`) and `10.10%` (`falcon3_3b`), triggering the `< 15%` sparse-positives warning (TriviaQA: `40.04%` / `27.00%`; SciQ: `49.04%` / `43.28%`). Retained without alteration to preserve honest cross-domain and popularity reporting.
- **Note on `small_mlp` vs Primary LogReg**: `small_mlp` outperformed primary L2 LogReg on DEV (`0.8736` vs `0.8313`). Primary remains L2 LogReg per protocol; Stage B reports BOTH honestly on TEST without switching.

## 6. One-Shot TEST Rule
`eval/run_test.py` refuses to execute unless ALL 5 guards pass:
1. Clean `git_hash` (not `"uncommitted"`).
2. This file contains `FROZEN: true`.
3. `--expected-protocol-hash` matches the exact SHA-256 of this file.
4. Explicit `--confirm-one-shot-test` flag is passed.
5. No prior `results/test/run_snapshot.json` exists.
The held-out test split is evaluated **ONCE** with zero setting changes afterward.
