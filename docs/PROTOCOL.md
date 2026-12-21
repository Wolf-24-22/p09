# Experimental Protocol (DRAFT — NOT YET FROZEN)

FROZEN: false
PROTOCOL_VERSION: v0-draft

> [!IMPORTANT]
> This file will be finalized and frozen in **Phase 7** after Stage A (train/dev)
> analysis and human label audit (H3). No test-split evaluation is permitted
> while `FROZEN: false`.

## Planned Core Design
- **Primary Model**: `Qwen/Qwen2.5-3B-Instruct` (`fp16`, layers `[0, 4, 8, 12, 16, 20, 24, 28, 32, 35]`)
- **Cross-Model**: `tiiuae/Falcon3-3B-Instruct` (`fp16`, layers `[0, 4, 8, 12, 16, 20, 21]`)
- **Optional Scaling Model**: `Qwen/Qwen2.5-7B-Instruct` (`4-bit NF4`, layers `[0, 4, 8, 12, 16, 20, 24, 27]`)
- **Datasets**: TriviaQA (`rc.nocontext`), PopQA, SciQ (open-ended short answer)
- **Splitting**: Global entity-grouped 60/20/20 (train/dev/test), near-duplicate removal across datasets (`threshold=0.85`), Leave-One-Dataset-Out (LODO) for D2 transfer.
- **Seeds**: `[42, 43, 44]`
- **Primary Probe**: L2-regularized logistic regression on standardized residual-stream activations
- **Contributions**:
  - **D1**: Streaming-valid early-warning lead time (pre-gen + token-by-token only; post-hoc excluded)
  - **D2**: Cross-domain (LODO + pairwise, recalibrated vs raw) & cross-model transfer + calibration
  - **D3**: Label-noise robustness (0/10/20/30%) & weak supervision from semantic entropy vs EM vs gold
- **Selection on DEV Only**: Layer, feature mode, regularization `C`, calibrator, alarm threshold `tau` at 5% trajectory-level FPR.
- **One-Shot Test Rule**: `eval/run_test.py` requires `FROZEN: true`, matching protocol SHA-256, clean git hash, `--confirm-one-shot-test`, and absent prior test snapshot.
- **Controls**: Shuffled-label probe (stop with H5 if mean AUROC > 0.60), random-direction probe, question-length-only probe.

## Frozen Values (filled in Phase 7)
- Selected primary layer: TBD
- Selected feature mode: TBD
- Selected regularization `C`: TBD
- Selected calibrator: TBD
- Selected alarm threshold `tau` (5% trajectory FPR on dev): TBD
- Empirical human-audit label noise rate: TBD
