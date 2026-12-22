# FINAL STATUS — Token-Level Epistemic Uncertainty Quantification via Internal Hidden-State Probes

Project status: **FINISHED (Case A)** — all Phases 0–9 passed, frozen protocol verified, real GPU Stage A (DEV) and one-shot Stage B (TEST) artifacts ingested and audited, `notebooks/analysis.ipynb` executed with zero errors, interactive Streamlit demo verified, and all unit tests green.

## 1. Provenance & Verification Hashes
- **Stage A (DEV — Colab Pro L4 GPU)**: `git_hash = 0ac74a34b12e152d94a7c37f5a6e3050cfe3bc27` (`39` files SHA-256 verified, `717` DEV predictions checked, `status = VERIFIED`)
- **Phase 7 Freeze Commit**: `7f61561dbb6f7cfbdc8b6de527c75a5d965657a2`
- **Frozen `docs/PROTOCOL.md` SHA-256**: `8603f5181b73b50b9009c8931bfd1e83f0ca279dd358f16ee4ee8e222ee69dfe`
- **Stage B (One-Shot TEST — Colab Pro L4 GPU)**: `git_hash = cfb7cb0bc95ad797443c0b74f5f79ee3464da37b` (`29` files SHA-256 verified, `1434` TEST predictions checked across 2 models, `status = VERIFIED`)
- **Global Entity-Grouped Splits (`seed = 42`, dedup trigram Jaccard ≥ 0.85)**: `train = 2151`, `dev = 717`, `locked_test = 717` (`test_ids_sha256 = 96c263be8d7c152daf94067dcde5efe0290dae545dc09ea08b490e6f96babc90`)
- **API Spend**: `\$0.00` (optional Groq LLM judge remained disabled)

## 2. What Ran vs What Did Not Run
### Ran (Real GPU Artifacts in `results/dev/` and `results/test/`)
- **Primary model**: `Qwen/Qwen2.5-3B-Instruct` (36 layers, hidden 2048, fp16; Stage A sweep selected Layer `24`, `token_causal_mean`, `C = 0.01`, Platt calibration; Stage B loaded frozen Stage A probe weights `loaded_frozen_stageA_probes = true`).
- **Cross-model**: `tiiuae/Falcon3-3B-Instruct` (22 layers, hidden 3072, fp16; Stage A sweep selected Layer `12`, `token_causal_mean`, `C = 0.01`).
- **Baselines**: mean/min token log-prob, perplexity, mean/max token entropy, single-pass `P(True)`, verbalized confidence, semantic entropy (`k = 8`, `cross-encoder/nli-deberta-v3-small`, subset per dataset), SAPLMA-style post-hoc last-token probe, `se_ridge_probe`, and `se_weak_logreg`.
- **Blind human audit (H3)**: `100` random rows, dual-annotated (`results/dev/audit_summary.json`).
- **Analyses & deliverables**: executed `notebooks/analysis.ipynb` (9/9 code cells with outputs, 0 errors), interactive Streamlit demo `demo/app.py` (offline real Qwen2.5-3B DEV examples + live tiny CPU model), complete `README.md`, and offline unit-test suite.

### Did Not Run
- **Optional 4-bit 7B model (`Qwen/Qwen2.5-7B-Instruct`)**: skipped to stay within Colab compute budget; protocol covers 2 distinct 3B model families (`qwen25_3b` and `falcon3_3b`).
- **Optional Groq LLM-judge fallback**: disabled (`\$0.00` spent); automatic labeling used normalized exact match + gold aliases + word-boundary containment per `docs/LABELING_RULE.md`.
- **Stage A saved probe weights for `falcon3_3b`**: Stage A exported saved `.npz` probe weights only for the primary model (`qwen25_3b`), so Stage B retrained `falcon3_3b` on Stage A `train` at its frozen layer `L12` (`loaded_frozen_stageA_probes = false` in `results/test/stageB_summary_falcon3_3b.json`).

## 3. Headline Verified Findings (From `results/dev/` and `results/test/`)

### Blind Human Audit (H3)
- Dual-annotated rows: `100` (`96` consensus, `4` annotator disagreements)
- Inter-annotator Cohen's kappa: **`0.9185`**
- Human-vs-automatic EM Cohen's kappa: **`0.8254`**
- Empirical automatic label-noise rate: **`0.0833`** (`8.33%`)
- Error breakdown: `em_false_negatives = 8`, `em_false_positives = 0`

### Mandatory Controls (H5 Limit: Shuffled-Label AUROC ≤ 0.60)
| Run | Shuffled AUROC | H5 Flagged | Random-Dir AUROC | Question-Length AUROC |
|---|---|---|---|---|
| Qwen2.5-3B DEV | `0.5116` | `False` | `0.5371` | `0.6169` |
| Qwen2.5-3B TEST | `0.4557` | `False` | `0.5286` | `0.6324` |
| Falcon3-3B DEV | `0.4849` | `False` | — | — |
| Falcon3-3B TEST | `0.4979` | `False` | `0.5691` | `0.6642` |

### Main Detection & Calibration (`Qwen2.5-3B-Instruct` & `Falcon3-3B-Instruct`)
- **Qwen2.5-3B DEV**: `logreg_primary_raw` AUROC `0.8313` `[0.7959, 0.8617]`, ECE `0.1063`, Brier `0.1659`, AURC `0.4080`; `logreg_primary_cal` (OOF Platt) AUROC `0.8271` `[0.7908, 0.8583]`, ECE **`0.0394`**, Brier `0.1545`.
- **Qwen2.5-3B One-Shot TEST**: `logreg_primary_raw` AUROC `0.8126` `[0.7777, 0.8424]`, AUPRC `0.8871`, TPR@5%FPR `0.3953`, ECE `0.1103`, Brier `0.1782`, AURC `0.4295`; `logreg_primary_cal` AUROC **`0.8126`**, ECE **`0.0334`**, Brier **`0.1639`**. At frozen DEV threshold `0.897434`: TEST TPR = **`0.3573`**, TEST FPR = **`0.0451`** (matching 5% target).
  - Key TEST comparisons: `small_mlp` **`0.8381`**, `baseline_mean_entropy` `0.7944`, `baseline_max_entropy` `0.7914`, `baseline_min_logprob` `0.7850`, `baseline_mean_logprob` `0.7841`, `massmean` `0.7724`, `baseline_p_true` `0.7682`, `baseline_semantic_entropy_subset` `0.7471`, `se_weak_logreg` `0.7224`, `baseline_verbalized` `0.6712` (ECE `0.4177`), `saplma_last_token` `0.6645` (ECE `0.3159`), `se_ridge_probe` `0.6331`.
- **Falcon3-3B One-Shot TEST**: `logreg_primary_raw/cal` AUROC `0.7910` `[0.7528, 0.8284]`, AUPRC `0.8968`, TPR@5%FPR `0.1569`, ECE `0.1169`, Brier `0.1724`. At frozen DEV threshold `0.903816`: TEST TPR = `0.4972`, TEST FPR = **`0.0904`** (above 5% target). `small_mlp` `0.8518`, `saplma_last_token` `0.8279`, `baseline_max_entropy` `0.8206`, `massmean` `0.8077`, `baseline_semantic_entropy_subset` `0.7951`, `baseline_verbalized` `0.5192` (ECE `0.5870`).

### D1 — Streaming Early-Warning Lead Time (Strictly `streaming_valid = True`)
- **Qwen2.5-3B TEST** (frozen DEV τ = `0.949236`): `probe_token_causal_mean_frozen_tau` achieved **`0.3763`** recall (`178/473` wrong answers) at **`0.0451`** trajectory FPR, median fire fraction **`0.3333`**, median **`2.0`** tokens before end (`mean 2.5449`). Outperformed `probe_pre_gen` (`0.3277`), `stream_min_logprob` (`0.3044`), and `stream_max_entropy` (`0.2981`) in recall.
- **Falcon3-3B TEST** (frozen DEV τ = `0.985146`): `probe_token_causal_mean_frozen_tau` recall `0.2703` (`143/529`), trajectory FPR `0.0372`, median fire fraction `0.25`, median `4.0` tokens before end (`mean 4.6643`). Note `stream_max_entropy` achieved higher recall (`0.3478`) on Falcon3-3B TEST.

### D2 — Cross-Domain Transfer, Calibration & PopQA Popularity (TEST, Qwen2.5-3B)
- Transfer AUROC drops sharply into PopQA: `sciq→popqa` `0.5617` (gap `0.2850`), `triviaqa→popqa` `0.5754` (gap `0.2713`), `LODO(not popqa)` `0.5815` (gap `0.2652`). Transfer between SciQ and TriviaQA holds up better: `sciq→triviaqa` `0.7128`, `LODO(not triviaqa)` `0.7144`, `LODO(not sciq)` `0.7002`, `triviaqa→sciq` `0.6732`.
- Platt recalibration consistently reduced cross-domain ECE (e.g., `sciq→popqa` `0.2462 → 0.0174`; `triviaqa→sciq` `0.2370 → 0.0369`; `LODO(not sciq)` `0.2457 → 0.0695`).
- PopQA popularity tertiles (TEST): `Low` `0.5759` (`n=81`, greedy acc `2.47%`), `Medium` `0.8552` (`n=81`, acc `16.05%`), `High` `0.8121` (`n=82`, acc `26.83%`).

### D3 — Label-Noise Robustness & Weak Supervision (TEST, Qwen2.5-3B)
- Symmetric training-only label noise degraded AUROC monotonically: `0%`: `0.8020` → `10%`: `0.7530` → `20%`: `0.7092` → `30%`: `0.6524`.
- Weak supervision from semantic entropy (`se_binary_weak` `0.7224`, `se_ridge_weak` `0.6331`) trailed clean gold supervision (`0.8020`) and roughly matched the `~15–20%` noisy-gold regime — above the empirical H3 audit noise rate (`8.33%`).

### Compute Cost Comparison (TEST)
- **Qwen2.5-3B**: linear probe **`0.011258 ms/token`** (`16,036` FLOPs/question at avg `3.91` tokens) vs semantic entropy `k = 8` + NLI (`1.191e12` FLOPs/question, **`74,272,587.9x`** ratio).
- **Falcon3-3B**: linear probe `0.012307 ms/token` (`37,627` FLOPs/question at avg `6.12` tokens) vs SE `k = 8` + NLI (`1.297e12` FLOPs/question, `34,470,254.3x` ratio).

## 4. Honest Limitations & Negative Results
1. **Question-length confound**: a trivial question-length-only baseline achieved `0.6169` (Qwen2.5-3B DEV), `0.6324` (Qwen2.5-3B TEST), and `0.6642` (Falcon3-3B TEST). Shorter/simpler questions correlate with correctness, so probes should always be interpreted relative to this baseline, not just `0.50`.
2. **PopQA difficulty warning (`< 15%` greedy accuracy)**: PopQA accuracy fell below `15%` on Qwen2.5-3B DEV (`14.98%`) and Falcon3-3B TEST (`8.20%`, with Low-popularity TEST tertile at only `2.47%` accuracy), leaving sparse positive examples and wide bootstrap CIs in Low popularity.
3. **`small_mlp` outperformed primary L2 LogReg on both models**: DEV `0.8736` vs `0.8313`, TEST `0.8381` vs `0.8126` (Qwen2.5-3B), TEST `0.8518` vs `0.7910` (Falcon3-3B). Per the frozen protocol, primary remained L2 LogReg without switching post-hoc.
4. **SAPLMA post-hoc last-token collapse on Qwen2.5-3B TEST**: dropped from `0.8549` (DEV) to `0.6645` (TEST, ECE `0.3159`), whereas it remained strong on Falcon3-3B TEST (`0.8279`). Cause not investigated post-hoc to preserve one-shot TEST integrity.
5. **Falcon3-3B TEST FPR drift & uncalibrated transfer**: applying the frozen DEV threshold (`0.903816`) yielded `0.0904` FPR on TEST (above the `0.05` target), and `loaded_frozen_stageA_probes` was `false` (retrained on Stage A train at L12).
6. **Automatic EM false negatives (`8.33%`)**: the H3 blind audit found `8` EM false negatives and `0` false positives across `96` consensus rows; several `missed_wrong` rows in `table_failure_cases.csv` likely reflect semantic paraphrases penalized by EM.
7. **Live CPU demo uses an uncalibrated tiny random model**: `demo/app.py` mode 1 displays real verified Qwen2.5-3B DEV examples (with question-level calibrated probe scores plus real per-token streaming NLL/entropy traces; per-token probe scores were not saved in Stage A JSONL), while mode 2 runs `models.tiny` randomly initialized on CPU to demonstrate causal scoring offline.

## 5. Exact Reproduction Commands
```powershell
$env:PYTHONUTF8 = '1'
.venv\Scripts\pytest.exe
.venv\Scripts\python.exe -m eval.run_dev --ingest-stageA results\stageA_incoming\stageA_bundle.tar.gz --audit-csv results\stageA_incoming\audit_blind_100_annotated.csv --output-dir results\dev
.venv\Scripts\python.exe -m eval.run_test --ingest-stageB results\stageB_incoming\stageB_bundle.tar.gz --expected-protocol-hash 8603f5181b73b50b9009c8931bfd1e83f0ca279dd358f16ee4ee8e222ee69dfe --output-dir results\test
.venv\Scripts\streamlit.exe run demo/app.py
```

## 6. Remaining Human-Only Tasks
- Read the cited papers and fill in the TODO rows of [docs/RELATED_WORK.md](docs/RELATED_WORK.md) (left intentionally blank per project rules — no AI-written literature claims).
- Write the final-year thesis/report using the verified tables and figures in `results/dev/`, `results/test/`, and `notebooks/analysis.ipynb`.
- Prepare viva answers using the protocol and limitations above (especially causal feature rule, entity-grouped splits, D1 lead-time definition, H3 audit kappa `0.9185`/`0.8254`, question-length confound, and `small_mlp` vs LogReg).
- Optional: push final commit to GitHub (`git push origin main`).
