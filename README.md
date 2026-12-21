# Token-Level Epistemic Uncertainty Quantification via Internal Hidden-State Probes

Final-year ML research project evaluating lightweight residual-stream probes (primary: L2-regularized logistic regression) to predict whether an open-weight LLM's answer will be wrong **before generation finishes**.

## Research Contributions
- **D1 — Streaming Early-Warning Lead Time**: quantify how early streaming-valid probes flag wrong answers relative to a trajectory-level false-alarm rate (with pre-generation comparison; post-hoc features strictly excluded).
- **D2 — Cross-Domain & Cross-Model Transfer with Calibration**: leave-one-dataset-out and pairwise domain transfer (raw vs recalibrated), PopQA popularity stratification, and cross-family normalized-depth alignment.
- **D3 — Label Noise & Weak Supervision**: robustness to 0/10/20/30% training-only label noise, comparing gold labels, EM-only labels, and semantic-entropy weak supervision, anchored by a 100-row blind dual-annotator human audit.

## Local Setup (Windows PowerShell, Python 3.11)
```powershell
$env:PYTHONUTF8 = '1'
$env:UV_LINK_MODE = 'copy'
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe --link-mode=copy torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv\Scripts\python.exe --link-mode=copy -r requirements.txt
```

## Local CPU Verification & Smoke Pipeline
```powershell
$env:PYTHONUTF8 = '1'
# Run full unit-test suite (offline, zero downloads/APIs)
.venv\Scripts\pytest.exe

# Estimate full Stage A disk, VRAM, and T4 runtime
.venv\Scripts\python.exe -m activations.extract --config config/full.yaml --dry-run
.venv\Scripts\python.exe -m baselines.semantic_entropy --config config/full.yaml --dry-run

# Run end-to-end offline tiny-model DEV smoke (outputs stamped "SMOKE - NOT RESULTS")
.venv\Scripts\python.exe -m eval.run_dev --config config/tiny.yaml
```

## GPU Stage A (Free Colab / Kaggle T4 — Train & Dev Only)
1. Upload/open `notebooks/stageA_colab.ipynb` in **Google Colab** (GPU -> T4) or **Kaggle** (Accelerator -> GPU T4 x2 / T4).
2. Run all cells sequentially. Heavy `.safetensors` activation shards remain on fast local GPU SSD; only the compact `stageA_bundle.tar.gz` (< 25 MB) and `audit_blind_100.csv` are saved to Google Drive / Kaggle output.
3. Have two annotators fill `annotator_1_correct` and `annotator_2_correct` (`1` or `0`) inside `audit_blind_100.csv` blindly (see `docs/LABELING_RULE.md`).
4. Place returned files under `results/stageA_incoming/` and ingest locally:
```powershell
$env:PYTHONUTF8 = '1'
.venv\Scripts\python.exe -m eval.run_dev `
  --ingest-stageA results\stageA_incoming\stageA_bundle.tar.gz `
  --audit-csv results\stageA_incoming\audit_blind_100_annotated.csv `
  --output-dir results\dev
```

## Safety & Reproducibility Guarantees
- Smoke outputs live exclusively in `results_smoke/` (gitignored) and are stamped `"SMOKE - NOT RESULTS"`.
- Real runs refuse to start if `git_hash` would be `"uncommitted"`.
- Held-out `test` split is locked and never evaluated until the Phase 7 freeze commit and `eval/run_test.py` passes all 5 one-shot guards.
- Optional LLM-judge fallback (`GroqJudgeClient`) is disabled by default and hard-capped at `\$2.00` USD total.

## Verified Open-Weight Models & Datasets (All Ungated)
- Primary: `Qwen/Qwen2.5-3B-Instruct` (36 layers, hidden 2048, fp16)
- Cross-model: `tiiuae/Falcon3-3B-Instruct` (22 layers, hidden 3072, fp16)
- Optional 4-bit: `Qwen/Qwen2.5-7B-Instruct` (28 layers, hidden 3584, 4-bit NF4)
- NLI Clustering: `cross-encoder/nli-deberta-v3-small`
- Datasets: `mandarjoshi/trivia_qa` (`rc.nocontext`), `akariasai/PopQA`, `allenai/sciq`
