# Token-Level Epistemic Uncertainty Quantification via Internal Hidden-State Probes

Final-year ML research project evaluating lightweight residual-stream probes (primary: L2-regularized logistic regression) to predict whether an open-weight LLM's greedy answer will be wrong **before generation finishes**.

## Research Contributions
- **D1 — Streaming Early-Warning Lead Time**: quantify how early strictly causal, streaming-valid probes flag wrong answers relative to a trajectory-level 5% false-alarm rate (with pre-generation comparison; post-hoc features strictly excluded from lead time).
- **D2 — Cross-Domain & Cross-Model Transfer with Calibration**: leave-one-dataset-out (LODO) and pairwise domain transfer (raw vs Platt-recalibrated), PopQA popularity stratification, and cross-family normalized-depth alignment (`Qwen2.5-3B-Instruct` vs `Falcon3-3B-Instruct`).
- **D3 — Label Noise & Weak Supervision**: robustness to 0/10/20/30% training-only label noise, comparing gold labels and semantic-entropy weak supervision, anchored by a 100-row blind dual-annotator human audit.

## Local Setup (Windows PowerShell, Python 3.11)
```powershell
$env:PYTHONUTF8 = '1'
$env:UV_LINK_MODE = 'copy'
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe --link-mode=copy torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv\Scripts\python.exe --link-mode=copy -r requirements.txt
uv pip install --python .venv\Scripts\python.exe --link-mode=copy nbclient ipykernel
```

## Local CPU Verification & Offline Smoke Pipeline
```powershell
$env:PYTHONUTF8 = '1'
# Run full unit-test suite (offline, zero downloads/APIs)
.venv\Scripts\pytest.exe

# Estimate Stage A disk, VRAM, and T4 runtime
.venv\Scripts\python.exe -m activations.extract --config config/full.yaml --dry-run
.venv\Scripts\python.exe -m baselines.semantic_entropy --config config/full.yaml --dry-run

# Run end-to-end offline tiny-model DEV smoke (outputs stamped "SMOKE - NOT RESULTS")
.venv\Scripts\python.exe -m eval.run_dev --config config/tiny.yaml
```

## Full Reproduction Pipeline (GPU Stage A -> Freeze -> One-Shot Stage B)

### Stage A — Train & DEV Only (`notebooks/stageA_colab.ipynb`)
1. Open `notebooks/stageA_colab.ipynb` in **Google Colab Pro (L4/T4 GPU, High-RAM)** or **Kaggle (T4 GPU)** and run all cells.
2. Heavy `.safetensors` activation shards stay on the GPU machine; download `stageA_bundle.tar.gz` and `audit_blind_100.csv` from Drive/Kaggle output.
3. Have two annotators blindly fill `annotator_1_correct` and `annotator_2_correct` (`1` or `0`) in `audit_blind_100.csv` following `docs/LABELING_RULE.md`.
4. Place returned files in `results/stageA_incoming/` and ingest locally:
```powershell
$env:PYTHONUTF8 = '1'
.venv\Scripts\python.exe -m eval.run_dev `
  --ingest-stageA results\stageA_incoming\stageA_bundle.tar.gz `
  --audit-csv results\stageA_incoming\audit_blind_100_annotated.csv `
  --output-dir results\dev
```

### Phase 7 — Protocol Freeze
Freeze `docs/PROTOCOL.md` (`FROZEN: true`, SHA-256 = `8603f5181b73b50b9009c8931bfd1e83f0ca279dd358f16ee4ee8e222ee69dfe`) before running any held-out test evaluation.

### Stage B — One-Shot Held-Out TEST (`notebooks/stageB_colab.ipynb`)
1. Open `notebooks/stageB_colab.ipynb` in Colab Pro (same Drive holding `MyDrive/p09_hidden_probes_stageA/`) and run all cells once.
2. Download `stageB_bundle.tar.gz` into `results/stageB_incoming/` and ingest locally:
```powershell
$env:PYTHONUTF8 = '1'
.venv\Scripts\python.exe -m eval.run_test `
  --ingest-stageB results\stageB_incoming\stageB_bundle.tar.gz `
  --expected-protocol-hash 8603f5181b73b50b9009c8931bfd1e83f0ca279dd358f16ee4ee8e222ee69dfe `
  --output-dir results\test
```

## Final Analysis Notebook & Interactive Demo
```powershell
$env:PYTHONUTF8 = '1'
# Re-execute analysis notebook (reads ONLY from results/dev/ and results/test/)
.venv\Scripts\python.exe -c "import nbformat; from nbclient import NotebookClient; p='notebooks/analysis.ipynb'; nb=nbformat.read(p,4); NotebookClient(nb,timeout=120,kernel_name='python3').execute(); nbformat.write(nb,p)"

# Launch interactive Streamlit demo (offline real Qwen2.5-3B DEV examples + live tiny CPU model)
.venv\Scripts\streamlit.exe run demo/app.py
```

## Reproducibility & Safety Guarantees
- Real runs refuse to start if `git_hash` would be `"uncommitted"`.
- Smoke outputs live exclusively in `results_smoke/` (gitignored) and are stamped `"SMOKE - NOT RESULTS"`.
- `eval/run_test.py` enforces 5 one-shot guards (clean git hash, `FROZEN: true`, exact `PROTOCOL_HASH`, explicit confirmation flag, and no prior `results/test/run_snapshot.json`).
- All datasets and models are verified ungated; optional Groq LLM-judge fallback is disabled by default (`\$0.00` spent).

## Key Verified Artifacts
- Frozen protocol: [docs/PROTOCOL.md](docs/PROTOCOL.md)
- Labeling rule: [docs/LABELING_RULE.md](docs/LABELING_RULE.md)
- Final status & honest limitations: [FINAL_STATUS.md](FINAL_STATUS.md)
- Executed analysis notebook: [notebooks/analysis.ipynb](notebooks/analysis.ipynb)
- Real DEV results: `results/dev/`
- Real one-shot TEST results: `results/test/`
- Related work stub (for human completion): [docs/RELATED_WORK.md](docs/RELATED_WORK.md)

## Verified Open-Weight Models & Datasets (All Ungated)
- Primary: `Qwen/Qwen2.5-3B-Instruct` (36 layers, hidden 2048, fp16) — frozen layer `L24`
- Cross-model: `tiiuae/Falcon3-3B-Instruct` (22 layers, hidden 3072, fp16) — frozen layer `L12`
- NLI Clustering (SE baseline): `cross-encoder/nli-deberta-v3-small` (`k = 8`)
- Optional 4-bit (not run): `Qwen/Qwen2.5-7B-Instruct`
- Datasets: `mandarjoshi/trivia_qa` (`rc.nocontext`), `akariasai/PopQA`, `allenai/sciq`
