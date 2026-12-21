# Token-Level Epistemic Uncertainty Quantification via Internal Hidden-State Probes

Final-year ML research project investigating lightweight residual-stream probes (primary: L2-regularized logistic regression) to predict whether an open-weight LLM's answer will be wrong **before generation finishes**.

## Research Contributions
- **D1 — Streaming Early-Warning Lead Time**: quantify how early streaming-valid probes flag wrong answers relative to a trajectory-level false-alarm rate (with pre-generation comparison; post-hoc features excluded).
- **D2 — Cross-Domain & Cross-Model Transfer with Calibration**: leave-one-dataset-out and pairwise domain transfer (raw vs recalibrated), PopQA popularity stratification, and cross-family depth-aligned comparison.
- **D3 — Label Noise & Weak Supervision**: robustness to 0/10/20/30% training label noise, comparing gold labels, EM-only labels, and semantic-entropy weak supervision, anchored by a blind human audit.

## Local Setup (Windows PowerShell, Python 3.11)
```powershell
$env:PYTHONUTF8 = '1'
$env:UV_LINK_MODE = 'copy'
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe --link-mode=copy torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv\Scripts\python.exe --link-mode=copy -r requirements.txt
.venv\Scripts\pytest.exe
```

## Notes
- Local machine has no T4-class GPU; heavy generation and activation extraction run on free Colab/Kaggle T4 GPUs via `notebooks/stageA_colab.ipynb` (Phase 6) and `notebooks/stageB_colab.ipynb` (Phase 8).
- Smoke-test outputs live strictly under `results_smoke/` (gitignored) and are stamped `"SMOKE - NOT RESULTS"`.
- Full Colab/Kaggle and reproduction commands will be completed in Phases 6 and 9.
