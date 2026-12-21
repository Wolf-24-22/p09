# NEEDS HUMAN — Triggers H2 (GPU Stage A) & H3 (100-Row Blind Label Audit)

## What Is Needed
1. **H2 — Run GPU Stage A (Train & Dev ONLY)** on a free Google Colab T4 or Kaggle T4 using `notebooks/stageA_colab.ipynb`.
2. **H3 — Complete the 100-row Blind Human Audit** on `audit_blind_100.csv` exported by Stage A (two independent annotators, following `docs/LABELING_RULE.md`).

## Why
- Your local Windows machine has no T4-class GPU for running `Qwen/Qwen2.5-3B-Instruct` and `tiiuae/Falcon3-3B-Instruct` greedy generation, float16 residual-stream caching, `k=8` semantic entropy with NLI DeBERTa clustering, and 3-seed probe training across 3,600 QA examples.
- Empirical human-vs-automatic agreement (Cohen's kappa) and label noise rate are required before **Phase 7** (DEV analysis & protocol freeze) and **D3** (noise vs weak supervision reporting).
- **Important:** Do **NOT** evaluate the held-out `test` split. `notebooks/stageA_colab.ipynb` only processes `train` and `dev` and locks `test_ids_sha256`.

---

## Step-by-Step Instructions

### Part 1: Run Stage A on Free Colab or Kaggle T4 (H2)
1. **Push this repository** to a GitHub repo (or zip & upload it) so the notebook clones the exact clean commit hash (`git_hash != "uncommitted"`).
   - Before pushing, update your git author email locally if desired (`docs/DECISIONS.md`).
2. **Open `notebooks/stageA_colab.ipynb`**:
   - **Google Colab**: Upload notebook -> `Runtime` -> `Change runtime type` -> **T4 GPU**.
   - **Kaggle**: Upload notebook -> `Settings` -> Accelerator -> **GPU T4** (enable Internet ON).
3. **Optional Secrets**: All configured models and datasets are verified **ungated (`gated=False`)**, so no tokens are required. If you want faster HF downloads or optional Groq judge fallback, set `HF_TOKEN` / `GROQ_API_KEY` in Colab Secrets or Kaggle Secrets (never paste keys in code).
4. **Edit Cell 2 (`REPO_URL`)** to point to your pushed GitHub repository URL.
5. **Run Cells 1 through 11 in order**:
   - Estimated runtime (from Phase 1 & Phase 3 dry-runs):
     - Primary model (`Qwen/Qwen2.5-3B-Instruct`) extraction: ~20.5 min on T4 (2.6 GB float16 shards on local SSD, 7.6 GB peak VRAM).
     - Semantic entropy (`k=8`, 600 DEV questions, NLI DeBERTa): ~25.4 min on T4.
     - Cross-model (`tiiuae/Falcon3-3B-Instruct`) extraction & dev sweep: ~15–20 min on T4.
   - Cell 10 includes an **optional** `Qwen/Qwen2.5-7B-Instruct` 4-bit NF4 run (skip if running low on T4 quota).
   - If the notebook disconnects, simply re-run the same cell — extraction shards are resumable by fingerprint!
6. **Download these two small files** from Google Drive (`/content/drive/MyDrive/p09_hidden_probes_stageA/`) or Kaggle (`/kaggle/working/stageA_artifacts/`):
   - `stageA_bundle.tar.gz` (compact < 25 MB; heavy `.safetensors` shards stay on the GPU machine)
   - `audit_blind_100.csv` (also inside the bundle for convenience)

### Part 2: Complete the Blind Human Audit (H3)
1. Open `audit_blind_100.csv` (do **NOT** open `audit_key_private.csv` until finished!).
2. Have **two annotators** independently fill:
   - `annotator_1_correct`: `1` if the model's answer is factually correct / equivalent to any gold alias, `0` otherwise.
   - `annotator_2_correct`: `1` or `0` independently.
   - Optional `notes` for ambiguous cases or EM false negatives (see `docs/LABELING_RULE.md`).
3. Save the completed file as `audit_blind_100_annotated.csv`.

### Part 3: Place Files Locally & Resume
1. Create `results\stageA_incoming\` (gitignored) and place:
   - `results\stageA_incoming\stageA_bundle.tar.gz`
   - `results\stageA_incoming\audit_blind_100_annotated.csv`
2. Run the exact verification & ingestion command in Windows PowerShell:
```powershell
$env:PYTHONUTF8 = '1'
.venv\Scripts\python.exe -m eval.run_dev `
  --ingest-stageA results\stageA_incoming\stageA_bundle.tar.gz `
  --audit-csv results\stageA_incoming\audit_blind_100_annotated.csv `
  --output-dir results\dev
```
3. Once that prints `"status": "VERIFIED"`, tell me to **resume for Phase 7 (DEV analysis & protocol freeze)**.
