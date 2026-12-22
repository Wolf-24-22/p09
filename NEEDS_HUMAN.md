# NEEDS HUMAN — Trigger H2: GPU Stage B (One-Shot Held-Out TEST)

> [!IMPORTANT]
> **Phase 7 is COMPLETE and FROZEN.**
> - Freeze commit: `7f61561dbb6f7cfbdc8b6de527c75a5d965657a2`
> - Frozen `PROTOCOL_HASH` (SHA-256 of `docs/PROTOCOL.md`):
>   `8603f5181b73b50b9009c8931bfd1e83f0ca279dd358f16ee4ee8e222ee69dfe`
> - Blind human audit verified (`results/dev/audit_summary.json`):
>   - Inter-annotator Cohen's kappa: **`0.9185`**
>   - Human-vs-auto EM Cohen's kappa: **`0.8254`**
>   - Empirical label noise rate: **`0.0833`** (`8` EM false negatives, `0` EM false positives)

## What Is Needed
Run the **one-shot held-out TEST evaluation** (`717` locked test questions) using `notebooks/stageB_colab.ipynb` on Colab Pro **L4 GPU** (or T4 GPU).
Because Stage B extracts **only the single frozen layer** per model (`L24` for Qwen2.5-3B, `L12` for Falcon3-3B) and reuses Stage A `data_jsonl/` + saved probes, it is **much faster** than Stage A (~20–30 minutes total on L4).

## Exact Steps
1. **Push the latest commit** (includes `notebooks/stageB_colab.ipynb` and updated `eval/run_test.py`):
   ```powershell
   git push origin main
   ```
2. **Open `notebooks/stageB_colab.ipynb` in Colab Pro** (same Google account that holds `MyDrive/p09_hidden_probes_stageA/`):
   `https://colab.research.google.com/github/Wolf-24-22/p09/blob/main/notebooks/stageB_colab.ipynb`
3. Select **Runtime → Change runtime type → `L4 GPU` (High-RAM ON) → Save**, then click **Runtime → Run all** (allow Google Drive mount in Cell 1).
   - Confirm Cell 2 prints the exact frozen `PROTOCOL_HASH`: `8603f5181b73...`
   - Do **NOT** change any setting or re-run TEST after Cell 7 finishes.
4. Once Cell 7 prints `DONE! Packaged .../stageB_bundle.tar.gz`, immediately click **Runtime → Disconnect and delete runtime** to stop burning compute units.
5. **Download `stageB_bundle.tar.gz`** from Google Drive (`MyDrive/p09_hidden_probes_stageB/`) and place it at:
   ```
   C:\Users\likith bharadwaj\OneDrive\Desktop\p09\results\stageB_incoming\stageB_bundle.tar.gz
   ```
6. **Verify & ingest locally (ONE-SHOT):**
   ```powershell
   New-Item -ItemType Directory -Force results\stageB_incoming | Out-Null
   # Copy stageB_bundle.tar.gz into results\stageB_incoming\

   $env:PYTHONUTF8 = '1'
   .venv\Scripts\python.exe -m eval.run_test `
     --ingest-stageB results\stageB_incoming\stageB_bundle.tar.gz `
     --expected-protocol-hash 8603f5181b73b50b9009c8931bfd1e83f0ca279dd358f16ee4ee8e222ee69dfe `
     --output-dir results\test
   ```
7. Once that prints **`"status": "VERIFIED"`**, message me to resume for **Phase 9 (final executed `analysis.ipynb`, Streamlit demo, complete `README.md`, and `FINAL_STATUS.md`)**.
