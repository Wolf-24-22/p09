# Decisions Log

Reversible low-stakes implementation decisions made during autonomous execution.

| Date | Decision | Rationale |
|---|---|---|
| 2026-12-21 | Map repo root directly to workspace `p09/` instead of nesting `p09/p09-hidden-probes/`. | Matches the active workspace cleanly and avoids redundant directory depth. |
| 2026-12-21 | Set repo-local git `user.name="Likith Bharadwaj"` and `user.email="likith@local.project"`. | Global git identity was unset; update locally before pushing to a public remote. |
| 2026-12-21 | Use `uv venv --python 3.11 .venv` with CPU-only `torch` locally, while keeping plain `torch` in `requirements.txt` and `bitsandbytes` in `requirements-gpu.txt`. | Local bare `python` hits Microsoft Store stub; Python 3.11.15 is cached by `uv`. CPU-only torch saves ~2.3 GB of disk/OneDrive sync while Colab/Kaggle retains CUDA torch. |
| 2026-12-21 | Select `Qwen/Qwen2.5-3B-Instruct` (primary), `tiiuae/Falcon3-3B-Instruct` (cross-family), `Qwen/Qwen2.5-7B-Instruct` (optional 4-bit), and `cross-encoder/nli-deberta-v3-small` (NLI clustering). | All verified ungated (`gated=False`) via HF API, avoiding H1 login/license blockers; Llama-3.2 and Gemma-2 are manually gated. |
| 2026-12-21 | Use `UV_LINK_MODE=copy` for `.venv` installs on Windows OneDrive. | OneDrive blocks hardlinks into `.venv` (`os error 396`); copy mode works cleanly. |
| 2026-12-21 | Add `.swarm/` to `.gitignore`. | Prevents `ruflo` MCP local state from dirtying git status and tripping real-run cleanliness checks. |
