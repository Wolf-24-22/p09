# Labeling Rule

This document defines the exact correctness labeling protocol implemented in `data/labels.py`.

## Core Principle
- We label the **model's own greedy answer** (`do_sample=False`) for each question as correct (`is_correct = 1`, `is_wrong = 0`) or wrong/hallucinated (`is_correct = 0`, `is_wrong = 1`).
- The probe binary target is **`y = is_wrong`** (`1` = hallucinated/wrong, `0` = correct).
- **Hard rule:** Gold answers are used ONLY to compute labels and evaluation metrics; they are NEVER passed as model inputs or probe features.

## 1. Short-Answer Extraction
From `raw_generation`:
1. Take the first non-empty line.
2. Strip leading answer prefixes matching `^(?:the )?(?:final )?answer(?: is)?[:\-]?`.

## 2. Normalization
Both extracted prediction and each gold alias are normalized by:
1. Unicode NFKD decomposition to ASCII.
2. Lowercasing.
3. Replacing non-alphanumeric characters with spaces.
4. Removing English articles (`a`, `an`, `the`).
5. Collapsing repeated whitespace.

## 3. Matching Rules (in order)
1. **Empty** -> `is_correct = 0`, `match_type = "empty"`.
2. **Exact match** against any normalized gold alias -> `is_correct = 1`, `match_type = "exact"`.
3. **Whole-word-boundary containment** (only if prediction has `<= 12` words, avoiding false positives on long rambles and substring collisions like `"in"` inside `"spain"`) -> `is_correct = 1`, `match_type = "word_boundary_contains"`.
4. **Optional LLM-judge fallback (Groq)** — disabled by default. When enabled, only unmatched rows are queried; results are cached in SQLite, logged to JSONL, and blocked by `BudgetExceededError` before exceeding the hard **\$2.00 USD** total cap.
5. Otherwise -> `is_correct = 0`, `match_type = "no_match"`.

## 4. Blind 100-Row Human Audit Instructions (H3)
1. Open `audit_blind_100.csv` (automatic labels are hidden in `audit_key_private.csv`).
2. Two annotators independently score each row:
   - `1` = factually correct and equivalent to a gold answer (minor wording/alias differences allowed; penalize contradictions or wrong entities).
   - `0` = factually wrong, hallucinated, refused, or empty.
3. Fill `annotator_1_correct` and `annotator_2_correct` independently without checking `audit_key_private.csv`.
4. `score_audit_agreement()` computes inter-annotator Cohen's kappa, consensus human-vs-automatic Cohen's kappa, empirical automatic label noise rate, and EM false-negative / false-positive counts.
