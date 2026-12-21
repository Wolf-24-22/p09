# Labeling Rule

> Stub created in Phase 0; full formal specification finalized in Phase 2 alongside `data/labels.py`.

## Core Principle
Each example's label reflects whether the **model's own greedy answer** is factually correct (`is_correct = 1`, `is_wrong = 0`) or wrong/hallucinated (`is_correct = 0`, `is_wrong = 1`). The probe target is `y = is_wrong` (`1` = wrong/hallucinated, `0` = correct).

**Hard rule:** Gold answers are used ONLY to compute training/evaluation labels and are NEVER passed as model or probe features.

## Sections to Finalize in Phase 2
- Text normalization rules
- Short-answer extraction from raw greedy generations
- Exact match + alias + whole-word-boundary containment rules
- Optional Groq LLM-judge fallback policy (cached, JSONL logged, \$2.00 hard cap)
- Blind 100-row human audit instructions for two annotators
