# Design Notes (Viva Reference)

## 1. Causal Feature Rule (Preventing Future-Token Leakage)
For a causal decoder-only LM with prompt tokens `0..P-1` and generated answer tokens `P..P+T-1`:
- **`pre_gen`** (`streaming_valid = True`): residual stream at last prompt token `P - 1`. Uses only prompt tokens; available before emitting answer token `0`.
- **`token_raw`** (`streaming_valid = True`): residual stream at position `P + t`. Because causal self-attention masks future keys/values, this vector depends only on prompt + answer tokens `<= t`.
- **`token_causal_mean`** (`streaming_valid = True`): running mean of residual streams over answer tokens `0..t`.
- **`token_delta_pregen`** (`streaming_valid = True`): `h_{P+t} - h_{P-1}` (shift from pre-generation belief state).
- **`post_hoc_mean`** (`streaming_valid = False`, tagged `post_hoc`): mean over the entire answer `0..T-1`. Excluded from lead-time analysis.
- **`post_hoc_last`** (`streaming_valid = False`, tagged `post_hoc`): final answer token `P + T - 1` (SAPLMA-style end-of-answer baseline). Excluded from early lead-time analysis.

## 2. Layer and Position Choice
- Default layer grid: every 4th transformer block plus the final block (`range(0, L, 4) | {L - 1}`), mapped to `hidden_states[layer_idx + 1]` (since `hidden_states[0]` is token embeddings).
- Because middle-to-late layers vary across model families, layer, feature mode, and L2 regularization `C` are swept and selected strictly on **DEV** only.

## 3. D1 Lead-Time Definition (Trajectory-Level FPR)
- Alarm threshold `tau` is selected on DEV so that the **trajectory-level false-alarm rate** on correct answers is at most `target_fpr` (default `5%`): `P(max_t s_t >= tau | correct) <= 0.05`.
- On wrong answers where the probe fires (`t* = first t with s_t >= tau`):
  - **Fraction of answer length**: `(t* + 1) / T` (smaller = earlier warning).
  - **Tokens remaining**: `T - 1 - t*` (larger = more lead time before answer finishes).
  - **Before answer span**: whether `t*` precedes the first token of the normalized gold/answer content span (excluding filler prefixes such as `"The answer is"`).
  - Pre-generation probe firing is recorded as `t* = -1` (before token 0).

## 4. Entity-Grouped Split Protocol (Preventing Memorization Leakage)
- Near-duplicate questions across all datasets are deduplicated using normalized exact match and word-trigram Jaccard similarity (`>= 0.85`).
- All remaining examples are grouped globally by normalized `subject_entity` so no entity appears in more than one split (`train`, `dev`, `test`), both within a single dataset and across datasets.
- `assert_no_leakage()` verifies disjoint `question_id`, normalized `question`, normalized `subject_entity`, and cross-split near-duplicates.
