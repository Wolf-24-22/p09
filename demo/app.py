"""Streamlit interactive demo for token-level epistemic uncertainty probes.

Supports two modes:
1. Offline real examples (Qwen2.5-3B-Instruct): loads real precomputed DEV
   records and calibrated question-level probe scores from `results/dev/`,
   paired with real per-token streaming negative log-prob and entropy traces.
2. Live CPU inference (tiny model): runs the offline randomly initialized tiny
   GPT-2 model token by token on CPU to demonstrate the causal streaming-probe
   scoring loop without requiring a GPU or network download.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from demo.helpers import (
    format_token_markdown,
    load_offline_examples,
    load_offline_metadata,
    load_tiny_cpu_model,
    risk_level,
    run_tiny_streaming_demo,
)

MODE_OFFLINE = "Offline real examples (Qwen2.5-3B)"
MODE_LIVE = "Live CPU inference (tiny model)"

st.set_page_config(
    page_title="Hidden-state epistemic uncertainty probe",
    page_icon=":material/analytics:",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def cached_metadata() -> dict:
    return load_offline_metadata()


@st.cache_data(show_spinner=False)
def cached_examples() -> list[dict]:
    return load_offline_examples(max_per_category=8)


@st.cache_resource(show_spinner="Loading offline tiny CPU model...")
def cached_tiny_model():
    return load_tiny_cpu_model(seed=42)


meta = cached_metadata()
examples = cached_examples()

st.title(":material/analytics: Token-level epistemic uncertainty probe")
st.caption(
    "Lightweight residual-stream linear probes vs token-probability confidence. "
    f"Primary frozen model: {meta['model_id']} (layer {meta['frozen_layer_idx']}, "
    f"feature mode `{meta['frozen_feature_mode']}`)."
)

mode = st.segmented_control(
    "Demo mode",
    options=[MODE_OFFLINE, MODE_LIVE],
    default=MODE_OFFLINE,
    selection_mode="single",
)
if mode is None:
    mode = MODE_OFFLINE

if mode == MODE_OFFLINE:
    st.info(
        "Real precomputed examples from `results/dev/` (zero invented numbers). "
        "The linear-probe score shown is the real calibrated question-level prediction "
        "(`logreg_cal`), paired with the real per-token streaming negative log-probability "
        "and entropy traces from `records_qwen25_3b.jsonl`.",
        icon=":material/database:",
        title="Offline verified DEV artifacts",
    )

    cat_labels = {
        "caught_wrong": "Caught wrong (true positive)",
        "correct_low_risk": "Correct and low risk (true negative)",
        "false_alarm": "False alarm on EM-correct answer",
        "missed_wrong": "Missed wrong answer (confident error)",
    }

    with st.container(border=True):
        ctrl_left, ctrl_right = st.columns([2, 1])
        option_labels = [
            f"[{cat_labels[ex['category']]}] {ex['dataset']} — {ex['question']}"
            for ex in examples
        ]
        selected_idx = ctrl_left.selectbox(
            "Choose a real Qwen2.5-3B DEV example",
            options=list(range(len(examples))),
            format_func=lambda i: option_labels[i],
        )
        probe_thr = ctrl_right.slider(
            "Probe alarm threshold (P wrong)",
            min_value=0.05,
            max_value=0.99,
            value=float(round(meta["frozen_primary_threshold"], 4)),
            step=0.01,
            help=(
                "Defaults to the frozen DEV 5%-FPR calibrated threshold "
                f"({meta['frozen_primary_threshold']:.4f})."
            ),
        )

    ex = examples[selected_idx]
    p_wrong = ex["logreg_cal"]
    probe_label, _ = risk_level(p_wrong, probe_thr)
    alarm_fired = p_wrong >= probe_thr

    if alarm_fired:
        st.error(
            f"Calibrated probe P(wrong) = {p_wrong:.4f} >= threshold {probe_thr:.4f} "
            f"(risk level: {probe_label}). "
            f"Automatic EM label: {'Correct' if ex['is_correct'] else 'Wrong'} "
            f"({ex['match_type']}).",
            icon=":material/warning:",
            title="Probe alarm triggered",
        )
    else:
        st.success(
            f"Calibrated probe P(wrong) = {p_wrong:.4f} < threshold {probe_thr:.4f} "
            f"(risk level: {probe_label}). "
            f"Automatic EM label: {'Correct' if ex['is_correct'] else 'Wrong'} "
            f"({ex['match_type']}).",
            icon=":material/check_circle:",
            title="Below probe alarm threshold",
        )

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Calibrated probe P(wrong)", f"{p_wrong:.3f}", f"vs thr {probe_thr:.3f}")
    kpi2.metric("Raw probe P(wrong)", f"{ex['logreg_raw']:.3f}")
    kpi3.metric("Mean token NLL (-logprob)", f"{ex['mean_logprob_score']:.3f}")
    kpi4.metric(
        "Semantic entropy (subset)",
        f"{ex['semantic_entropy']:.3f}" if ex["semantic_entropy"] is not None else "Not sampled",
    )

    left_col, right_col = st.columns(2)
    with left_col:
        with st.container(border=True):
            st.subheader(":material/psychology: Hidden-state probe view")
            st.markdown(f"**Question:** {ex['question']}")
            st.markdown(f"**Model greedy answer:** `{ex['model_answer']}`")
            gold_preview = ", ".join(ex["gold_answers"][:5]) or "(none)"
            st.markdown(f"**Gold answer aliases (never used as features):** {gold_preview}")
            st.markdown(
                f"**Risk badge:** {format_token_markdown([ex['model_answer']], [p_wrong], probe_thr)}"
            )
            st.caption(
                f"Frozen DEV thresholds: question-level = {meta['frozen_primary_threshold']:.4f}, "
                f"streaming lead-time = {meta['frozen_leadtime_threshold']:.4f}. "
                f"H3 blind audit noise rate = {meta['audit_noise_rate']:.4f}."
            )

    with right_col:
        with st.container(border=True):
            st.subheader(":material/show_chart: Token-probability baseline view")
            lp_thr = 1.1338  # DEV 5%-FPR threshold for stream_min_logprob
            st.markdown(
                format_token_markdown(
                    ex["token_strings"],
                    ex["streaming_min_logprob"],
                    threshold=lp_thr,
                )
            )
            st.caption(
                "Each token badge displays running max negative log-probability "
                "(uncertainty proxy) against the DEV 5%-FPR baseline threshold (1.1338)."
            )

    trace_df = pd.DataFrame(
        {
            "token_step": list(range(1, len(ex["token_strings"]) + 1)),
            "token": ex["token_strings"],
            "streaming_max_nll": ex["streaming_min_logprob"],
            "streaming_max_entropy": ex["streaming_max_entropy"],
        }
    )
    st.subheader(":material/timeline: Streaming token-uncertainty trace")
    st.line_chart(
        trace_df,
        x="token_step",
        y=["streaming_max_nll", "streaming_max_entropy"],
        x_label="Generated token position",
        y_label="Uncertainty score (nats)",
        alt=(
            f"Streaming negative log-probability and entropy across "
            f"{len(trace_df)} generated tokens for {ex['question_id']}."
        ),
    )
    st.dataframe(
        trace_df,
        width="stretch",
        hide_index=True,
        alt=(
            f"Per-token streaming uncertainty values for {ex['question_id']} "
            "from results/dev/records_qwen25_3b.jsonl."
        ),
    )

    if meta["test_meta"] is not None:
        tm = meta["test_meta"]
        with st.container(border=True):
            st.subheader(":material/verified: Locked Stage B one-shot TEST summary")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Qwen2.5-3B TEST TPR", f"{tm['test_tpr_at_frozen_dev_threshold']:.4f}")
            c2.metric("Qwen2.5-3B TEST FPR", f"{tm['test_fpr_at_frozen_dev_threshold']:.4f}", "target 0.05")
            c3.metric("Shuffled control AUROC", f"{tm['controls']['shuffled_label']['mean_auroc']:.4f}")
            c4.metric("SE / Probe FLOPs ratio", f"{tm['cost']['se_flops_ratio_vs_probe']:,.0f}x")
else:
    st.warning(
        "This mode runs the offline randomly initialized tiny GPT-2 model on CPU "
        "(`config/models.yaml`: `models.tiny`, 4 layers, hidden size 32) to demonstrate "
        "strictly causal token-by-token hidden-state probing with zero network downloads. "
        "Generated text and scores are uncalibrated demo outputs, not research results.",
        icon=":material/science:",
        title="Uncalibrated tiny CPU demo model",
    )

    model, tokenizer, probe_w, probe_b = cached_tiny_model()
    with st.container(border=True):
        q_col, t_col = st.columns([2, 1])
        question = q_col.text_input(
            "Enter a factual question",
            value="What is the capital of France?",
        )
        stream_thr = t_col.slider(
            "Streaming alarm threshold",
            min_value=0.10,
            max_value=0.99,
            value=0.55,
            step=0.05,
        )
        max_toks = st.slider(
            "Maximum new tokens",
            min_value=4,
            max_value=24,
            value=10,
            step=1,
        )

    run_res = run_tiny_streaming_demo(
        question=question,
        model=model,
        tokenizer=tokenizer,
        probe_weights=probe_w,
        probe_bias=probe_b,
        max_new_tokens=max_toks,
    )

    first_alarm = next(
        (i + 1 for i, s in enumerate(run_res["probe_scores"]) if s >= stream_thr),
        None,
    )
    if first_alarm is not None:
        st.error(
            f"Streaming causal probe crossed threshold {stream_thr:.2f} at generated "
            f"token position {first_alarm} of {len(run_res['tokens'])}.",
            icon=":material/warning:",
            title="Streaming alarm triggered",
        )
    else:
        st.success(
            f"Streaming causal probe stayed below threshold {stream_thr:.2f} across "
            f"all {len(run_res['tokens'])} generated tokens.",
            icon=":material/check_circle:",
            title="No streaming alarm triggered",
        )

    col_p, col_b = st.columns(2)
    with col_p:
        with st.container(border=True):
            st.subheader(":material/psychology: Causal hidden-state probe (token by token)")
            st.markdown(
                format_token_markdown(
                    run_res["tokens"],
                    run_res["probe_scores"],
                    threshold=stream_thr,
                )
            )
            st.caption(
                "Strictly causal: step t uses only the running mean of hidden states "
                "from answer tokens 0..t (future tokens never enter step t)."
            )

    with col_b:
        with st.container(border=True):
            st.subheader(":material/show_chart: Token negative log-probability baseline")
            st.markdown(
                format_token_markdown(
                    run_res["tokens"],
                    run_res["neg_logprob_scores"],
                    threshold=4.5,
                )
            )
            st.caption("Higher negative log-probability (-log p) indicates lower token confidence.")

    live_df = pd.DataFrame(
        {
            "token_step": list(range(1, len(run_res["tokens"]) + 1)),
            "token": run_res["tokens"],
            "causal_probe_score": run_res["probe_scores"],
            "neg_logprob": run_res["neg_logprob_scores"],
            "entropy": run_res["entropies"],
        }
    )
    st.line_chart(
        live_df,
        x="token_step",
        y=["causal_probe_score"],
        x_label="Generated token position",
        y_label="Probe P(wrong) (uncalibrated)",
        alt=(
            f"Token-by-token causal probe score across {len(live_df)} generated tokens "
            "from the offline tiny CPU model."
        ),
    )
    st.dataframe(
        live_df,
        width="stretch",
        hide_index=True,
        alt="Token-by-token causal probe, negative log-probability, and entropy values from the tiny CPU model.",
    )
