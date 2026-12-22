"""Unit and AppTest checks for the Phase 9 Streamlit demo and analysis notebook."""

from __future__ import annotations

from pathlib import Path

import nbformat
from streamlit.testing.v1 import AppTest

from demo.helpers import (
    format_token_markdown,
    load_offline_examples,
    load_offline_metadata,
    load_tiny_cpu_model,
    risk_level,
    run_tiny_streaming_demo,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_offline_metadata_and_examples_load():
    meta = load_offline_metadata()
    assert meta["frozen_layer_idx"] == 24
    assert abs(meta["frozen_primary_threshold"] - 0.897434) < 1e-4
    examples = load_offline_examples(max_per_category=4)
    assert len(examples) >= 4
    assert all("question" in e and "logreg_cal" in e and "token_strings" in e for e in examples)


def test_risk_level_and_markdown_have_text_labels():
    label, color = risk_level(0.95, 0.90)
    assert label == "ALARM" and color == "red"
    md = format_token_markdown(["Paris", "$5"], [0.1, 0.95], threshold=0.90)
    assert "Low" in md and "ALARM" in md
    assert "unsafe_allow_html" not in md
    assert "<span" not in md


def test_tiny_streaming_demo_causality_and_shapes():
    model, tok, w, b = load_tiny_cpu_model(seed=42)
    res = run_tiny_streaming_demo(
        question="What is the capital of France?",
        model=model,
        tokenizer=tok,
        probe_weights=w,
        probe_bias=b,
        max_new_tokens=6,
    )
    assert len(res["tokens"]) == 6
    assert len(res["probe_scores"]) == 6
    assert len(res["neg_logprob_scores"]) == 6
    assert all(0.0 <= s <= 1.0 for s in res["probe_scores"])


def test_streamlit_apptest_offline_and_live_modes():
    app_path = str(REPO_ROOT / "demo" / "app.py")
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception, f"Offline mode exception: {at.exception}"
    assert len(at.metric) >= 4

    # Switch segmented control to live tiny CPU mode
    seg = at.segmented_control[0]
    seg.set_value("Live CPU inference (tiny model)").run()
    assert not at.exception, f"Live CPU mode exception: {at.exception}"
    assert len(at.dataframe) >= 1


def test_analysis_notebook_executed_cleanly():
    nb_path = REPO_ROOT / "notebooks" / "analysis.ipynb"
    assert nb_path.exists()
    nb = nbformat.read(nb_path, as_version=4)
    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 8
    for c in code_cells:
        assert c.get("outputs"), "Every code cell in analysis.ipynb must have saved outputs"
        errors = [o for o in c["outputs"] if o.get("output_type") == "error"]
        assert not errors, f"Notebook error output found: {errors[0]}"
