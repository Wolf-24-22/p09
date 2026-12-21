"""Tests for data.prompts."""

from __future__ import annotations

from data.prompts import PROMPT_TEMPLATE_VERSION, format_qa_prompt, prompt_template_fingerprint


def test_format_qa_prompt_plain_and_fingerprint() -> None:
    p = format_qa_prompt("  What is the capital of France?  ")
    assert "What is the capital of France?" in p
    assert p.endswith("Answer:")
    assert PROMPT_TEMPLATE_VERSION == "v1"
    fp1 = prompt_template_fingerprint()
    fp2 = prompt_template_fingerprint()
    assert fp1 == fp2 and len(fp1) == 16


def test_format_qa_prompt_chat_template_used_when_available() -> None:
    class FakeTokenizer:
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            assert tokenize is False and add_generation_prompt is True
            return f"SYS:{messages[0]['content']}|USER:{messages[1]['content']}|BOT:"

    out = format_qa_prompt("Who wrote Hamlet?", tokenizer=FakeTokenizer(), use_chat_template=True)
    assert out.startswith("SYS:") and "Who wrote Hamlet?" in out and out.endswith("|BOT:")
