"""Tests for baselines.p_true."""

from __future__ import annotations

import torch

from baselines.p_true import score_p_true
from generate.generate import TinyTokenizer


class _FakeOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _FakeModel(torch.nn.Module):
    def __init__(self, true_id: int, false_id: int, bias: float) -> None:
        super().__init__()
        self.true_id = true_id
        self.false_id = false_id
        self.bias = bias
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids: torch.Tensor) -> _FakeOutput:
        logits = torch.full((1, input_ids.shape[1], 128), -20.0)
        logits[0, -1, self.true_id] = self.bias
        logits[0, -1, self.false_id] = 0.0
        return _FakeOutput(logits)


def test_score_p_true_direction() -> None:
    tok = TinyTokenizer()
    tid = tok.encode("True", add_special_tokens=False)[0]
    fid = tok.encode("False", add_special_tokens=False)[0]

    confident_true = _FakeModel(tid, fid, bias=4.0)
    r_true = score_p_true(confident_true, tok, "Capital of France?", "Paris", device="cpu")
    assert r_true.p_true > 0.95 and r_true.score_wrong < 0.05

    confident_false = _FakeModel(tid, fid, bias=-4.0)
    r_false = score_p_true(confident_false, tok, "Capital of France?", "Tokyo", device="cpu")
    assert r_false.p_true < 0.05 and r_false.score_wrong > 0.95
