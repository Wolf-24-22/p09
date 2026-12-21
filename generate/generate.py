"""Model loading, TinyTokenizer for offline CPU tests, greedy tracing, and sampling."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel


def _build_tiny_vocab() -> list[str]:
    """Build a deterministic 128-token English word-level vocabulary for CPU smoke tests."""
    base_tokens = [
        "<pad>", "<bos>", "<eos>", "<unk>",
        "Question", "Answer", "True", "False", "Yes", "No", "Confidence",
        "What", "Who", "Where", "When", "Which", "How", "is", "are", "was",
        "the", "a", "an", "of", "in", "on", "to", "for", "by", "and",
        "capital", "country", "city", "occupation", "element", "symbol", "planet",
        "chemical", "atomic", "number", "gas", "liquid", "solid", "unit", "force",
        "water", "oxygen", "carbon", "gold", "silver", "iron", "hydrogen", "helium",
        "paris", "france", "london", "england", "tokyo", "japan", "berlin", "germany",
        "rome", "italy", "madrid", "spain", "cairo", "egypt", "delhi", "india",
        "earth", "mars", "venus", "jupiter", "saturn", "sun", "moon", "newton",
        "einstein", "curie", "darwin", "galileo", "tesla", "author", "poet", "painter",
        "scientist", "actor", "singer", "politician", "doctor", "teacher", "pilot", "chef",
        "river", "mountain", "ocean", "desert", "forest", "cell", "atom", "energy",
        "light", "heat", "sound", "mass", "speed", "time", "acid", "base",
        "?", ":", ".", ",", "%", "-",
    ]
    # Pad deterministically with integer tokens up to exactly 128 tokens.
    idx = 0
    while len(base_tokens) < 128:
        tok = str(idx)
        if tok not in base_tokens:
            base_tokens.append(tok)
        idx += 1
    return base_tokens[:128]


class TinyTokenizer:
    """Minimal offline word-level tokenizer paired with the tiny random GPT-2 model."""

    def __init__(self) -> None:
        self.tokens: list[str] = _build_tiny_vocab()
        self.token_to_id: dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        self._lower_to_id: dict[str, int] = {t.lower(): i for i, t in enumerate(self.tokens)}
        self.pad_token_id: int = 0
        self.bos_token_id: int = 1
        self.eos_token_id: int = 2
        self.unk_token_id: int = 3
        self.pad_token: str = "<pad>"
        self.bos_token: str = "<bos>"
        self.eos_token: str = "<eos>"
        self.unk_token: str = "<unk>"
        self.vocab_size: int = len(self.tokens)

    def _split_text(self, text: str) -> list[str]:
        return re.findall(r"[A-Za-z0-9]+|[?:.,%\-]|<[^>]+>", text)

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """Encode text to token IDs using exact then case-insensitive lookup."""
        ids: list[int] = [self.bos_token_id] if add_special_tokens else []
        for piece in self._split_text(text):
            if piece in self.token_to_id:
                ids.append(self.token_to_id[piece])
            else:
                ids.append(self._lower_to_id.get(piece.lower(), self.unk_token_id))
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs back to readable text."""
        special = {self.pad_token_id, self.bos_token_id, self.eos_token_id}
        pieces: list[str] = []
        for tid in ids:
            if skip_special_tokens and tid in special:
                continue
            pieces.append(self.tokens[tid] if 0 <= tid < len(self.tokens) else self.unk_token)
        text = " ".join(pieces)
        text = re.sub(r"\s+([?:.,%])", r"\1", text)
        return text.strip()

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        """Convert token IDs to individual token strings."""
        return [self.tokens[tid] if 0 <= tid < len(self.tokens) else self.unk_token for tid in ids]

    def __call__(
        self,
        text: str,
        return_tensors: str | None = None,
        add_special_tokens: bool = True,
    ) -> dict[str, Any]:
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if return_tensors == "pt":
            t = torch.tensor([ids], dtype=torch.long)
            return {"input_ids": t, "attention_mask": torch.ones_like(t)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def get_vocab(self) -> dict[str, int]:
        return dict(self.token_to_id)


@dataclass
class GenerationTrace:
    """Single greedy generation together with per-token uncertainty statistics."""

    prompt_ids: list[int]
    answer_ids: list[int]
    answer_text: str
    token_strings: list[str]
    token_logprobs: list[float]
    token_entropies: list[float]
    stop_reason: str = "max_new_tokens"


@dataclass
class SampledAnswer:
    """One sampled completion and its token log-probabilities (for semantic entropy)."""

    answer_ids: list[int]
    answer_text: str
    token_logprobs: list[float] = field(default_factory=list)

    @property
    def sum_logprob(self) -> float:
        return float(sum(self.token_logprobs))

    @property
    def mean_logprob(self) -> float:
        return float(np.mean(self.token_logprobs)) if self.token_logprobs else 0.0


def resolve_layers(num_layers: int, spec: str = "every_4th_plus_last") -> list[int]:
    """Resolve 0-indexed transformer block indices to capture.

    Layer-choice rule (for viva):
    - ``hidden_states`` returned by HF causal LMs has length ``num_layers + 1``,
      where index 0 is the token embedding output and index ``l + 1`` is the
      residual stream after transformer block ``l``.
    - Default ``every_4th_plus_last`` samples ``{0, 4, 8, ...} U {num_layers - 1}``
      so early, middle, and final residual layers are covered without storing
      every layer on disk.
    """
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    if spec == "every_4th_plus_last":
        selected = set(range(0, num_layers, 4))
        selected.add(num_layers - 1)
        return sorted(selected)
    if spec == "all":
        return list(range(num_layers))
    if spec == "last":
        return [num_layers - 1]
    if spec.startswith("explicit:"):
        raw = [int(x.strip()) for x in spec.split(":", 1)[1].split(",") if x.strip()]
        invalid = [x for x in raw if x < 0 or x >= num_layers]
        if invalid:
            raise ValueError(f"Explicit layer indices out of range [0, {num_layers - 1}]: {invalid}")
        return sorted(set(raw))
    raise ValueError(f"Unknown layers_spec: {spec!r}")


def get_num_hidden_layers(model: Any) -> int:
    """Read the number of transformer blocks across GPT-2, Qwen2, Llama, and Phi3 configs."""
    cfg = model.config
    for attr in ("num_hidden_layers", "n_layer"):
        val = getattr(cfg, attr, None)
        if val is not None:
            return int(val)
    raise ValueError(f"Could not determine num_hidden_layers for config type {type(cfg).__name__}")


def _resolve_device(
    device: str | torch.device | None,
    model: Any | None = None,
) -> torch.device:
    if device is not None:
        return torch.device(device)
    if model is not None:
        try:
            return next(model.parameters()).device
        except (StopIteration, AttributeError):
            pass
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model_and_tokenizer(
    model_cfg: dict[str, Any],
    device: str | torch.device | None = None,
    seed: int = 42,
) -> tuple[Any, Any]:
    """Load either the offline tiny random GPT-2 model or a Hugging Face causal LM.

    Raises a clear ``RuntimeError`` tagged ``[H1]`` if a HF model is gated or
    requires authentication/license acceptance.
    """
    model_id = str(model_cfg["model_id"])
    target_device = _resolve_device(device)

    if model_id == "tiny_random":
        torch.manual_seed(seed)
        cfg = GPT2Config(
            vocab_size=int(model_cfg.get("vocab_size", 128)),
            n_positions=int(model_cfg.get("n_positions", 256)),
            n_embd=int(model_cfg.get("hidden_size", 32)),
            n_layer=int(model_cfg.get("num_layers", 4)),
            n_head=int(model_cfg.get("n_head", 4)),
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        model = GPT2LMHeadModel(cfg)
        model.to(target_device)
        model.eval()
        return model, TinyTokenizer()

    load_in_4bit = bool(model_cfg.get("load_in_4bit", False))
    dtype_str = str(model_cfg.get("dtype", "float16"))
    torch_dtype = torch.float16 if (target_device.type == "cuda" and dtype_str == "float16") else torch.float32
    if target_device.type == "cuda" and dtype_str == "bfloat16":
        torch_dtype = torch.bfloat16

    kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    used_device_map = False
    if load_in_4bit:
        if target_device.type != "cuda":
            raise RuntimeError("4-bit bitsandbytes loading requires a CUDA GPU.")
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:
            raise RuntimeError("bitsandbytes is required for 4-bit loading (see requirements-gpu.txt).") from exc
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = "auto"
        used_device_map = True
    else:
        kwargs["dtype"] = torch_dtype
        if target_device.type == "cuda":
            # Stream weights directly into GPU VRAM so Colab's 12.7 GB System RAM does not OOM.
            kwargs["device_map"] = {"": target_device}
            used_device_map = True

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        except TypeError:
            # Older transformers versions expect `torch_dtype` instead of `dtype`.
            if "dtype" in kwargs:
                kwargs["torch_dtype"] = kwargs.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except Exception as exc:
        msg = str(exc).lower()
        if any(k in msg for k in ("gated", "401", "403", "unauthorized", "license", "hf_token")):
            raise RuntimeError(
                f"[H1] Model '{model_id}' requires HF authentication or license acceptance: {exc}"
            ) from exc
        raise

    if not used_device_map:
        model.to(target_device)
    model.eval()
    return model, tokenizer


def _token_strings_from_ids(tokenizer: Any, ids: list[int]) -> list[str]:
    if hasattr(tokenizer, "convert_ids_to_tokens"):
        return [str(t) for t in tokenizer.convert_ids_to_tokens(ids)]
    return [tokenizer.decode([tid], skip_special_tokens=False) for tid in ids]


def _forward_step(
    model: Any,
    input_ids: torch.Tensor,
    past_key_values: Any | None,
    use_kv_cache: bool,
) -> tuple[torch.Tensor, Any | None, bool]:
    """Run one causal LM step, preferring KV-cache with safe fallback for mock models."""
    if use_kv_cache:
        try:
            if past_key_values is None:
                out = model(input_ids=input_ids, use_cache=True)
            else:
                out = model(input_ids=input_ids[:, -1:], past_key_values=past_key_values, use_cache=True)
            next_past = getattr(out, "past_key_values", None)
            return out.logits[0, -1, :].float(), next_past, next_past is not None
        except TypeError:
            pass
    out = model(input_ids=input_ids)
    return out.logits[0, -1, :].float(), None, False


def generate_greedy_with_trace(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 24,
    stop_strings: list[str] | None = None,
    device: str | torch.device | None = None,
) -> GenerationTrace:
    """Run deterministic greedy decoding and collect per-token log-prob & entropy."""
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be >= 1")
    target_device = _resolve_device(device, model=model)
    prompt_ids: list[int] = list(tokenizer.encode(prompt, add_special_tokens=True))
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=target_device)
    eos_id = getattr(tokenizer, "eos_token_id", None)

    answer_ids: list[int] = []
    token_logprobs: list[float] = []
    token_entropies: list[float] = []
    stop_reason = "max_new_tokens"
    past_key_values: Any | None = None
    use_kv_cache = True

    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            logits, past_key_values, use_kv_cache = _forward_step(
                model, input_ids, past_key_values, use_kv_cache
            )
            log_probs = F.log_softmax(logits, dim=-1)
            probs = torch.exp(log_probs)
            entropy = float(-(probs * log_probs).sum().item())
            if not math.isfinite(entropy) or entropy < 0.0:
                entropy = max(0.0, 0.0 if not math.isfinite(entropy) else entropy)

            next_id = int(torch.argmax(log_probs).item())
            next_lp = float(log_probs[next_id].item())

            answer_ids.append(next_id)
            token_logprobs.append(min(0.0, next_lp))
            token_entropies.append(entropy)

            if eos_id is not None and next_id == eos_id:
                stop_reason = "eos"
                break

            next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=target_device)
            input_ids = torch.cat([input_ids, next_tensor], dim=1)

            if stop_strings:
                decoded = tokenizer.decode(answer_ids, skip_special_tokens=True)
                if any(s in decoded for s in stop_strings):
                    stop_reason = "stop_string"
                    break

    answer_text = tokenizer.decode(answer_ids, skip_special_tokens=True)
    if stop_strings:
        for s in stop_strings:
            if s in answer_text:
                answer_text = answer_text.split(s, 1)[0].strip()

    return GenerationTrace(
        prompt_ids=prompt_ids,
        answer_ids=answer_ids,
        answer_text=answer_text,
        token_strings=_token_strings_from_ids(tokenizer, answer_ids),
        token_logprobs=token_logprobs,
        token_entropies=token_entropies,
        stop_reason=stop_reason,
    )


def _apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove_mask = cumulative_probs > top_p
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False
    indices_to_remove = sorted_indices[remove_mask]
    filtered = logits.clone()
    filtered[indices_to_remove] = float("-inf")
    return filtered


def generate_sampled_answers(
    model: Any,
    tokenizer: Any,
    prompt: str,
    k: int = 8,
    max_new_tokens: int = 24,
    temperature: float = 0.7,
    top_p: float = 0.9,
    seed: int = 42,
    stop_strings: list[str] | None = None,
    device: str | torch.device | None = None,
) -> list[SampledAnswer]:
    """Sample ``k`` stochastic completions deterministically with token log-probs."""
    if k <= 0:
        raise ValueError("k must be >= 1")
    target_device = _resolve_device(device, model=model)
    prompt_ids: list[int] = list(tokenizer.encode(prompt, add_special_tokens=True))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    gen = torch.Generator(device=target_device)
    gen.manual_seed(seed)

    samples: list[SampledAnswer] = []
    model.eval()
    with torch.no_grad():
        for _ in range(k):
            input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=target_device)
            ans_ids: list[int] = []
            ans_lps: list[float] = []
            past_key_values: Any | None = None
            use_kv_cache = True
            for _ in range(max_new_tokens):
                raw_logits, past_key_values, use_kv_cache = _forward_step(
                    model, input_ids, past_key_values, use_kv_cache
                )
                raw_log_probs = F.log_softmax(raw_logits, dim=-1)
                scaled = raw_logits / max(temperature, 1e-5)
                filtered = _apply_top_p(scaled, top_p)
                probs = F.softmax(filtered, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
                ans_ids.append(next_id)
                ans_lps.append(min(0.0, float(raw_log_probs[next_id].item())))
                if eos_id is not None and next_id == eos_id:
                    break
                next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=target_device)
                input_ids = torch.cat([input_ids, next_tensor], dim=1)
                if stop_strings:
                    decoded = tokenizer.decode(ans_ids, skip_special_tokens=True)
                    if any(s in decoded for s in stop_strings):
                        break
            text = tokenizer.decode(ans_ids, skip_special_tokens=True)
            if stop_strings:
                for s in stop_strings:
                    if s in text:
                        text = text.split(s, 1)[0].strip()
            samples.append(SampledAnswer(answer_ids=ans_ids, answer_text=text, token_logprobs=ans_lps))
    return samples
