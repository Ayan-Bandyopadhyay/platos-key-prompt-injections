"""Model loading and residual-stream hidden state extraction."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_transformer_layers(model: torch.nn.Module):
    """Return the list/ModuleList of decoder layers across common HF architectures."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError(f"Unsupported model architecture: {type(model)}")


def load_model_and_tokenizer(
    model_id: str,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
):
    """Load a frozen base causal LM and tokenizer onto MPS/CUDA/CPU."""
    device = device or get_device()
    if dtype is None:
        dtype = torch.float16 if device.type in ("mps", "cuda") else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    return model, tokenizer, device


@torch.no_grad()
def extract_last_token_batch(
    model,
    tokenizer,
    texts: List[str],
    layer_idx: int,
    device: torch.device,
) -> np.ndarray:
    """Residual-stream hidden state of the final token at `layer_idx`, one row per text."""
    layers = get_transformer_layers(model)
    captured = {}

    def _hook(_mod, _inp, output):
        hs = output[0] if isinstance(output, tuple) else output
        captured["hs"] = hs.detach()

    handle = layers[layer_idx].register_forward_hook(_hook)
    vecs = []
    try:
        for txt in texts:
            inputs = tokenizer(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
            model(**inputs)
            vecs.append(captured["hs"][0, -1, :].float().cpu().numpy())
    finally:
        handle.remove()
    return np.stack(vecs, axis=0)
