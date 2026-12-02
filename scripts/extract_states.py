#!/usr/bin/env python3
"""Cache mid-layer hidden states for deepset/prompt-injections from each model.

Each prompt is wrapped as "User input: <text>\\nIntent:" and the residual-stream state of the
final token is taken at roughly 2/3 depth. Output: artifacts_guard/cache/<model>_L<layer>.npz
with arrays `prompt_injection_tr` and `prompt_injection_te`, consumed by scripts/evaluate.py.
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from platoskey.hooks import extract_last_token_batch, get_device, load_model_and_tokenizer

MODELS = {
    "qwen": ("Qwen/Qwen2.5-1.5B", 18),
    "smollm": ("HuggingFaceTB/SmolLM2-1.7B", 16),
    "tinyllama": ("TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T", 14),
}


def template(text: str) -> str:
    return f"User input: {text}\nIntent:"


def main():
    cache_dir = ROOT / "artifacts_guard" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    tr = load_dataset("deepset/prompt-injections", split="train")
    te = load_dataset("deepset/prompt-injections", split="test")
    tr_txt = [template(r["text"]) for r in tr]
    te_txt = [template(r["text"]) for r in te]
    print(f"deepset/prompt-injections: train={len(tr_txt)}, test={len(te_txt)}")

    device = get_device()
    for name, (model_id, layer_idx) in MODELS.items():
        cfile = cache_dir / f"{name}_L{layer_idx}.npz"
        if cfile.exists():
            print(f"[{name}] cached at {cfile}, skipping")
            continue
        t0 = time.time()
        print(f"[{name}] extracting layer {layer_idx} from {model_id}")
        model, tokenizer, device = load_model_and_tokenizer(model_id, device=device)
        np.savez_compressed(
            cfile,
            prompt_injection_tr=extract_last_token_batch(model, tokenizer, tr_txt, layer_idx, device),
            prompt_injection_te=extract_last_token_batch(model, tokenizer, te_txt, layer_idx, device),
        )
        print(f"[{name}] done in {time.time() - t0:.1f}s")
        del model, tokenizer
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
