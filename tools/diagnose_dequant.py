from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np

try:
    import torch
    from transformers import AutoModelForCausalLM
except Exception:
    torch = None
    AutoModelForCausalLM = None

from braille_quant.runtime.load_tokens import _reconstruct_weight


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.astype(np.float64).ravel()
    b_flat = b.astype(np.float64).ravel()
    na = np.linalg.norm(a_flat) + 1e-12
    nb = np.linalg.norm(b_flat) + 1e-12
    return float(np.dot(a_flat, b_flat) / (na * nb))


def mse(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float64) - b.astype(np.float64)
    return float(np.mean(diff * diff))


def diagnose(model_id: str, tokens_dir: str, limit: int | None = None) -> List[Tuple[str, float, float]]:
    if torch is None or AutoModelForCausalLM is None:
        raise SystemExit("Please install torch and transformers")
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32, device_map=None)
    model.eval()

    import json
    tdir = Path(tokens_dir)
    manifest = json.loads((tdir / "manifest.json").read_text())
    entries = manifest.get("layers", [])
    results: List[Tuple[str, float, float]] = []

    for i, entry in enumerate(entries):
        if limit is not None and i >= limit:
            break
        name = entry["name"]
        files = entry["files"]
        signs = tdir / files["signs"]
        alpha = tdir / files["alpha"]
        meta = tdir / files["meta"]
        W_deq = _reconstruct_weight(signs, alpha, meta)  # (out,in)
        # Resolve module.param for original
        mod_name = name[:-7] if name.endswith('.weight') else name
        mod = dict(model.named_modules()).get(mod_name, None)
        if mod is None or not hasattr(mod, 'weight'):
            print(f"[skip] cannot find module for {name}")
            continue
        W_fp = mod.weight.detach().to('cpu').float().numpy()
        c = cosine_similarity(W_fp, W_deq)
        e = mse(W_fp, W_deq)
        results.append((name, c, e))
        print(f"[diag] {name}: cosine={c:.6f} mse={e:.6e} shape={W_fp.shape}")

    # Sort by cosine ascending (worst first)
    results.sort(key=lambda x: x[1])
    return results


def main():
    ap = argparse.ArgumentParser(description="Diagnose FP vs dequant differences per layer")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens-dir", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    res = diagnose(args.model, args.tokens_dir, args.limit)
    if not res:
        print("No results")
        return
    worst = res[:10]
    print("\nWorst layers (by cosine asc):")
    for name, c, e in worst:
        print(f"  {name}: cosine={c:.6f} mse={e:.6e}")


if __name__ == "__main__":
    main()
