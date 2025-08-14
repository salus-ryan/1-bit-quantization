from __future__ import annotations

import argparse
import json
import time
from typing import Optional, Dict, Any

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
except Exception:
    torch = None

from eval.perplexity import apply_quantization  # reuse same quant wrappers


def measure_throughput(model_id: str,
                        device: str,
                        quant: str,
                        phase: str,
                        prompt_len: int,
                        decode_steps: int,
                        batch: int,
                        results: Optional[str] = None) -> Dict[str, Any]:
    if torch is None:
        raise SystemExit("Please install torch, transformers.")

    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id)
    model.to(device)
    model.eval()

    qmeta = apply_quantization(model, quant)

    # Build dummy input
    prompt_ids = torch.full((batch, prompt_len), tok.eos_token_id, dtype=torch.long, device=device)

    # Warm-up
    with torch.no_grad():
        _ = model.generate(prompt_ids, max_new_tokens=1, do_sample=False)

    torch.cuda.reset_peak_memory_stats(device) if torch and torch.cuda.is_available() and "cuda" in device else None

    t0 = time.perf_counter()
    ntoks = 0
    with torch.no_grad():
        if phase == "prompt":
            # Encode-only pass (logits over prompt)
            out = model(input_ids=prompt_ids)
            ntoks = int(prompt_ids.numel())
        elif phase == "decode":
            # Autoregressive generation for decode_steps
            _ = model.generate(prompt_ids, max_new_tokens=decode_steps, do_sample=False)
            ntoks = int(batch * decode_steps)
        else:
            raise SystemExit(f"Unknown phase: {phase}")
    t1 = time.perf_counter()

    elapsed = t1 - t0
    toks_per_sec = ntoks / max(elapsed, 1e-9)

    peak_mem = None
    if torch.cuda.is_available() and "cuda" in device:
        peak_mem = int(torch.cuda.max_memory_allocated(device))

    payload = {
        "model": model_id,
        "device": device,
        "quant": qmeta,
        "phase": phase,
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "batch": batch,
        "elapsed_sec": elapsed,
        "tokens": ntoks,
        "tokens_per_sec": toks_per_sec,
        "peak_mem_bytes": peak_mem,
    }

    if results is not None:
        with open(results, "w") as f:
            json.dump(payload, f, indent=2)

    return payload


def main():
    ap = argparse.ArgumentParser(description="Model-level throughput benchmark")
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda" if torch and torch.cuda.is_available() else "cpu")
    ap.add_argument("--quant", default="none",
                    choices=["none", "fp32", "fp16", "bf16", "ours", "1bit", "1bit_ours", "onebit", "bitnet", "qest"]) 
    ap.add_argument("--phase", default="prompt", choices=["prompt", "decode"]) 
    ap.add_argument("--prompt-len", type=int, default=2048)
    ap.add_argument("--decode-steps", type=int, default=512)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--results", default=None)
    args = ap.parse_args()

    res = measure_throughput(args.model, args.device, args.quant, args.phase,
                              args.prompt_len, args.decode_steps, args.batch, args.results)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
