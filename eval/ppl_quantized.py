from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset
except Exception:
    torch = None

from braille_quant.runtime.load_tokens import apply_braille_tokens_to_model


def compute_ppl_quantized(model_id: str, tokens_dir: str | Path,
                          split: str = "validation",
                          dataset: str = "wikitext", subset: str = "wikitext-2-raw-v1",
                          device: str = "cuda" if torch and torch.cuda.is_available() else "cpu",
                          max_samples: Optional[int] = 512, max_length: int = 1024) -> float:
    if torch is None:
        raise SystemExit("Please install torch, transformers, datasets.")
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id)
    model.to(device)
    model.eval()

    # Apply Braille tokens (copies reconstructed quantized weights into the model)
    status = apply_braille_tokens_to_model(model, tokens_dir)
    applied = sum(1 for s in status.values() if s == "applied")
    print(f"Applied Braille tokens to {applied} linear layers (total modules: {len(status)})")

    ds = load_dataset(dataset, subset, split=split)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    nll = 0.0
    ntok = 0
    skipped = 0
    with torch.no_grad():
        for x in ds["text"]:
            enc = tok(x, return_tensors="pt", truncation=True, max_length=max_length)
            input_ids = enc["input_ids"].to(device)
            labels = input_ids.clone()
            out = model(input_ids=input_ids, labels=labels)
            loss = out.loss.detach().float()
            if not torch.isfinite(loss):
                skipped += 1
                continue
            n = labels.numel()
            nll += loss.item() * n
            ntok += n
    ppl = math.exp(nll / max(1, ntok)) if ntok > 0 else float("nan")
    if skipped:
        print(f"[warn] skipped {skipped} samples with non-finite loss")
    return ppl


def main():
    ap = argparse.ArgumentParser(description="Compute perplexity for a model with Braille tokens applied")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens-dir", required=True, help="Directory containing manifest.json and layer files")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--dataset", default="wikitext")
    ap.add_argument("--subset", default="wikitext-2-raw-v1")
    ap.add_argument("--device", default="cuda" if torch and torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-samples", type=int, default=512)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--baseline", action="store_true", help="Also report baseline PPL without applying tokens")
    args = ap.parse_args()

    ppl = compute_ppl_quantized(args.model, args.tokens_dir, args.split, args.dataset,
                                args.subset, args.device, args.max_samples, args.max_length)
    print(f"Quantized Perplexity: {ppl:.4f}")
    if args.baseline:
        # Baseline: load fresh model without applying tokens
        from transformers import AutoTokenizer, AutoModelForCausalLM
        tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model).to(args.device).eval()
        from datasets import load_dataset
        import math as _math
        ds = load_dataset(args.dataset, args.subset, split=args.split)
        if args.max_samples is not None:
            ds = ds.select(range(min(args.max_samples, len(ds))))
        nll = 0.0
        ntok = 0
        with torch.no_grad():
            for x in ds["text"]:
                enc = tok(x, return_tensors="pt", truncation=True, max_length=args.max_length)
                input_ids = enc["input_ids"].to(args.device)
                labels = input_ids.clone()
                out = model(input_ids=input_ids, labels=labels)
                loss = out.loss.detach().float()
                if not torch.isfinite(loss):
                    continue
                n = labels.numel()
                nll += loss.item() * n
                ntok += n
        base_ppl = _math.exp(nll / max(1, ntok)) if ntok > 0 else float("nan")
        print(f"Baseline Perplexity: {base_ppl:.4f}")


if __name__ == "__main__":
    main()
