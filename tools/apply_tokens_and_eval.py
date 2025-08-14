from __future__ import annotations

import argparse
from pathlib import Path

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset
except Exception:
    torch = None

from braille_quant.runtime.load_tokens import apply_braille_tokens_to_model


def ppl_on_dataset(model, tok, dataset: str, subset: str, split: str, device: str, max_samples: int, max_length: int) -> float:
    import math
    ds = load_dataset(dataset, subset, split=split)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    nll = 0.0
    ntok = 0
    with torch.no_grad():
        for x in ds["text"]:
            enc = tok(x, return_tensors="pt", truncation=True, max_length=max_length)
            input_ids = enc["input_ids"].to(device)
            labels = input_ids.clone()
            out = model(input_ids=input_ids, labels=labels)
            nll += float(out.loss) * labels.numel()
            ntok += int(labels.numel())
    return math.exp(nll / max(1, ntok))


def main():
    ap = argparse.ArgumentParser(description="Apply Braille tokens to an HF model and evaluate perplexity")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokens-dir", required=True)
    ap.add_argument("--device", default="cuda" if (torch and torch.cuda.is_available()) else "cpu")
    ap.add_argument("--dataset", default="wikitext")
    ap.add_argument("--subset", default="wikitext-2-raw-v1")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--max-samples", type=int, default=512)
    ap.add_argument("--max-length", type=int, default=1024)
    args = ap.parse_args()

    if torch is None:
        raise SystemExit("Please install torch, transformers, datasets")

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.to(args.device)
    model.eval()

    status = apply_braille_tokens_to_model(model, args.tokens_dir)
    applied = sum(1 for s in status.values() if s == "applied")
    print(f"Applied tokens to {applied} layers; total modules visited: {len(status)}")

    ppl = ppl_on_dataset(model, tok, args.dataset, args.subset, args.split, args.device, args.max_samples, args.max_length)
    print(f"Quantized PPL: {ppl:.4f}")


if __name__ == "__main__":
    main()
