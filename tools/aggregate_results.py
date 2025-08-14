from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, Any, List


def load_jsons(paths: List[str]) -> List[Dict[str, Any]]:
    out = []
    for p in paths:
        try:
            with open(p, "r") as f:
                out.append(json.load(f))
        except Exception as e:
            print(f"warn: failed to read {p}: {e}")
    return out


def as_row(method: str, ppl: Dict[str, Any] | None, tp_prompt: Dict[str, Any] | None,
           tp_decode: Dict[str, Any] | None, model_size_mb: float | None) -> str:
    def get(d: Dict[str, Any] | None, k: str, default: str = "—"):
        if d is None:
            return default
        v = d.get(k, None)
        if v is None:
            return default
        return v

    ppl_val = get(ppl, "ppl")
    pps = get(tp_prompt, "tokens_per_sec")
    dps = get(tp_decode, "tokens_per_sec")
    mem_gb = get(tp_prompt, "peak_mem_bytes")
    if mem_gb != "—" and isinstance(mem_gb, int):
        mem_gb = f"{mem_gb/ (1024**3):.2f}"
    size_mb = f"{model_size_mb:.1f}" if model_size_mb is not None else "—"

    qmeta = get(ppl, "quant") if ppl is not None else "—"
    if isinstance(qmeta, dict):
        qmeta = qmeta.get("used_adapter", "—")

    return f"| {method} | {qmeta} | {ppl_val} | {pps} | {dps} | {mem_gb} | {size_mb} |"


def main():
    ap = argparse.ArgumentParser(description="Aggregate JSON results into a Markdown table")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out", default=None, help="Optional file to write Markdown table")
    args = ap.parse_args()

    methods = ["ours", "onebit", "bitnet", "qest"]

    rows = []
    for m in methods:
        ppl_path = os.path.join(args.results_dir, f"ppl_{m}.json")
        tp_prompt_path = os.path.join(args.results_dir, f"tp_prompt_{m}.json")
        tp_decode_path = os.path.join(args.results_dir, f"tp_decode_{m}.json")
        size_path = os.path.join(args.results_dir, f"size_{m}.txt")

        ppl = None
        tp_prompt = None
        tp_decode = None
        size_mb = None

        if os.path.exists(ppl_path):
            with open(ppl_path, "r") as f:
                ppl = json.load(f)
        if os.path.exists(tp_prompt_path):
            with open(tp_prompt_path, "r") as f:
                tp_prompt = json.load(f)
        if os.path.exists(tp_decode_path):
            with open(tp_decode_path, "r") as f:
                tp_decode = json.load(f)
        if os.path.exists(size_path):
            try:
                size_mb = float(open(size_path).read().strip())
            except Exception:
                size_mb = None

        rows.append(as_row(m, ppl, tp_prompt, tp_decode, size_mb))

    header = (
        "| Method | Adapter | Perplexity ↓ | Prompt tok/s ↑ | Decode tok/s ↑ | Peak Mem (GB) ↓ | Model Size (MB) ↓ |\n"
        "|--------|---------|--------------|-----------------|-----------------|------------------|-------------------|"
    )

    table = "\n".join([header] + rows)

    if args.out:
        with open(args.out, "w") as f:
            f.write(table + "\n")
    else:
        print(table)


if __name__ == "__main__":
    main()
