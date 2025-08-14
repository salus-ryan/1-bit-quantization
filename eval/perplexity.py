from __future__ import annotations

import argparse
import json
import math
import time
from typing import Optional, Dict, Any
import numpy as np
from pathlib import Path
from braille_quant.io.bit import (
    ConfigV1,
    Kind,
    pack_mu16,
    encode_calib_stats_v1,
    encode_results_v1,
    ctx_hash64,
)

try:
    import torch
    import torch.nn as nn
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from datasets import load_dataset
except Exception:
    torch = None

# Try external adapters first (if present), else use local fallback below.
_EXTERNAL_APPLY = None
try:
    from quant.adapters import apply_quantization as _EXTERNAL_APPLY  # type: ignore
except Exception:
    _EXTERNAL_APPLY = None


def _per_channel_alpha(weight: torch.Tensor, method: str = "mean_abs") -> torch.Tensor:
    # weight: (out, in)
    if method == "mean_abs":
        return weight.abs().mean(dim=1)  # (out,)
    elif method == "l2":
        return torch.sqrt((weight.pow(2).mean(dim=1)).clamp_min(1e-12))
    else:
        return weight.abs().mean(dim=1)


class BinarizeLinear(nn.Module):
    """A simple wrapper that binarizes weights at inference.

    Args:
      base: existing nn.Linear to wrap.
      act_1bit: if True, binarize activations by sign in forward.
      alpha_method: scaling method per output channel.
    """

    def __init__(self, base: nn.Linear, act_1bit: bool = False, alpha_method: str = "mean_abs"):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.bias = base.bias
        self.act_1bit = act_1bit
        self.alpha_method = alpha_method
        # keep original weight as parameter reference
        self.weight = base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        alpha = _per_channel_alpha(w, self.alpha_method).reshape(-1, 1)
        w_bin = alpha * torch.sign(w)
        if self.act_1bit:
            x = torch.sign(x)
        return torch.nn.functional.linear(x, w_bin, self.bias)


def apply_quantization_fallback(model: Any, quant: str) -> Dict[str, Any]:
    """Apply quantization wrappers to a HuggingFace CausalLM model.

    Returns a dict with metadata about the applied quantization.
    """
    meta: Dict[str, Any] = {"quant": quant, "used_adapter": None}
    quant = (quant or "none").lower()

    if quant in ("none", "fp32", "fp16", "bf16"):
        return meta

    # Targeted 1-bit fallback using include/exclude patterns for GPT-like models
    if quant in ("ours", "1bit", "1bit_ours"):
        try:
            from eval.quant_wrappers import wrap_model_for_1bit
            include_pat = getattr(compute_ppl, "_quant_include", None)
            exclude_pat = getattr(compute_ppl, "_quant_exclude", None)
            scale_mode = getattr(compute_ppl, "_quant_scale", "mean_abs")
            clamp_tau = getattr(compute_ppl, "_quant_clamp", 2.5)
            groupsize = getattr(compute_ppl, "_quant_groupsize", 64)
            hybrid_down_proj = getattr(compute_ppl, "_quant_hybrid_down_proj", False)
            keep_ratio = getattr(compute_ppl, "_quant_keep_ratio", 0.25)
            wrap_model_for_1bit(model, include_pat, exclude_pat, scale_mode, clamp_tau, groupsize=groupsize, hybrid_down_proj=hybrid_down_proj, keep_ratio=keep_ratio, verbose=True)
            meta["used_adapter"] = f"1bit_wrapper(include={include_pat or 'default'}, exclude={exclude_pat or 'default'}, scale={scale_mode}, clamp={clamp_tau}, groupsize={groupsize}, hybrid_down_proj={hybrid_down_proj}, keep_ratio={keep_ratio})"
            return meta
        except Exception:
            pass

    # Simple per-channel fallback for other strings (bitnet/qest placeholders)
    act_1bit = False
    alpha_method = "mean_abs" if quant != "bitnet" else "l2"
    meta["used_adapter"] = f"binarize_linear({alpha_method}, weights-only)"
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear):
            parent_name = name.rsplit(".", 1)[0] if "." in name else ""
            parent = model.get_submodule(parent_name) if parent_name else model
            last = name.split(".")[-1]
            setattr(parent, last, BinarizeLinear(module, act_1bit=act_1bit, alpha_method=alpha_method))
    return meta


def apply_quantization(model: Any, quant: str) -> Dict[str, Any]:
    """Dispatch to external adapter if available; otherwise use fallback."""
    if _EXTERNAL_APPLY is not None:
        try:
            return _EXTERNAL_APPLY(model, quant)
        except Exception:
            # Fall back if external adapter fails at runtime
            pass
    return apply_quantization_fallback(model, quant)


def compute_ppl(model_id: str, split: str = "validation", dataset: str = "wikitext",
                subset: str = "wikitext-2-raw-v1",
                device: str = "cuda" if torch and torch.cuda.is_available() else "cpu",
                max_samples: Optional[int] = 2048, max_length: int = 1024,
                quant: str = "none", results: Optional[str] = None,
                beacon_cfg: Optional[Dict[str, Any]] = None) -> float:
    if torch is None:
        raise SystemExit("Please install torch, transformers, datasets.")
    tok = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Configure dtype and device map
    torch_dtype = None
    if hasattr(compute_ppl, "_dtype") and compute_ppl._dtype is not None:
        if compute_ppl._dtype == "fp16":
            torch_dtype = torch.float16
        elif compute_ppl._dtype == "bf16":
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = None

    device_map = getattr(compute_ppl, "_device_map", None)
    kwargs = {
        "low_cpu_mem_usage": True,
        "attn_implementation": "eager",
    }
    if torch_dtype is not None:
        kwargs["torch_dtype"] = torch_dtype
    if device_map and device_map != "none":
        kwargs["device_map"] = device_map
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not device_map or device_map == "none":
        model.to(device)
    model.eval()

    ds = load_dataset(dataset, subset, split=split)
    # Optional: compute baseline cosine on a single example before quantization (requires dataset)
    baseline_logits = None
    baseline_text = None
    if quant.lower() != "none":
        if len(ds) > 0:
            baseline_text = ds[0]["text"]
            enc = tok(baseline_text, return_tensors="pt", truncation=True, max_length=min(128, max_length))
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.no_grad():
                out0 = model(**enc)
                if hasattr(out0, "logits") and out0.logits is not None:
                    baseline_logits = out0.logits[0, -1].detach().float()

    qmeta = apply_quantization(model, quant)
    # If we captured baseline logits, compute cosine similarity after quantization
    logit_cosine = None
    if baseline_logits is not None and baseline_text is not None:
        enc1 = tok(baseline_text, return_tensors="pt", truncation=True, max_length=min(128, max_length))
        enc1 = {k: v.to(device) for k, v in enc1.items()}
        with torch.no_grad():
            out1 = model(**enc1)
            if hasattr(out1, "logits") and out1.logits is not None:
                v = out1.logits[0, -1].detach().float()
                num = torch.dot(v, baseline_logits)
                den = (v.norm() * baseline_logits.norm()).clamp_min(1e-6)
                logit_cosine = (num / den).item()
    # Pre-filter to texts that produce at least 2 tokens to avoid degenerate batches
    def _tok_len_ok(ex: Dict[str, Any]) -> bool:
        ids = tok(
            ex["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
            return_tensors=None,
        )["input_ids"]
        return isinstance(ids, list) and len(ids) >= 2
    try:
        ds = ds.filter(_tok_len_ok)
    except Exception:
        pass
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    # Optional: quick calibration for 1-bit wrappers: input means (bias correction) + SmoothQuant-lite amax
    try:
        if quant.lower() in ("ours", "1bit", "1bit_ours"):
            from eval.quant_wrappers import collect_input_means_for_binarized, collect_input_amax_for_binarized
            # Build calibration batches per flags
            calib_items = []
            calib_bs = 8
            total = int(getattr(compute_ppl, "calib_samples", 1024))
            cmaxlen = int(getattr(compute_ppl, "calib_maxlen", 256))
            beta = float(getattr(compute_ppl, "sq_beta", 0.5))
            calib_batches = max(1, (total + calib_bs - 1) // calib_bs)
            idx = 0
            while idx < min(len(ds), calib_bs * calib_batches):
                texts = ds[idx: idx + calib_bs]["text"]
                enc = tok(
                    texts,
                    return_tensors="pt",
                    truncation=True,
                    max_length=cmaxlen,
                    padding=True,
                )
                batch = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
                calib_items.append(batch)
                idx += calib_bs
            def _calib_loader():
                for b in calib_items:
                    yield b
            collect_input_means_for_binarized(model, _calib_loader(), max_batches=len(calib_items), device=device)
            collect_input_amax_for_binarized(model, _calib_loader(), beta=beta, max_batches=len(calib_items), device=device)
    except Exception:
        pass

    nll = 0.0
    ntok = 0
    t0 = time.perf_counter()
    max_abs_logit = 0.0
    logits_window = []
    beacon_max = 0
    if beacon_cfg:
        beacon_max = int(beacon_cfg.get("max", 0) or 0)
    with torch.no_grad():
        for x in ds["text"]:
            # Tokenize without padding; skip truly empty sequences.
            enc = tok(
                x,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=False,
            )
            if enc["input_ids"].numel() == 0 or enc["input_ids"].shape[-1] == 0:
                continue
            input_ids = enc["input_ids"].to(device)
            labels = input_ids.clone()
            # If padding exists (in case tokenizer inserts it), mask pads from loss.
            if "attention_mask" in enc:
                attn = enc["attention_mask"].to(device)
                labels = labels.masked_fill(attn == 0, -100)
            # Require at least 2 tokens to compute a meaningful loss
            if input_ids.shape[-1] < 2:
                continue
            out = model(input_ids=input_ids, labels=labels)
            # Track max|logit| for diagnostics
            if hasattr(out, "logits") and out.logits is not None:
                m = out.logits.detach().float().abs().amax().item()
                if m > max_abs_logit:
                    max_abs_logit = m
                # Collect last-token logits for beacon if requested
                if beacon_max > 0 and len(logits_window) < beacon_max:
                    v = out.logits[0, -1].detach().float().cpu().numpy().astype(np.float32, copy=False)
                    logits_window.append(v)
            loss = out.loss.detach().float()
            if torch.isnan(loss):
                continue
            # Count only valid tokens (labels != -100) to match loss normalization
            valid = (labels != -100).sum().item() if (labels == -100).any() else labels.numel()
            nll += loss.item() * valid
            ntok += valid
    t1 = time.perf_counter()
    ppl = math.exp(nll / max(1, ntok))
    sds = None
    fp_baseline_samples = int(getattr(compute_ppl, "fp_baseline_samples", 0))
    if fp_baseline_samples > 0 and quant.lower() != "none":
        # Compute a small fp16 baseline PPL for SDS
        base_dtype = torch.float16 if getattr(compute_ppl, "_dtype", "fp32") == "fp16" else torch.float32
        base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=base_dtype).to(device)
        base_model.eval()
        nll_fp = 0.0
        ntok_fp = 0
        cnt = 0
        with torch.no_grad():
            for x in ds["text"]:
                if cnt >= fp_baseline_samples:
                    break
                cnt += 1
                enc = tok(x, return_tensors="pt", truncation=True, max_length=max_length)
                input_ids = enc["input_ids"].to(device)
                attn = enc.get("attention_mask", None)
                if attn is not None:
                    attn = attn.to(device)
                labels = input_ids.clone()
                valid = int(labels.numel() - (attn == 0).sum().item()) if attn is not None else int(labels.numel())
                if valid < 2:
                    continue
                out0 = base_model(input_ids=input_ids, labels=labels)
                nll_fp += out0.loss.detach().float().item() * valid
                ntok_fp += valid
        if ntok_fp > 0:
            ppl_fp = math.exp(nll_fp / ntok_fp)
            sds = 1.0 / (1.0 + max(0.0, (ppl - ppl_fp)) / (ppl_fp + 1e-6))
    # Diagnostics
    print(f"[eval] ntok={ntok}")
    if max_abs_logit > 0:
        print(f"[eval] max|logit|={max_abs_logit:.2f}")
    if logit_cosine is not None:
        print(f"[eval] logit_cosine_vs_fp16={logit_cosine:.4f}")
    if sds is not None:
        print(f"[eval] SDS_health={sds:.4f}")

    # Optional: emit drift beacon over collected logits
    if beacon_cfg and len(logits_window) > 0:
        X = np.stack(logits_window, axis=0)
        N, d = X.shape
        mu = X.mean(axis=0).astype(np.float32)
        xc = X - mu
        Sigma = (xc.T @ xc) / float(N)
        # Reference μ
        ref_mu = None
        if beacon_cfg.get("ref_mu"):
            ref_mu = np.asarray(np.load(beacon_cfg["ref_mu"]), dtype=np.float32).reshape(-1)
        elif beacon_cfg.get("ref_bit"):
            from braille_quant.io.bit import unpack_mu16
            ref_mu = unpack_mu16(Path(beacon_cfg["ref_bit"]).read_bytes()).mu.astype(np.float32)
        # Results
        results_dict: Dict[str, Any] = {"W": int(N), "kind": "logits", "tr_Sigma": float(np.trace(Sigma))}
        if ref_mu is not None and ref_mu.shape[0] == d:
            dmu = mu - ref_mu
            results_dict["norm_dmu"] = float(np.linalg.norm(dmu))
            # cosine
            a = mu.astype(np.float64); b = ref_mu.astype(np.float64)
            den = (np.linalg.norm(a) * np.linalg.norm(b)) or 1.0
            results_dict["cos_mu"] = float(np.dot(a, b) / den)
            # SDS
            std = np.sqrt(np.maximum(np.diag(Sigma).astype(np.float64), 1e-8))
            rms_std = float(np.sqrt(np.mean(std**2))) or 1.0
            mu_norm = float(results_dict["norm_dmu"] / rms_std)
            trS_norm = float(results_dict["tr_Sigma"] / (float(d) + 1e-8))
            w_mu = float(beacon_cfg.get("sds_w_mu", 1.0)); w_tr = float(beacon_cfg.get("sds_w_trS", 0.0))
            results_dict["mu_norm"] = mu_norm
            results_dict["trS_norm"] = trS_norm
            results_dict["SDS"] = float(np.sqrt((w_mu * mu_norm) ** 2 + (w_tr * trS_norm) ** 2))
        # Build blob
        cfg = ConfigV1(space_id=beacon_cfg.get("space_id", "eval"), model_id=model_id, pi_id=beacon_cfg.get("pi_id", "ppl/logits"), dim=d, kind=int(Kind.MU16), delta_q16=int(beacon_cfg.get("delta_q16", 1024)))
        stats_tlv = (int(11), encode_calib_stats_v1(mu, Sigma, float(N), int(time.time()) - 60, int(time.time())))
        results_tlv = (int(10), encode_results_v1(results_dict))
        hkey = bytes.fromhex(beacon_cfg["hmac_key_hex"]) if beacon_cfg.get("hmac_key_hex") else None
        pr = pack_mu16(mu, cfg, flags={"beacon": 1}, include_manifest=True, extra_tlvs=(stats_tlv, results_tlv), hmac_key=hkey)
        out_path = Path(beacon_cfg["out"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(pr.blob)

    if results is not None:
        payload = {
            "model": model_id,
            "dataset": dataset,
            "subset": subset,
            "split": split,
            "max_length": max_length,
            "max_samples": max_samples,
            "device": device,
            "quant": qmeta,
            "ppl": ppl,
            "elapsed_sec": t1 - t0,
            "tokens": ntok,
        }
        with open(results, "w") as f:
            json.dump(payload, f, indent=2)

    return ppl


def main():
    ap = argparse.ArgumentParser(description="Compute perplexity for an HF model")
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--dataset", default="wikitext")
    ap.add_argument("--subset", default="wikitext-2-raw-v1")
    ap.add_argument("--device", default="cuda" if torch and torch.cuda.is_available() else "cpu")
    ap.add_argument("--max-samples", type=int, default=2048)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--quant", default="none", choices=[
        "none", "fp32", "fp16", "bf16", "ours", "1bit", "1bit_ours", "onebit", "bitnet", "qest"
    ])
    ap.add_argument("--quant-include", type=str, default=None, help="Regex of submodules to include for 1-bit wrapping")
    ap.add_argument("--quant-exclude", type=str, default=None, help="Regex of submodules to exclude from 1-bit wrapping")
    ap.add_argument("--quant-scale", type=str, default="mean_abs", choices=["mean_abs", "l2"], help="Scaling mode for 1-bit")
    ap.add_argument("--quant-clamp", type=float, default=1.0, help="Clamp alpha to tau*median to limit outliers; set negative to disable")
    ap.add_argument("--quant-groupsize", type=int, default=64, help="Group size for groupwise alpha across input channels")
    ap.add_argument("--quant-hybrid-down-proj", action="store_true", help="Use hybrid binarization for down_proj")
    ap.add_argument("--quant-keep-ratio", type=float, default=0.25, help="Fraction of down_proj outputs to keep in fp16 when hybrid enabled")
    ap.add_argument("--sq-beta", type=float, default=0.5, help="SmoothQuant-lite beta for input scaling")
    ap.add_argument("--calib-samples", type=int, default=1024, help="Number of samples for calibration")
    ap.add_argument("--calib-maxlen", type=int, default=256, help="Max length for calibration tokenization")
    ap.add_argument("--fp-baseline-samples", type=int, default=0, help="If >0, compute an fp16 baseline PPL on this many samples for SDS metric")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16", "bf16"], help="Model weights dtype")
    ap.add_argument("--device-map", default="none", help="transformers device_map (e.g., none, auto)")
    ap.add_argument("--results", default=None, help="Optional path to write JSON results")
    # Beacon options
    ap.add_argument("--beacon-out", default=None, help="If set, emit a drift beacon over last-token logits to this .bit path")
    ap.add_argument("--beacon-max", type=int, default=256, help="Max number of logits vectors to collect for beacon window")
    ap.add_argument("--beacon-delta-q16", type=int, default=1024)
    ap.add_argument("--beacon-ref-bit", default=None)
    ap.add_argument("--beacon-ref-mu", default=None)
    ap.add_argument("--beacon-sds-w-mu", type=float, default=1.0)
    ap.add_argument("--beacon-sds-w-trS", type=float, default=0.0)
    ap.add_argument("--beacon-hmac-key-hex", default=None)
    args = ap.parse_args()

    # Stash dtype and device_map selections onto the function for use during load
    compute_ppl._dtype = args.dtype
    compute_ppl._device_map = args.device_map
    # Stash quantization wrapper options
    compute_ppl._quant_include = args.quant_include
    compute_ppl._quant_exclude = args.quant_exclude
    compute_ppl._quant_scale = args.quant_scale
    compute_ppl._quant_clamp = (None if args.quant_clamp is not None and args.quant_clamp < 0 else args.quant_clamp)
    compute_ppl._quant_groupsize = args.quant_groupsize
    compute_ppl._quant_hybrid_down_proj = args.quant_hybrid_down_proj
    compute_ppl._quant_keep_ratio = args.quant_keep_ratio
    # Stash calibration/SQ options
    compute_ppl.calib_samples = args.calib_samples
    compute_ppl.calib_maxlen = args.calib_maxlen
    compute_ppl.sq_beta = args.sq_beta
    compute_ppl.fp_baseline_samples = args.fp_baseline_samples

    beacon_cfg = None
    if args.beacon_out:
        beacon_cfg = {
            "out": args.beacon_out,
            "max": args.beacon_max,
            "delta_q16": args.beacon_delta_q16,
            "ref_bit": args.beacon_ref_bit,
            "ref_mu": args.beacon_ref_mu,
            "sds_w_mu": args.beacon_sds_w_mu,
            "sds_w_trS": args.beacon_sds_w_trS,
            "hmac_key_hex": args.beacon_hmac_key_hex,
            "space_id": "eval",
            "pi_id": "ppl/logits",
        }
    ppl = compute_ppl(args.model, args.split, args.dataset, args.subset, args.device,
                      args.max_samples, args.max_length, args.quant, args.results, beacon_cfg=beacon_cfg)
    print(f"Perplexity: {ppl:.4f}")


if __name__ == "__main__":
    main()
