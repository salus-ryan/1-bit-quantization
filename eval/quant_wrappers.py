from __future__ import annotations

import re
from typing import Optional, Tuple, List

import torch
import torch.nn as nn


def _alpha_groupwise(Wc: torch.Tensor, groupsize: int, mode: str = "mean_abs", clamp_tau: Optional[float] = None) -> torch.Tensor:
    # Wc: [out, in]
    B, C = Wc.size()
    if groupsize <= 0:
        groupsize = C
    G = (C + groupsize - 1) // groupsize
    pad = G * groupsize - C
    if pad > 0:
        Wp = torch.nn.functional.pad(Wc, (0, pad))  # (out, G*gs)
    else:
        Wp = Wc
    Wg = Wp.view(B, G, groupsize)
    if mode == "l2":
        alpha = Wg.pow(2).mean(dim=2).sqrt()
    else:
        alpha = Wg.abs().mean(dim=2)  # (out, G)
    if clamp_tau is not None:
        med = alpha.median(dim=1, keepdim=True).values
        alpha = alpha.clamp_min_(0.0)
        alpha = torch.minimum(alpha, med * float(clamp_tau))
    alpha_expanded = alpha.repeat_interleave(groupsize, dim=1)[:, :C]  # (out, in)
    return alpha_expanded


class BinarizeLinear(nn.Module):
    """
    1-bit weight binarization with per-output scale alpha and optional clamp.
    Eval-time wrapper for perplexity sweeps.
    """

    def __init__(self, base: nn.Linear, scale_mode: str = "mean_abs", clamp_tau: Optional[float] = 2.5,
                 calib_mx: Optional[torch.Tensor] = None, groupsize: int = 64,
                 sq_scale: Optional[torch.Tensor] = None):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.bias = nn.Parameter(base.bias.detach().clone()) if base.bias is not None else None
        self.register_buffer("weight_fp", base.weight.detach().clone())
        self.scale_mode = scale_mode
        self.clamp_tau = clamp_tau
        # Optional per-input-channel mean for bias correction
        self.mx: Optional[torch.Tensor] = calib_mx
        # SmoothQuant-lite input scaling vector s (length=in_features). If provided, we pre-scale inputs by s
        # and effectively use Wc computed against weight_fp (optionally we could fold 1/s into weights, but we choose runtime x*s here).
        self.register_buffer("sq_scale", sq_scale if sq_scale is not None else None)
        self.groupsize = max(1, int(groupsize))

    def _alpha(self, W: torch.Tensor) -> torch.Tensor:
        if self.scale_mode == "l2":
            a = W.norm(p=2, dim=1) / (W.size(1) ** 0.5 + 1e-8)
        else:  # mean_abs
            a = W.abs().mean(dim=1)
        if self.clamp_tau is not None:
            med = a.median()
            a = a.clamp_min(0.0)
            a = torch.minimum(a, med * float(self.clamp_tau))
        return a

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W = self.weight_fp
        # Center per-output row
        mu = W.mean(dim=1, keepdim=True)  # [out, 1]
        Wc = W - mu
        # Optionally SmoothQuant-lite: pre-scale inputs
        if self.sq_scale is not None:
            x = x * self.sq_scale.to(device=x.device, dtype=x.dtype)
        # Compute scale (groupwise across input channels)
        if self.groupsize >= self.in_features:
            alpha = self._alpha(Wc)  # [out]
            if self.clamp_tau is not None:
                med = alpha.median()
                alpha = alpha.clamp_min(0.0)
                alpha = torch.minimum(alpha, med * float(self.clamp_tau))
            alpha_expanded = alpha.unsqueeze(1).expand(-1, Wc.size(1))
        else:
            alpha_expanded = _alpha_groupwise(Wc, self.groupsize, self.scale_mode, self.clamp_tau)
        # Binarize
        B = Wc.sign()
        B[B == 0] = 1.0
        Wb = (alpha_expanded * B).to(x.dtype)
        y = x @ Wb.t()
        # Bias correction term from input mean, if available: bc_r = mu_r * sum(m_x)
        if self.mx is not None:
            s = self.mx.sum().to(x.dtype)
            y = y + (mu.squeeze(1) * s).to(x.dtype)
        # Add bias if present
        if self.bias is not None:
            y = y + self.bias
        return y


def _should_wrap(full_name: str, module: nn.Module, inc: re.Pattern, exc: re.Pattern) -> bool:
    return isinstance(module, nn.Linear) and (inc.search(full_name) is not None) and (exc.search(full_name) is None)


class HybridBinaryLinear(nn.Module):
    """Keep top-k output rows in fp16, binarize the rest with BinarizeLinear.

    Only used for very sensitive projections like down_proj.
    """
    def __init__(self, base: nn.Linear, keep_ratio: float = 0.25, **bin_kwargs):
        super().__init__()
        keep_ratio = float(max(0.0, min(keep_ratio, 1.0)))
        out = base.out_features
        k = int(round(out * keep_ratio))
        k = max(0, min(out, k))
        self.keep_idx: torch.Tensor
        self.bin_idx: torch.Tensor
        if k > 0:
            norms = base.weight.detach().float().norm(dim=1)
            self.register_buffer("keep_idx", norms.topk(k, largest=True).indices)
            mask = torch.ones(out, dtype=torch.bool)
            mask[self.keep_idx] = False
            self.register_buffer("bin_idx", torch.arange(out)[mask])
        else:
            self.register_buffer("keep_idx", torch.empty(0, dtype=torch.long))
            self.register_buffer("bin_idx", torch.arange(out))
        # FP branch
        self.fp = None
        if self.keep_idx.numel() > 0:
            self.fp = nn.Linear(base.in_features, self.keep_idx.numel(), bias=(base.bias is not None))
            with torch.no_grad():
                self.fp.weight.copy_(base.weight.data[self.keep_idx])
                if base.bias is not None:
                    self.fp.bias.copy_(base.bias.data[self.keep_idx])
        # Binary branch
        bin_linear = nn.Linear(base.in_features, self.bin_idx.numel(), bias=(base.bias is not None))
        if self.bin_idx.numel() > 0:
            with torch.no_grad():
                bin_linear.weight.copy_(base.weight.data[self.bin_idx])
                if base.bias is not None:
                    bin_linear.bias.copy_(base.bias.data[self.bin_idx])
        self.bin = BinarizeLinear(bin_linear, **bin_kwargs)
        # Ensure module, buffers, and submodules are on same device/dtype as base
        dev = base.weight.device
        dt = base.weight.dtype
        self.to(device=dev, dtype=dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Allocate full output and scatter to original channel indices to preserve order
        out = self.keep_idx.numel() + self.bin_idx.numel()
        y = torch.zeros(*x.shape[:-1], out, device=x.device, dtype=x.dtype)
        if self.fp is not None and self.keep_idx.numel() > 0:
            y[..., self.keep_idx] = self.fp(x)
        if self.bin is not None and self.bin_idx.numel() > 0:
            y[..., self.bin_idx] = self.bin(x)
        return y


def wrap_model_for_1bit(
    model: nn.Module,
    include_pat: Optional[str] = None,
    exclude_pat: Optional[str] = None,
    scale_mode: str = "mean_abs",
    clamp_tau: Optional[float] = 2.5,
    groupsize: int = 64,
    hybrid_down_proj: bool = False,
    keep_ratio: float = 0.25,
    verbose: bool = True,
) -> nn.Module:
    """
    include defaults: MLP projections across common HF architectures
    exclude defaults: embeddings, lm_head, attention QKV
    """
    inc = re.compile(include_pat or r"(mlp|ffn|feedforward|c_fc|c_proj|up_proj|gate_proj|down_proj)")
    exc = re.compile(exclude_pat or r"(embed|lm_head|word_embeddings|q_proj|k_proj|v_proj)")
    nwrap = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if _should_wrap(full, child, inc, exc):
                if hybrid_down_proj and full.endswith("down_proj"):
                    wrapped = HybridBinaryLinear(child, keep_ratio=keep_ratio, scale_mode=scale_mode, clamp_tau=clamp_tau, groupsize=groupsize)
                else:
                    wrapped = BinarizeLinear(child, scale_mode, clamp_tau, groupsize=groupsize)
                setattr(module, child_name, wrapped)
                nwrap += 1
                if verbose:
                    print(f"[1bit] wrapped: {full}")
    if verbose:
        print(f"[1bit] total wrapped: {nwrap}")
    return model


def collect_input_means_for_binarized(model: nn.Module, dataloader, max_batches: int = 4, device: Optional[str] = None) -> None:
    """Collect per-layer input mean vectors for BinarizeLinear layers from a few batches.

    This sets `.mx` on each BinarizeLinear to a vector of shape [in_features].
    """
    layers: list[BinarizeLinear] = []
    for m in model.modules():
        if isinstance(m, BinarizeLinear):
            layers.append(m)
    if not layers:
        return

    handles = []
    stats = {id(m): {"sum": None, "count": 0} for m in layers}

    def _hook(m: nn.Module, inputs):
        x = inputs[0]
        # Flatten batch and sequence dims; average over them, keep feature dim last
        x2 = x.detach().float().reshape(-1, x.shape[-1])
        s = x2.sum(dim=0)
        cnt = x2.shape[0]
        rec = stats[id(m)]
        if rec["sum"] is None:
            rec["sum"] = s
        else:
            rec["sum"] = rec["sum"] + s
        rec["count"] += cnt

    for m in layers:
        handles.append(m.register_forward_pre_hook(_hook))

    model_device = device or next(model.parameters()).device
    model.eval()
    b = 0
    with torch.no_grad():
        for batch in dataloader:
            b += 1
            if isinstance(batch, dict):
                batch = {k: (v.to(model_device) if hasattr(v, "to") else v) for k, v in batch.items()}
            try:
                _ = model(**batch)
            except Exception:
                # Some models require specific keys; best-effort: only pass input_ids/attention_mask
                kw = {}
                for k in ("input_ids", "attention_mask", "token_type_ids"):
                    if k in batch:
                        kw[k] = batch[k]
                if kw:
                    _ = model(**kw)
            if b >= max_batches:
                break

    for m in layers:
        rec = stats[id(m)]
        if rec["sum"] is not None and rec["count"] > 0:
            mx = (rec["sum"] / max(rec["count"], 1)).to(next(m.parameters()).device)
            m.mx = mx

    for h in handles:
        h.remove()


def collect_input_amax_for_binarized(model: nn.Module, dataloader, beta: float = 0.5, max_batches: int = 8,
                                     device: Optional[str] = None) -> None:
    """Collect per-layer input amax over a few batches and set SmoothQuant-lite scale s = amax^beta.

    Sets `.sq_scale` for each BinarizeLinear/HybridBinaryLinear.bin to a vector [in_features].
    """
    lin_layers: List[Tuple[nn.Module, bool]] = []  # (module, is_hybrid_bin)
    for m in model.modules():
        if isinstance(m, BinarizeLinear):
            lin_layers.append((m, False))
        elif isinstance(m, HybridBinaryLinear):
            lin_layers.append((m.bin, True))
    if not lin_layers:
        return

    handles = []
    stats = {id(m): {"amax": None} for (m, _) in lin_layers}

    def _hook(m: nn.Module, inputs):
        x = inputs[0]
        x2 = x.detach().float().abs().amax(dim=0)  # amax over batch/seq; keep feature dim
        rec = stats[id(m)]
        if rec["amax"] is None:
            rec["amax"] = x2
        else:
            rec["amax"] = torch.maximum(rec["amax"], x2)

    for (m, _) in lin_layers:
        handles.append(m.register_forward_pre_hook(_hook))

    model_device = device or next(model.parameters()).device
    model.eval()
    b = 0
    with torch.no_grad():
        for batch in dataloader:
            b += 1
            if isinstance(batch, dict):
                batch = {k: (v.to(model_device) if hasattr(v, "to") else v) for k, v in batch.items()}
            try:
                _ = model(**batch)
            except Exception:
                kw = {}
                for k in ("input_ids", "attention_mask", "token_type_ids"):
                    if k in batch:
                        kw[k] = batch[k]
                if kw:
                    _ = model(**kw)
            if b >= max_batches:
                break

    eps = 1e-6
    for (m, _) in lin_layers:
        rec = stats[id(m)]
        if rec["amax"] is not None:
            s = (rec["amax"].clamp_min(eps)) ** float(beta)
            m.sq_scale = s.to(next(m.parameters()).device)

    for h in handles:
        h.remove()
