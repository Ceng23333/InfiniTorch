"""infinitorch v3 nn.functional — ic-native ops over foreign storage.

Activation/weight storage is owned by torch (the foreign framework); every
function here runs the ic kernel on foreign handles and returns the result as
an infinitorch Tensor (foreign handle over the freshly allocated torch output).
Bridge-tier ops (exact-HF float math: softmax, rope, silu, mask) stay in the
plan template and are documented there — the heavy GEMM/norm/embedding ops are
ic-native by design.
"""
from ..tensor import Tensor, from_torch, matmul, rms_norm as _ic_rms_norm, embedding as _ic_embedding
import torch as _torch

__all__ = ["linear", "rms_norm", "embedding"]


def _unwrap(t):
    return t if isinstance(t, _torch.Tensor) else t.to_torch()


def linear(x, weight, bias=None, *, weight_is_wT=False):
    """x (..., in) @ w.T (in, out) via the ic GEMM on foreign handles; result is
    a foreign-handle Tensor over a torch-owned output.

    weight_is_wT=True (the Linear-module path): `weight` is already the
    (in, out) contiguous transposed param — used DIRECTLY, no per-call
    materialization (F-M5a-5). The default path materializes per call and is
    kept only for ad-hoc callers.
    """
    xt = _unwrap(x)
    wt = _unwrap(weight)
    if weight_is_wT:
        in_f, out_f = int(wt.shape[0]), int(wt.shape[1])
        gemm_w = from_torch(wt)
    else:
        in_f, out_f = int(wt.shape[0]), int(wt.shape[1])
        gemm_w = from_torch(wt.t())
    xs = tuple(xt.shape)
    x2 = xt.reshape(-1, in_f)
    out = _torch.empty(x2.shape[0], out_f, dtype=xt.dtype, device=xt.device)
    matmul(from_torch(x2), gemm_w, out=from_torch(out))
    res = out.reshape(xs[:-1] + (out_f,))
    if bias is not None:
        res = res + _unwrap(bias)
    return from_torch(res)


def rms_norm(x, weight, eps=1e-6):
    """HF Qwen3RMSNorm math via the ic kernel on 2-D rows (carried B5 rule:
    the mars kernel is wrong for ndim != 2 — always rows x [last])."""
    xt = _unwrap(x)
    wt = _unwrap(weight)
    d = int(xt.shape[-1])
    xs = tuple(xt.shape)
    x2 = xt.reshape(-1, d)
    out = _ic_rms_norm(from_torch(x2), from_torch(wt), eps)
    res = from_torch(out.to_torch().reshape(xs))
    res._keep.append(out)  # keep the ic owner alive while the view escapes
    return res


def embedding(idx, weight):
    idx_t = _unwrap(idx)
    wt = _unwrap(weight)
    out = _ic_embedding(from_torch(idx_t), from_torch(wt))
    return out
