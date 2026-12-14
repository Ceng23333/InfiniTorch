"""infinitorch v3 oracle — differential helpers vs torch/HF references.

Semantics ported from the v0 oracle (necessary bulk); implemented on the v3
bridge: any infinitorch Tensor is read through its zero-copy torch view.
"""
import numpy as np

from .tensor import Tensor


def np32(x):
    """fp32 host ndarray from a shim Tensor, torch tensor, or array-like."""
    if isinstance(x, Tensor):
        x = x.to_torch()
    if isinstance(x, np.ndarray):
        return x.astype(np.float32)
    return x.detach().float().cpu().numpy()


def diff(name, got, ref):
    g, r = np32(got), np32(ref)
    if g.shape != r.shape:
        return f"{name}: SHAPE MISMATCH got={g.shape} ref={r.shape}"
    d = np.abs(g - r)
    denom = np.maximum(np.abs(r), 1e-6)
    am = (g.argmax(-1) == r.argmax(-1)).mean() if g.ndim >= 1 and g.shape[-1] > 1 else float("nan")
    return (f"{name}: shape={g.shape} max|d|={d.max():.3e} mean|d|={d.mean():.3e} "
            f"max rel={np.max(d / denom):.3e} argmax-eq={am:.4f} nan={int(np.isnan(g).sum())}")


def logprob_kl(logp_got, logp_ref):
    """KL(ref || got) from log-probability arrays (last dim = vocab)."""
    g, r = np32(logp_got), np32(logp_ref)
    return float(np.sum(np.exp(r) * (r - g), axis=-1).mean())
