"""infinitorch v3 nn facade — handle-first Module skeleton (M2).

Minimal torch.nn.Module-shaped surface: registration of submodules/parameters,
named_modules() naming identical to torch (harness WATCH-list compatibility),
load_state_dict with torch copy_ semantics (dtype/device cast on copy),
bfloat16()/float() in-place casts, and a class-level __call__ that the
differential harness can monkeypatch for per-submodule capture.

Parameters are plain torch tensors — storage ownership stays with torch (the
foreign framework); compute enters through the foreign-handle interface
(infinitorch.tensor). This is the v3 pattern: no per-tensor ownership kwarg on
the shim side, no tiers, no sync pairs.
"""
import collections

import torch as _torch

# construction dtype for parameters (fp32 default; large models build bf16
# directly — a 32B model must never exist as fp32 intermediates on a 64G card)
PARAM_DTYPE = _torch.float32


def set_param_dtype(dtype):
    global PARAM_DTYPE
    PARAM_DTYPE = dtype


class Module:
    def __init__(self):
        object.__setattr__(self, "_modules", collections.OrderedDict())
        object.__setattr__(self, "_parameters", collections.OrderedDict())
        object.__setattr__(self, "training", False)

    def __setattr__(self, name, value):
        if isinstance(value, Module):
            self._modules[name] = value
            object.__setattr__(self, name, value)
        elif isinstance(value, _torch.Tensor):
            self._parameters[name] = value
            object.__setattr__(self, name, value)
        else:
            object.__setattr__(self, name, value)

    # ---- torch-shaped surface ---------------------------------------------------------
    def forward(self, *args, **kwargs):
        raise NotImplementedError(f"{type(self).__name__} has no forward")

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def named_modules(self, prefix=""):
        """Torch naming/order: self first, then children depth-first pre-order."""
        yield (prefix, self)
        for name, mod in self._modules.items():
            child = f"{prefix}.{name}" if prefix else name
            yield from mod.named_modules(child)

    def parameters(self):
        for p in self._parameters.values():
            yield p
        for mod in self._modules.values():
            yield from mod.parameters()

    def load_state_dict(self, state_dict, strict=True):
        """Copy torch-style: paths map to modules; copy_ casts dtype/device."""
        paths = {}
        for path, mod in self.named_modules():
            if path:
                paths[path] = mod
        missing, unexpected = [], []
        used = set()
        for key, value in state_dict.items():
            path, _, leaf = key.rpartition(".")
            mod = paths.get(path)
            if mod is None or leaf not in mod._parameters:
                unexpected.append(key)
                continue
            target = mod._parameters[leaf]
            if getattr(mod, "_w_is_wT", False) and leaf == "weight":
                target.copy_(value.t())  # HF (out,in) shard -> transposed (in,out) param, once at load
            else:
                target.copy_(value)
            used.add(key)
        if strict:
            all_keys = set(k for k in state_dict.keys())
            missing = sorted(all_keys - used)
            if unexpected or missing:
                raise RuntimeError(
                    f"load_state_dict mismatch: missing={missing} unexpected={sorted(unexpected)}")
        return missing, unexpected

    def _apply_dtype(self, dtype):
        # through setattr: keeps _parameters AND the instance attribute in sync
        # (a dict-only update leaves self.weight pointing at the stale dtype —
        # M2 lesson, caught by the bf16 gate-b run)
        for name, p in self._parameters.items():
            setattr(self, name, p.to(dtype))
        for mod in self._modules.values():
            mod._apply_dtype(dtype)

    def bfloat16(self):
        self._apply_dtype(_torch.bfloat16)
        return self

    def float(self):
        self._apply_dtype(_torch.float32)
        return self


class ModuleList(Module):
    """Torch ModuleList semantics: children named by str(index)."""

    def __init__(self, modules=()):
        super().__init__()
        for i, m in enumerate(modules):
            self._modules[str(i)] = m
        self._list = list(self._modules.values())

    def __getitem__(self, i):
        return self._list[i]

    def __len__(self):
        return len(self._list)

    def __iter__(self):
        return iter(self._list)


class Linear(Module):
    """Weight is stored TRANSPOSED (in, out) — the GEMM-ready layout.

    Rationale (F-M5a-5): the fork build's GEMM drops strides (B1-fork), so a
    HF-layout (out, in) weight would be re-materialized through the slow ic
    contiguous path on EVERY call — measured 10.7 ms per down_proj-shaped copy,
    ~53 GB of redundant D2D traffic per decode token at 32B. Storing (in, out)
    transposes ONCE at load (loader copies shard tensors transposed) and every
    forward uses the contiguous operand directly. Zero extra memory.
    """

    def __init__(self, in_features, out_features, bias=False, device=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self._w_is_wT = True
        dev = device if device is not None else (_torch.device("cuda") if _torch.cuda.is_available() else _torch.device("cpu"))
        self.weight = _torch.empty(in_features, out_features, dtype=PARAM_DTYPE, device=dev)
        _torch.nn.init.normal_(self.weight)
        if bias:
            self.bias = _torch.zeros(out_features, dtype=PARAM_DTYPE, device=dev)

    def forward(self, x):
        from .functional import linear
        return linear(x, self.weight, None if "bias" not in self._parameters else self._parameters["bias"],
                      weight_is_wT=True)


class Embedding(Module):
    def __init__(self, num_embeddings, embedding_dim, padding_idx=None, device=None):
        super().__init__()
        self.num_embeddings, self.embedding_dim = num_embeddings, embedding_dim
        dev = device if device is not None else (_torch.device("cuda") if _torch.cuda.is_available() else _torch.device("cpu"))
        self.weight = _torch.empty(num_embeddings, embedding_dim, dtype=PARAM_DTYPE, device=dev)
        _torch.nn.init.normal_(self.weight)

    def forward(self, idx):
        from .functional import embedding
        return embedding(idx, self.weight)


class RMSNorm(Module):
    """HF Qwen3RMSNorm math on the ic kernel (2-D rows rule; carried B5 finding)."""

    def __init__(self, hidden_size, eps=1e-6, device=None):
        super().__init__()
        self.variance_epsilon = eps
        dev = device if device is not None else (_torch.device("cuda") if _torch.cuda.is_available() else _torch.device("cpu"))
        self.weight = _torch.ones(hidden_size, dtype=PARAM_DTYPE, device=dev)

    def forward(self, hidden_states):
        from .functional import rms_norm
        return rms_norm(hidden_states, self.weight, self.variance_epsilon)
