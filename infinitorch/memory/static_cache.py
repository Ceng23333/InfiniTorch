"""infinitorch v3 static KV cache — the allocator decoupling from InfiniLM (M3).

Per-layer K/V arenas are ic-owned allocations made ONCE (max_seq_len slots,
never resized); decode writes the new token's k/v into page position t via an
eager ic narrow-copy (the E4/S1 pattern from the mem-mechanism campaign:
graph writes fixed slots outside, position varies outside the captured region
— M4 rides on this). Attention reads exact-length views [:, :, :t+1, :].

Every arena region is registered in the memory service per region (not per
tensor), carrying its owning Tensor as the holder: the registry is the
allocation ledger of the shim (InfiniLM's engine allocator is not involved).
Append-at-t is allocation-free by construction; the census (memory.census)
proves it (G-M3-2).
"""
from ..tensor import Tensor, empty
from . import foreign_register_region as _register_region
from . import release as _release_region  # registry names (defined before this import in __init__)


class StaticKVCache:
    """HF-Cache-compatible static KV: update(layer, k, v) -> full-length views."""

    def __init__(self, num_layers, num_kv_heads, head_dim, max_seq_len, dtype, device):
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.dtype = dtype
        self.device = device
        self._lens = {}  # per-layer length (layers lockstep; update called once per layer per step)
        self._k, self._v = {}, {}
        self._regions = []
        for layer in range(num_layers):
            for name, store in (("k", self._k), ("v", self._v)):
                arena = empty(1, num_kv_heads, max_seq_len, head_dim, dtype=dtype, device=device)
                # carried A6 rule: ic empty is NOT zeroed — padded slots must be
                # finite or masked-position scores NaN-poison the softmax row
                arena.to_torch().zero_()
                region = _register_region(
                    arena.data_ptr(), arena.nbytes, holder=arena,
                    dtype=arena.dtype, device=arena.device,
                    shape=arena.shape, strides=arena.strides)
                arena._prov = region  # wire provenance: strict lifetime checks fire on views
                self._regions.append(region)
                store[layer] = arena

    # ---- HF-Cache-compatible surface ---------------------------------------------------
    def seq_length(self, layer=0):
        return self._lens.get(layer, 0)

    def update(self, layer, k, v):
        """Append-at-t: eager ic narrow-copy into page[t] (E4/S1); returns the
        exact-length views [:, :, :t+1, :] for attention (allocation-free)."""
        k_t = k if isinstance(k, Tensor) else from_torch(k)
        v_t = v if isinstance(v, Tensor) else from_torch(v)
        T = int(k_t.shape[2]) if k_t.ndim == 4 else 1
        if tuple(k_t.shape) != (1, self.num_kv_heads, T, self.head_dim):
            raise ValueError(f"StaticKVCache.update: k shape {tuple(k_t.shape)} != (1, {self.num_kv_heads}, T, {self.head_dim})")
        t = self._lens.get(layer, 0)
        if t + T > self.max_seq_len:
            raise RuntimeError(f"StaticKVCache overflow: layer {layer} at {t} + {T} > max_seq_len {self.max_seq_len}")
        self._k[layer].narrow(2, t, T).copy_(k_t)   # E4/S1: eager ic narrow-copy append
        self._v[layer].narrow(2, t, T).copy_(v_t)
        self._lens[layer] = t + T
        return self._k[layer].narrow(2, 0, self._lens[layer]), self._v[layer].narrow(2, 0, self._lens[layer])

    # ---- service surface ----------------------------------------------------------------
    def reset(self):
        """Rewind to empty (slots are overwritten on re-append; contents beyond
        the new length are stale-but-bounded — attention only reads [:, :, :len])."""
        self._lens.clear()

    def k_view(self, layer, length=None):
        return self._k[layer].narrow(2, 0, self.seq_length(layer) if length is None else length)

    def v_view(self, layer, length=None):
        return self._v[layer].narrow(2, 0, self.seq_length(layer) if length is None else length)

    def regions(self):
        return list(self._regions)

    def release(self):
        """Drop the arenas from the registry (memory returns to the ic allocator
        once the owning Tensors are dropped)."""
        for region in self._regions:
            _release_region(region)
        self._regions = []


def from_torch(t):  # local import shim to avoid a circular import at module load
    from ..tensor import from_torch as _f
    return _f(t)
