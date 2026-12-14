"""infinitorch v3 memory service — M1 slice: the foreign-holder registry.

The v3 allocator decoupling from InfiniLM begins here: retention of foreign
memory is a SERVICE concern keyed by region pointer — not a per-tensor kwarg
on the tensor class (a v0 mechanism v3 drops). M3 extends this into the
allocator proper (ic-owned StaticCache arena, `foreign_register_region` per
region); M2 adds services.foreign_stream alongside.

Contract (G-M1-4):
- register(region): the service takes a reference to `holder` — the framework
  object owning the storage — and keeps it alive while the region stays
  registered, even if the caller drops its own reference.
- release(key): drops the holder; the foreign framework may then free the
  storage. Any further use of the region's memory is the caller's hazard.
- strict mode: use-after-release RAISES (require_live); otherwise allowed
  silently (dangling-pointer hazard stays with the caller).

M3 additions:
- `census(tag)`: allocation census across a block — ic memory_stats delta plus
  registry delta (the port of the v0 alloc-census probe; the proof instrument
  for allocation-free decode).
- `StaticKVCache` (memory.static_cache): ic-owned per-layer K/V arenas,
  append-at-t, registered per region — the allocator decoupling from InfiniLM.
"""
import weakref
from contextlib import contextmanager

from ..tensor import ForeignTensor  # noqa: F401  (re-export: POD lives with the tensor core)

_STRICT = False
# ptr -> weakref.ref(ForeignTensor). The registry is a TRACKING LEDGER, not an
# owner: the holder lives as long as ANY shim view references the region
# (F-M5a-1, 2026-12-07: the strong-holder registry leaked every transient
# from_torch activation — +1.5 GiB per short prompt, OOM at 320-token prefill).
_regions = {}
_stats = {"registered": 0, "released": 0, "gc_released": 0, "use_after_release_seen": 0}


def _gc_finalizer(ptr):
    def _cb(ref, _ptr=ptr):
        if _regions.pop(_ptr, None) is not None:
            _stats["gc_released"] += 1
    return _cb


def set_strict(flag):
    global _STRICT
    _STRICT = bool(flag)


def is_strict():
    return _STRICT


def register(region):
    """Track a foreign region (ForeignTensor) WEAKLY: the record (and the
    holder it references) lives exactly as long as any shim view does."""
    if not isinstance(region, ForeignTensor):
        raise TypeError(f"register expects a ForeignTensor, got {type(region)}")
    _regions[region.data] = weakref.ref(region, _gc_finalizer(region.data))
    _stats["registered"] += 1
    return region


def foreign_register_region(data, nbytes, holder=None, dtype=None, device=None,
                            shape=None, strides=None):
    """Build + register a region from raw numbers (the M3-facing name)."""
    return register(ForeignTensor(data, nbytes, dtype, device,
                                  shape or (), strides or (), holder))


def release(key):
    """Release a region by ForeignTensor / base pointer / Tensor."""
    if isinstance(key, ForeignTensor):
        ptr = key.data
    elif isinstance(key, int):
        ptr = key
    else:
        prov = getattr(key, "provenance", None)
        if prov is None:
            raise TypeError(f"release expects a region, pointer, or Tensor, got {type(key)}")
        ptr = prov.data
    ref = _regions.pop(ptr, None)
    rec = ref() if ref is not None else None
    if ref is None:
        return False
    if rec is not None:
        rec.holder = None
    _stats["released"] += 1
    return True


def require_live(region):
    """Raise under strict mode when the region has been released."""
    if _STRICT and region.data not in _regions:
        _stats["use_after_release_seen"] += 1
        raise RuntimeError(
            f"infinitorch: use-after-release of foreign region 0x{region.data:x} "
            f"(strict mode; release() already dropped its holder)")


def lookup(ptr):
    ref = _regions.get(int(ptr))
    return ref() if ref is not None else None


def live_regions():
    return {ptr: ref() for ptr, ref in _regions.items() if ref() is not None}


def stats():
    return {"live": len(_regions), "strict": _STRICT, **_stats}


def reset():
    _regions.clear()
    for k in _stats:
        _stats[k] = 0


@contextmanager
def census(tag=""):
    """Allocation census across a block (the v0 alloc-census port): ic
    memory_stats delta + registry delta, recorded into the yielded entry.

    The proof instrument for the allocator decoupling: a block that only moves
    data through registered regions shows ic alloc_count == free_count == 0.
    """
    from infinicore import context as _ctx
    ic0 = dict(_ctx.memory_stats())
    r0 = stats()
    entry = {"tag": tag}
    yield entry
    ic1 = dict(_ctx.memory_stats())
    r1 = stats()
    entry["ic"] = {k: ic1[k] - ic0.get(k, 0)
                   for k in ("live_bytes", "peak_bytes", "alloc_count", "free_count")}
    entry["registry"] = {"live": r1["live"] - r0["live"],
                         "registered": r1["registered"] - r0["registered"],
                         "released": r1["released"] - r0["released"]}
    return entry


# these import registry names defined above (import-order contract)
from .static_cache import StaticKVCache  # noqa: F401
from .arena import ActivationArena  # noqa: F401
