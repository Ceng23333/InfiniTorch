"""infinitorch v3 selftest (M1): the tensor-core primitive checks.

Run `infinitorch.selftest()` before trusting a build — infinicore-on-Mars has
returned silent garbage for specific layouts/dtypes in the past, and the
foreign-handle bridge is exactly the surface vendor changes can silently break.

The 13 checks (G-M1-5) cover: foreign zero-copy wrap, strided foreign operands,
the symmetric torch bridge both directions (pointer identity + mutation
visibility), bf16 end-to-end, native out-variant ops on foreign and ic-owned
memory vs pure-torch references, strict-mode lifetime, holder retention, and
allocator stats balance. References are pure torch — the foreign framework
itself — no HF, no tiers, no coverage ladder (v0 mechanisms).
"""
import torch as _torch

from . import dtype as _dt
from . import memory as _memory
from .tensor import from_torch, to_torch, empty, add, mul, matmul


def _mem_stats():
    from infinicore import context as _ctx
    return dict(_ctx.memory_stats())


def selftest(device="cuda:0", verbose=True):
    dev = _torch.device(device)
    idx = dev.index or 0
    mars = f"mars:{idx}"
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok)))
        if verbose:
            print(f"[selftest] {'OK  ' if ok else 'FAIL'} {name:42s} {detail}")

    def close(got_t, ref_t, tol):
        g, r = got_t.float(), ref_t.float()
        if g.shape != r.shape:
            return False, f"shape {tuple(g.shape)} vs {tuple(r.shape)}"
        d = (g - r).abs().max().item()
        return bool(_torch.isfinite(g).all()) and d <= tol, f"max|d|={d:.2e} (tol {tol:g})"

    _memory.reset()
    st0 = _mem_stats()

    # 1 — foreign wrap zero-copy: pointer identity + mutation visibility
    t1 = _torch.randn(4, 8, device=dev)
    f1 = from_torch(t1)
    ok1 = f1.data_ptr() == t1.data_ptr()
    t1.fill_(123.0)
    ok1 = ok1 and bool((to_torch(f1) == 123.0).all())
    check("foreign wrap zero-copy (ptr + mutation)", ok1)

    # 2 — strided foreign operand: native add vs torch ref
    base = _torch.randn(8, 6, device=dev)
    strided = base.t()[:4]                       # (4,8) strided foreign view
    fb = from_torch(_torch.randn(4, 8, device=dev))
    o2 = add(from_torch(strided), fb)
    ok2 = close(to_torch(o2), strided + fb.to_torch(), 1e-4)
    check("strided foreign add vs torch", ok2[0], ok2[1])

    # 3 — to_torch on ic-owned: pointer identity
    o3 = empty(2, 3, dtype=_dt.float32, device=mars)
    v3 = to_torch(o3)
    check("ic-owned to_torch ptr identity", v3.data_ptr() == o3.data_ptr(),
          f"{type(v3).__name__} {v3.device}")

    # 4 — torch write through the bridge -> ic read
    v3.copy_(_torch.full((2, 3), 7.0, device=dev))
    _torch.cuda.synchronize(idx)
    n4 = float(o3.to_numpy()[0, 0])
    check("torch->ic mutation visibility", abs(n4 - 7.0) < 1e-5, f"got {n4}")

    # 5 — ic write -> torch read through the bridge
    a5 = from_torch(_torch.full((3, 3), 2.0, device=dev))
    b5 = from_torch(_torch.full((3, 3), 3.0, device=dev))
    o5 = add(a5, b5)
    check("ic->torch mutation visibility", bool((to_torch(o5) == 5.0).all()))

    # 6 — bf16 foreign native mul vs torch
    t6 = _torch.full((4, 4), 2.0, device=dev, dtype=_torch.bfloat16)
    o6 = mul(from_torch(t6), from_torch(t6))
    ok6 = close(to_torch(o6), t6 * t6, 1e-2)
    check("bf16 foreign mul vs torch", ok6[0], ok6[1])

    # 7 — bf16 bridge roundtrip (bit-exact)
    t7 = _torch.randn(3, 5, device=dev, dtype=_torch.bfloat16)
    check("bf16 dlpack roundtrip", _torch.equal(to_torch(from_torch(t7)), t7))

    # 8 — fp32 foreign matmul vs torch (record max|d|)
    t8a = _torch.randn(32, 24, device=dev)
    t8b = _torch.randn(24, 40, device=dev)
    o8 = matmul(from_torch(t8a), from_torch(t8b))
    d8 = (to_torch(o8) - (t8a @ t8b)).abs().max().item()
    check("fp32 foreign matmul vs torch", d8 <= 1e-2, f"max|d|={d8:.2e}")

    # 9 — fp32 ic-owned out on transposed (strided) foreign operands
    t9a = _torch.randn(16, 32, device=dev)
    t9b = _torch.randn(16, 32, device=dev)
    o9 = matmul(from_torch(t9a), from_torch(t9b.t()))     # (16,32) @ (32,16) strided
    ok9 = close(to_torch(o9), t9a @ t9b.t(), 1e-2)
    check("fp32 strided-foreign matmul vs torch", ok9[0], ok9[1])

    # 10 — native op INTO a foreign out region (out= on foreign memory)
    t10a = _torch.randn(6, 6, device=dev)
    t10b = _torch.randn(6, 6, device=dev)
    out10 = _torch.empty(6, 6, device=dev)
    add(from_torch(t10a), from_torch(t10b), out=from_torch(out10))
    _torch.cuda.synchronize(idx)
    d10 = (out10 - (t10a + t10b)).abs().max().item()
    check("native add into foreign out", d10 <= 1e-4, f"max|d|={d10:.2e}")

    # 11 — strict mode: use-after-release raises
    f11 = from_torch(_torch.randn(4, device=dev))
    _memory.set_strict(True)
    _memory.release(f11)
    try:
        f11.to_torch()
        raised = False
    except RuntimeError:
        raised = True
    _memory.set_strict(False)
    check("strict use-after-release raises", raised)

    # 12 — holder retained by the service after the caller drops its reference
    t12 = _torch.randn(4, 4, device=dev)
    f12 = from_torch(t12)
    tref = f12.provenance.holder
    del t12
    ok12 = tref is not None and _memory.lookup(f12.data_ptr()) is f12.provenance
    _memory.release(f12)
    check("service retains holder while registered", ok12)

    # 13 — allocator stats balance over 200 alloc/op/free cycles
    y = from_torch(_torch.full((16, 16), 1.0, device=dev))
    sb = _mem_stats()
    for _ in range(200):
        o = empty(16, 16, dtype=_dt.float32, device=mars)
        add(y, y, out=o)
        del o
    _torch.cuda.synchronize(idx)
    sa = _mem_stats()
    ok13 = (sa["live_bytes"] == sb["live_bytes"]
            and sa["alloc_count"] - sb["alloc_count"] == 200
            and sa["free_count"] - sb["free_count"] == 200)
    check("allocator stats balance (200 cycles)", ok13,
          f"live {sb['live_bytes']}->{sa['live_bytes']}, "
          f"alloc {sb['alloc_count']}->{sa['alloc_count']}, free {sb['free_count']}->{sa['free_count']}")

    _memory.reset()
    failed = [n for n, ok in results if not ok]
    if failed:
        raise RuntimeError(f"infinitorch selftest FAILED: {failed}")
    if verbose:
        print(f"[selftest] all {len(results)} checks passed on {device}")
    return True
