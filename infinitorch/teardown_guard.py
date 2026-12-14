"""Guarded exit for processes that mix ic-runtime and hcPytorch state (F-3).

F-3: at normal interpreter exit, the HC runtime's memory free-path walks
bookkeeping that GC-ordered finalization has already invalidated →
'hc_memory bad ptr' storm, occasional hang (ignores SIGTERM), occasionally
'double free or corruption'. Results are never affected — the storm starts
after all computation.

`guarded_exit(code)` closes the cross-runtime boundary in dependency order,
then leaves via os._exit so the broken atexit path never runs:

  1. sync the ic stream (no in-flight writes when finalizers run)
  2. gc.collect() x2 — shim/foreign tensor finalizers run their explicit
     release paths while the runtime is still fully alive (F-3 probe matrix:
     explicit-release exits are clean; only exit-ordered teardown storms)
  3. os._exit(code) — skips interpreter atexit and HC teardown ordering

Never call guarded_exit before durable evidence is on disk.
"""
import gc
import os


def guarded_exit(code=0, _reason=""):
    try:
        from infinicore import context as _ctx
        _ctx.sync_stream()
    except Exception:
        pass
    try:
        gc.collect()
        gc.collect()
    except Exception:
        pass
    if _reason:
        print(f"[guarded_exit] exit {code} {_reason}", flush=True)
    os._exit(code)
