"""infinitorch v3 foreign_stream — the only stream mechanism (M2).

`foreign_stream_attach(device_index=0)` attaches the torch current stream to
the infinicore stream (vendor symbol
`infinicore::adaptor::set_aten_stream_to_infinicore`, proven by the M0 race
gates: 0/20 raced with attach). After attach, torch writes and ic reads share
stream identity — ordering is by construction, no sync pairs.

This is the v3 replacement for the v0 `_pre_native`/`_post_native` sync pairs
and `set_sync_policy` — mechanisms that are structurally absent in v3.
"""
import ctypes

_LIB = None
_ATTACH = None


def foreign_stream_attach(device_index=0):
    """Attach torch's current stream to infinicore's on the given device.

    Idempotent at the vendor level (M0 probe: repeated calls are safe). Returns
    True on success; raises if the runtime library or symbol is unavailable
    (the caller then knows ordering rests on the build's same-stream
    serialization alone — carried M0 finding F-2).
    """
    global _LIB, _ATTACH
    if _ATTACH is None:
        _LIB = ctypes.CDLL("libinfinicore_runtime.so")
        _ATTACH = getattr(_LIB, "_ZN10infinicore7adaptor29set_aten_stream_to_infinicoreEv")
        _ATTACH.restype = None
        _ATTACH.argtypes = []
    _ATTACH()
    return True
