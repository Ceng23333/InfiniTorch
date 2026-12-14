"""infinitorch v3 tensor core (M1) — foreign-handle interface for torch.

v3 pattern (fresh codebase; the v0 shimming pattern is structurally absent here):
- An infinitorch Tensor is a view over ANY device memory: ic-owned (allocated by
  infinicore) or FOREIGN (allocated by torch, handed over as a ForeignTensor POD
  {data, nbytes, dtype, device, shape, strides, holder}).
- Zero-copy symmetric bridge from day one:
    foreign in    : C.from_blob / C.strided_from_blob on the raw pointer
    ic memory out : shim-built DLPack capsule -> torch.utils.dlpack.from_dlpack
- No sync pairs, no sync policy, no coverage ladder, no per-tensor ownership
  kwarg. Ordering is carried by the M0 stream contract (same-stream
  serialization; the attach primitive moves to services.foreign_stream in M2).
- Lifetime is a service: infinitorch.memory keeps the holder alive while the
  region stays registered; strict mode turns use-after-release into an
  exception (G-M1-4).

Vendor facts fixed by the takeover probes (2026-12-07, tj-yklw fork build):
- the vendored `infinicore.from_torch` PACKS (snapshot copy, new pointer per
  call, mutation-invisible) -> banned in v3; this module's zero-copy
  `from_torch` deliberately shadows that name.
- `C.from_blob` / `C.strided_from_blob` are zero-copy and mutation-visible.
- native out-variants `C.add_ / C.mul_ / C.matmul_` operate on foreign operands
  (fp32 matmul bit-exact vs torch on this build).
- DLPack route: kDLCUDA=2 for accelerator devices, bf16 = code 4 / bits 16.
"""
import ctypes
import os

import torch as _torch

import infinicore
import infinicore.tensor
from infinicore.device import device as _vendor_device
from infinicore.dtype import dtype as _CDtype
from infinicore.lib import _infinicore as C

from . import dtype as _dt
from . import memory as _memory
from .device import device as _device


# --------------------------------------------------------------------------------------
# DLPack capsule structures (module level; ctypes cannot self-reference nested classes)
# --------------------------------------------------------------------------------------
class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("device", _DLDevice), ("ndim", ctypes.c_int),
                ("dtype", _DLDataType), ("shape", ctypes.POINTER(ctypes.c_int64)),
                ("strides", ctypes.POINTER(ctypes.c_int64)), ("byte_offset", ctypes.c_uint64)]


class _DLManagedTensor(ctypes.Structure):
    _fields_ = [("dl_tensor", _DLTensor), ("manager_ctx", ctypes.c_void_p), ("deleter", ctypes.c_void_p)]


_ITEMSIZE = {
    "float32": 4, "float64": 8, "float16": 2, "bfloat16": 2,
    "int64": 8, "int32": 4, "int16": 2, "int8": 1,
    "uint64": 8, "uint32": 4, "uint16": 2, "uint8": 1, "bool": 1,
}

# ic dtype name -> (dlpack code, bits): kDLInt=0, kDLUInt=1, kDLFloat=2, kDLBfloat=4
_DLPACK_DTYPE = {
    "float32": (2, 32), "float64": (2, 64), "float16": (2, 16), "bfloat16": (4, 16),
    "int64": (0, 64), "int32": (0, 32), "int16": (0, 16), "int8": (0, 8),
    "uint64": (1, 64), "uint32": (1, 32), "uint16": (1, 16), "uint8": (1, 8),
}
_DL_ACCELERATOR = 2  # kDLCUDA (the mars torch wheel maps cuda:X -> the accelerator)
_DL_CPU = 0          # kDLCPU


class _DlPackBridge:
    """Capsule builder for the ic -> torch zero-copy direction.

    Capsule structs have no deleter and are process-lifetime retained (bounded
    by the number of live views); the M3 arena replaces this keepalive policy
    for KV-scale usage.
    """

    def __init__(self):
        self._keep = []

    def view(self, data_ptr, shape, strides, ic_dtype, device_type, device_index):
        name = str(ic_dtype).replace("infinicore.", "").replace("DataType.", "")
        code = _DLPACK_DTYPE.get(name)
        if code is None:
            raise TypeError(f"no DLPack mapping for dtype {ic_dtype}")
        mt = _DLManagedTensor()
        mt.dl_tensor.data = ctypes.c_void_p(int(data_ptr))
        if device_type == "cpu":
            mt.dl_tensor.device = _DLDevice(_DL_CPU, 0)
        else:
            mt.dl_tensor.device = _DLDevice(_DL_ACCELERATOR, int(device_index or 0))
        mt.dl_tensor.ndim = len(shape)
        mt.dl_tensor.dtype = _DLDataType(code[0], code[1], 1)
        shape_arr = (ctypes.c_int64 * len(shape))(*shape)
        self._keep.append(shape_arr)
        mt.dl_tensor.shape = ctypes.cast(shape_arr, ctypes.POINTER(ctypes.c_int64))
        if strides:
            st_arr = (ctypes.c_int64 * len(strides))(*strides)
            self._keep.append(st_arr)
            mt.dl_tensor.strides = ctypes.cast(st_arr, ctypes.POINTER(ctypes.c_int64))
        else:
            mt.dl_tensor.strides = None
        mt.dl_tensor.byte_offset = 0
        mt.manager_ctx = None
        mt.deleter = None
        self._keep.append(mt)
        cap = ctypes.pythonapi.PyCapsule_New(ctypes.byref(mt), b"dltensor", None)
        self._keep.append(cap)
        return _torch.utils.dlpack.from_dlpack(cap)


_DLPACK = _DlPackBridge()


def to_torch_view(data_ptr, shape, strides, ic_dtype, device):
    """Zero-copy torch view over any device memory (the ic -> torch direction)."""
    return _DLPACK.view(data_ptr, shape, strides, ic_dtype,
                        getattr(device, "type", "cpu"), getattr(device, "index", 0))


# --------------------------------------------------------------------------------------
# ForeignTensor POD
# --------------------------------------------------------------------------------------
class ForeignTensor:
    """Plain-old-data record of a region of FOREIGN (framework-allocated) memory.

    `data` is the BASE pointer of the region (the registry key); `holder` is the
    framework object (typically a torch.Tensor) that owns the storage and is
    kept alive by the memory service while the region is registered. Views of
    the region share the same record.
    """

    __slots__ = ("data", "nbytes", "dtype", "device", "shape", "strides", "holder", "__weakref__")

    def __init__(self, data, nbytes, dtype, device, shape, strides, holder):
        self.data = int(data)
        self.nbytes = int(nbytes)
        self.dtype = dtype
        self.device = device
        self.shape = tuple(int(s) for s in shape)
        self.strides = tuple(int(s) for s in strides)
        self.holder = holder

    def __repr__(self):
        return (f"ForeignTensor(data=0x{self.data:x}, nbytes={self.nbytes}, dtype={self.dtype}, "
                f"device={self.device}, shape={self.shape}, strides={self.strides}, "
                f"holder={'set' if self.holder is not None else None})")


def _c_strides(shape):
    st, acc = [], 1
    for s in reversed(tuple(shape)):
        st.append(acc)
        acc *= s
    return tuple(reversed(st))


def _dtype_name(dt):
    return str(dt).replace("infinicore.", "").replace("DataType.", "")


_RETAIN_STATS = {"n": 0, "err": None}


def _cap_retain(*tensors):
    """Auto-retain foreign operands during ic graph recording (W3-production).

    ic graphs reject foreign memory unless it is explicitly retained
    (`context.retain_external(ptr, nbytes)` — the A7/pack-never mechanism);
    retaining is idempotent and must cover inputs AND outputs. ic-owned
    tensors (provenance None) need nothing.
    """
    from infinicore import context as _ctx
    if not _ctx.is_graph_recording():
        return
    for t in tensors:
        if isinstance(t, Tensor) and t._prov is not None:
            try:
                _ctx.retain_external(t._prov.data, t._prov.nbytes)
                _RETAIN_STATS["n"] += 1
            except Exception as e:
                if _RETAIN_STATS["err"] is None:
                    _RETAIN_STATS["err"] = f"{type(e).__name__}: {str(e)[:150]}"


def retain_stats():
    return dict(_RETAIN_STATS)


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _shim_dtype(dt):
    """Shim-level dtype (an infinicore dtype object) from shim or C input."""
    if hasattr(dt, "_underlying"):
        return dt
    return _CDtype(dt)


def _shim_device(dev):
    """Shim-level device from device/str/int input."""
    if isinstance(dev, _device):
        return dev
    return _device(dev)


def _unwrap_dtype(dt):
    dt = _shim_dtype(dt)
    if hasattr(dt, "_underlying"):
        return dt._underlying
    raise TypeError(f"dtype {dt!r} has no infinicore representation (torch-only dtype)")


def _unwrap_device(dev):
    return _shim_device(dev).infinicore._underlying


# --------------------------------------------------------------------------------------
# Tensor
# --------------------------------------------------------------------------------------
class Tensor:
    """View over ic-owned or foreign device memory (raw C tensor + provenance).

    The underlying is the RAW C-level tensor (never the vendor python wrapper,
    which exists to carry per-tensor ownership — a v0 mechanism v3 drops).
    """

    def __init__(self, underlying, provenance=None):
        self._u = underlying
        self._prov = provenance
        # ic owners whose memory this tensor exposes via torch views must stay
        # alive as long as any derived view does (M2 lifetime lesson: dropping
        # the shim owner frees the ic allocation and views read reused memory)
        self._keep = []

    def _derive(self, underlying):
        """Derived view: shares provenance AND the keepalive list (shared list
        object — pins added later propagate to every view of the region)."""
        t = Tensor(underlying, self._prov)
        t._keep = self._keep
        return t

    # ---- identity --------------------------------------------------------------------
    @property
    def provenance(self):
        return self._prov

    @property
    def is_foreign(self):
        return self._prov is not None

    def data_ptr(self):
        return int(self._u.data_ptr())

    @property
    def nbytes(self):
        return int(self.numel()) * _ITEMSIZE.get(_dtype_name(self.dtype), 0)

    # ---- geometry --------------------------------------------------------------------
    @property
    def dtype(self):
        return _CDtype(self._u.dtype)

    @property
    def device(self):
        return _device(_vendor_device._from_underlying(self._u.device))

    @property
    def shape(self):
        return tuple(int(s) for s in self._u.shape)

    @property
    def strides(self):
        s = self._u.strides
        return tuple(int(x) for x in s) if s is not None else None

    @property
    def ndim(self):
        return int(self._u.ndim)

    def numel(self):
        return int(self._u.numel())

    def size(self, dim=None):
        return self.shape if dim is None else self.shape[dim]

    def stride(self, dim=None):
        return self.strides if dim is None else self.strides[dim]

    def is_contiguous(self):
        return bool(self._u.is_contiguous())

    @property
    def is_cuda(self):
        return self.device.type != "cpu"

    def element_size(self):
        return _ITEMSIZE.get(_dtype_name(self.dtype), 0)

    # ---- the symmetric bridge ----------------------------------------------------------
    def to_torch(self):
        """Zero-copy torch view over this memory (foreign and ic-owned alike)."""
        if self._prov is not None:
            _memory.require_live(self._prov)
        if self.device.type == "cpu":
            return self._cpu_torch_view()
        return to_torch_view(self.data_ptr(), self.shape, self.strides, self.dtype, self.device)

    def _cpu_torch_view(self):
        """Host memory: zero-copy view via numpy/frombuffer.

        The mars torch wheel's DLPack consumer rejects kDLCPU (probe finding),
        so host memory goes through a numpy view (or torch.frombuffer for bf16,
        which numpy cannot represent) + as_strided for non-contiguous layouts.
        """
        import numpy as np
        name = _dtype_name(self.dtype)
        nbytes = self.numel() * self.element_size()
        buf = (ctypes.c_char * nbytes).from_address(self.data_ptr())
        np_dtype = {"float32": np.float32, "float64": np.float64, "float16": np.float16,
                    "int64": np.int64, "int32": np.int32, "int16": np.int16,
                    "int8": np.int8, "uint8": np.uint8}.get(name)
        if np_dtype is not None:
            flat = _torch.from_numpy(np.frombuffer(buf, dtype=np_dtype))
        else:
            flat = _torch.frombuffer(buf, dtype=_torch.bfloat16)
        if self.strides == _c_strides(self.shape) or self.strides is None:
            return flat.reshape(self.shape)
        return _torch.as_strided(flat, self.shape, self.strides)

    def to_numpy(self):
        """Owning host copy (vendor bridge; fp32/int only — bf16 has no numpy bridge)."""
        return infinicore.tensor.Tensor(self._u).to_numpy()

    # ---- views (C-level ops; provenance = the same region record) ------------------------
    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        if -1 in shape:
            # torch semantics: infer exactly one -1 dim from numel
            known = 1
            for s in shape:
                if s != -1:
                    known *= int(s)
            inferred = int(self.numel()) // known
            shape = tuple(inferred if s == -1 else int(s) for s in shape)
        return self._derive(self._u.view(list(shape)))

    def as_strided(self, size, stride):
        return self._derive(self._u.as_strided(list(size), list(stride)))

    def narrow(self, dim, start, length):
        return self._derive(self._u.narrow(int(dim), int(start), int(length)))

    def permute(self, *dims):
        if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
            dims = tuple(dims[0])
        return self._derive(self._u.permute(list(dims)))

    def transpose(self, d0, d1):
        dims = list(range(self.ndim))
        dims[d0], dims[d1] = dims[d1], dims[d0]
        return self.permute(*dims)

    @property
    def T(self):
        return self.transpose(0, 1) if self.ndim == 2 else self.permute(*reversed(range(self.ndim)))

    def squeeze(self, dim=None):
        if dim is None:
            t = self
            for d in range(t.ndim - 1, -1, -1):
                if t.shape[d] == 1:
                    t = t.squeeze(d)
            return t
        return self._derive(self._u.squeeze(int(dim)))

    def unsqueeze(self, dim):
        return self._derive(self._u.unsqueeze(int(dim)))

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        try:
            return self.view(*shape)
        except Exception:
            return self.contiguous().view(*shape)

    def flatten(self, start_dim=0, end_dim=-1):
        nd = self.ndim
        s, e = start_dim % nd, end_dim % nd
        shape = self.shape
        merged = 1
        for i in range(s, e + 1):
            merged *= shape[i]
        return self.view(shape[:s] + (merged,) + shape[e + 1:])

    def contiguous(self):
        if self.is_contiguous():
            return self
        return self._derive(self._u.contiguous())

    def copy_(self, src):
        """ic copy_: self <- src (same device/dtype; the arena append primitive)."""
        src_t = src if isinstance(src, Tensor) else from_torch(src)
        self._u.copy_(src_t._u)
        return self

    # ---- python protocol ----------------------------------------------------------------
    def __len__(self):
        return self.shape[0] if self.ndim else 0

    def item(self):
        return self.to_torch().item()

    def __int__(self):
        return int(self.item())

    def __float__(self):
        return float(self.item())

    def __repr__(self):
        prov = " foreign" if self.is_foreign else ""
        return (f"tensor(shape={self.shape}, dtype={_dtype_name(self.dtype)}, "
                f"device={self.device}{prov})")


# --------------------------------------------------------------------------------------
# constructors (the foreign-handle interface)
# --------------------------------------------------------------------------------------
def from_blob(data_ptr, shape, dtype, device, *, strides=None, holder=None):
    """Wrap raw device memory as a Tensor (zero-copy; no allocation, no copy).

    `holder` (the owning framework object, typically a torch.Tensor) is kept
    alive by the memory service while the region stays registered.
    """
    sdt = _shim_dtype(dtype)
    sdev = _shim_device(device)
    shape = [int(s) for s in shape]
    if strides is not None:
        strides = [int(s) for s in strides]
        raw = C.strided_from_blob(int(data_ptr), shape, strides, _unwrap_dtype(sdt), _unwrap_device(sdev))
    else:
        raw = C.from_blob(int(data_ptr), shape, _unwrap_dtype(sdt), _unwrap_device(sdev))
    prov = None
    if holder is not None:
        n = 1
        for s in shape:
            n *= s
        sh = tuple(shape)
        st = tuple(strides) if strides is not None else _c_strides(sh)
        nbytes = n * _ITEMSIZE.get(_dtype_name(sdt), 0)
        prov = ForeignTensor(data_ptr, nbytes, sdt, sdev, sh, st, holder)
        _memory.register(prov)
    return Tensor(raw, prov)


def from_torch(t):
    """Zero-copy foreign-handle wrap of a torch tensor (shadows the vendor's packing one).

    The torch tensor stays the storage owner; infinitorch reads/writes the same
    bytes. Cross-device moves are the loader's business (M2) — never copies here.
    """
    if not isinstance(t, _torch.Tensor):
        raise TypeError(f"from_torch expects torch.Tensor, got {type(t)}")
    sdev = _device("mars", t.device.index) if t.is_cuda else _device("cpu")
    sdt = _dt.from_torch(t.dtype)
    shape = tuple(int(s) for s in t.shape)
    strides = tuple(int(s) for s in t.stride())
    contig = t.is_contiguous()
    n = 1
    for s in shape:
        n *= s
    prov = ForeignTensor(t.data_ptr(), n * t.element_size(), sdt, sdev, shape,
                         strides if not contig else _c_strides(shape), t)
    _memory.register(prov)
    if contig:
        raw = C.from_blob(int(t.data_ptr()), list(shape), _unwrap_dtype(sdt), _unwrap_device(sdev))
    else:
        raw = C.strided_from_blob(int(t.data_ptr()), list(shape), list(strides),
                                  _unwrap_dtype(sdt), _unwrap_device(sdev))
    return Tensor(raw, prov)


def to_torch(t):
    """Free-function form of Tensor.to_torch (zero-copy, symmetric bridge)."""
    if isinstance(t, _torch.Tensor):
        return t
    return t.to_torch()


def empty(*shape, dtype=None, device=None):
    """ic-owned allocation (NOT zeroed — carried vendor fact; fill before read)."""
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    dt = dtype if dtype is not None else _dt.float32
    if device is None:
        device = _device("mars", _torch.cuda.current_device()) if _torch.cuda.is_available() else _device("cpu")
    # vendor python factories take vendor-level dtype/device objects (C underlyings
    # are only for the C.* pybind surface)
    w = infinicore.empty([int(s) for s in shape], dtype=_shim_dtype(dt), device=_shim_device(device).infinicore)
    return Tensor(w._underlying)


def from_numpy(a, device=None):
    """Copy a host numpy array into ic-owned memory (the one sanctioned copy: host -> ic).

    The vendored from_numpy is host-only; device placement goes through the
    vendor's `to()` (its sanctioned device-transfer path).
    """
    w = infinicore.from_numpy(a)
    if device is not None and _shim_device(device).type != "cpu":
        w = w.to(_shim_device(device).infinicore)
    return Tensor(w._underlying)


# --------------------------------------------------------------------------------------
# native out-variant ops (ic kernels; out is ic-owned unless given)
# --------------------------------------------------------------------------------------
def _pair(a, b):
    ta = a if isinstance(a, Tensor) else from_torch(a)
    tb = b if isinstance(b, Tensor) else from_torch(b)
    return ta, tb


def add(a, b, *, out=None):
    """ic add_ into an ic-owned out; equal-shape operands (broadcast is M2 policy)."""
    ta, tb = _pair(a, b)
    if ta.shape != tb.shape:
        raise ValueError(f"add: shape mismatch {ta.shape} vs {tb.shape} (broadcast is not an M1 op)")
    o = out if out is not None else empty(*ta.shape, dtype=ta.dtype, device=ta.device)
    _cap_retain(ta, tb, o)
    C.add_(o._u, ta._u, tb._u)
    return o


def mul(a, b, *, out=None):
    ta, tb = _pair(a, b)
    if ta.shape != tb.shape:
        raise ValueError(f"mul: shape mismatch {ta.shape} vs {tb.shape}")
    o = out if out is not None else empty(*ta.shape, dtype=ta.dtype, device=ta.device)
    _cap_retain(ta, tb, o)
    C.mul_(o._u, ta._u, tb._u)
    return o


def matmul(a, b, *, alpha=1.0, out=None):
    """ic matmul_ on exact-rank operands: 2D@2D or ND@ND with equal batch dims.

    Ledger finding B1-fork (G-M1, 2026-12-07): the fork build's GEMM drops
    operand strides — it reads every operand as row-major contiguous (verified
    exactly: raw strided result == stride-drop reference, max|d| = 0.0), while
    elementwise kernels are stride-correct. v0's W7 evidence does not reproduce
    on this build. Shim discipline: non-contiguous operands are materialized
    ic-side (one sanctioned copy) before the GEMM.
    """
    ta, tb = _pair(a, b)
    if not ta.is_contiguous():
        ta = ta.contiguous()
    if not tb.is_contiguous():
        tb = tb.contiguous()
    sa, sb = ta.shape, tb.shape
    if len(sb) < 2 or sa[-1] != sb[-2]:
        raise ValueError(f"matmul: incompatible shapes {sa} @ {sb}")
    out_shape = (sa[0], sb[1]) if len(sa) == 2 else sa[:-2] + (sa[-2], sb[-1])
    o = out if out is not None else empty(*out_shape, dtype=ta.dtype, device=ta.device)
    _cap_retain(ta, tb, o)
    C.matmul_(o._u, ta._u, tb._u, float(alpha))
    if o.shape != out_shape:
        raise RuntimeError(f"matmul: shape mismatch, predicted {out_shape}, got {o.shape}")
    return o


def rms_norm(a, weight, eps=1e-6, *, out=None):
    """ic rms_norm_ — 2-D rows x [last] only (carried B5 rule: the mars kernel
    is wrong for ndim != 2; callers reshape)."""
    ta, tw = a if isinstance(a, Tensor) else from_torch(a), weight if isinstance(weight, Tensor) else from_torch(weight)
    if ta.ndim != 2:
        raise ValueError(f"rms_norm: feed 2-D rows (got ndim={ta.ndim}; carried B5 rule)")
    o = out if out is not None else empty(*ta.shape, dtype=ta.dtype, device=ta.device)
    _cap_retain(ta, tw, o)
    C.rms_norm_(o._u, ta._u, tw._u, float(eps))
    return o


def embedding(idx, weight, *, out=None):
    """ic embedding_ — index rows gather; idx foreign int64 handle."""
    ti = idx if isinstance(idx, Tensor) else from_torch(idx)
    tw = weight if isinstance(weight, Tensor) else from_torch(weight)
    shape = tuple(ti.shape) + (tuple(tw.shape)[-1],)
    o = out if out is not None else empty(*shape, dtype=tw.dtype, device=tw.device)
    _cap_retain(ti, tw, o)
    C.embedding_(o._u, ti._u, tw._u)
    return o


def silu_and_mul(a, *, out=None):
    """ic silu_and_mul_ — a = [gate | up] along the last dim -> silu(gate) * up."""
    ta = a if isinstance(a, Tensor) else from_torch(a)
    shape = ta.shape
    o = out if out is not None else empty(*shape[:-1], shape[-1] // 2, dtype=ta.dtype, device=ta.device)
    _cap_retain(ta, o)
    C.silu_and_mul_(o._u, ta._u)
    return o


def tensor(data, *, dtype=None, device=None):
    """torch.tensor-like factory: foreign-handle Tensor over a fresh torch tensor."""
    td = _torch.tensor(data,
                       dtype=None if dtype is None else _dt.to_torch(dtype),
                       device=None if device is None else str(_shim_device(device).torch))
    return from_torch(td)
