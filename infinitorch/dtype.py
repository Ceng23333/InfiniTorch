# ported: v0 dtype.py (FROZEN snapshot)
"""dtypes: infinicore dtype objects (hashable, comparable) + torch mapping."""
import infinicore
import torch as _torch

float32 = infinicore.float32
float = infinicore.float32
bfloat16 = infinicore.bfloat16
float16 = infinicore.float16
half = infinicore.float16
float64 = infinicore.float64
double = infinicore.float64
int64 = infinicore.int64
long = infinicore.int64
int32 = infinicore.int32
int = infinicore.int32
int16 = infinicore.int16
short = infinicore.int16
int8 = infinicore.int8
uint8 = infinicore.uint8


class _BoolDtype:
    """torch-only dtype (infinicore has no bool); usable only in the torch fallback tier."""
    name = "bool"

    def __repr__(self):
        return "infini_torch.bool"

    def __eq__(self, other):
        return isinstance(other, _BoolDtype) or other is _torch.bool

    def __hash__(self):
        return hash("infini_torch.bool")


bool = _BoolDtype()

# infinicore dtype -> torch dtype
TO_TORCH = {
    infinicore.float32: _torch.float32,
    infinicore.bfloat16: _torch.bfloat16,
    infinicore.float16: _torch.float16,
    infinicore.float64: _torch.float64,
    infinicore.int64: _torch.int64,
    infinicore.int32: _torch.int32,
    infinicore.int16: _torch.int16,
    infinicore.int8: _torch.int8,
    infinicore.uint8: _torch.uint8,
    bool: _torch.bool,
}
FROM_TORCH = {v: k for k, v in TO_TORCH.items()}


def to_torch(dtype):
    if isinstance(dtype, _torch.dtype):
        return dtype
    try:
        return TO_TORCH[dtype]
    except KeyError:
        raise TypeError(f"unsupported dtype: {dtype!r}")


def from_torch(tdtype):
    if not isinstance(tdtype, _torch.dtype):
        return tdtype
    return FROM_TORCH[tdtype]


def is_floating(dtype):
    return to_torch(dtype).is_floating_point
