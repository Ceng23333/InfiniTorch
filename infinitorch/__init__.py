"""infinitorch v3 — fresh plan-and-execute client (shim v3).

M2 state: handle-first facade skeleton live on top of the M1 tensor core —
nn.modules.Module (torch-shaped, harness-hookable), hf.models.qwen3
plan-template (read-don't-execute; mirrors the installed HF eager math),
oracle, services.foreign_stream (the only stream mechanism).

Pattern (reconstructed spec: notes/MILESTONE-shim-v3-static-kv-20261207.md):
the HF file is read, not executed — state_dict keys, config and shapes are
parsed from it; its forward semantics are carried by the plan template and
validated against golden refs (refs/). The v0 shimming pattern is structurally
absent: no torch-as-primary-storage facade, no per-tensor ownership kwarg, no
sync pairs, no tier ladder (G-M1-3).

Milestones: M1 tensor core ✓ · M2 facade + stream (this) · M3 static-KV arena
(allocator decoupling) · M4 graph coordinator (graph decoupling, F-6) ·
M5 bands/parity · M6 D′.
"""
__version__ = "3.0.0a0.m2"

from . import device, dtype, memory  # ported leaves (M0) + lifetime service (M1)
from . import oracle  # noqa: F401  (differential helpers, M2)
from . import nn  # noqa: F401  (facade skeleton, M2)
from . import services  # noqa: F401  (foreign_stream, M2)
# dtype surface at package level (facade suites use `infinitorch.int64` etc.)
from .dtype import (float32, float64, float16, half, double, bfloat16,  # noqa: F401
                    int64, long, int32, int, int16, short, int8, uint8, bool)
from .tensor import (Tensor, ForeignTensor, from_blob, from_torch, to_torch,  # noqa: F401
                     to_torch_view, empty, from_numpy, tensor, add, mul, matmul,
                     rms_norm, embedding, silu_and_mul)
from .cuda import cuda  # noqa: F401
from .selftest import selftest  # noqa: F401


def reset_coverage():
    raise NotImplementedError(
        "infinitorch v3: the coverage ladder is a v0 mechanism, structurally absent "
        "in v3 (G-M1-3). Suites calling it are pattern-bound to v0 and are not ported.")
