"""infinitorch v3 services.graph — the graph coordinator (M4).

Capture ownership is decoupled from InfiniLM: segments (ic and torch) are
registered, captured, replayed and invalidated through the coordinator; static
buffers come from the memory service; the KV arena (M3) is the fixed-address
substrate. Design vocabulary: PROPOSAL-aten-with-graph (S^2 dual capture,
single-stream stitch), PROPOSAL-graph-management-layer (registry/lifecycle).
"""
from .coordinator import (GraphCoordinator, IcSegment, TorchSegment,  # noqa: F401
                          IDLE, WARMUP, CAPTURE, READY, INVALID)
