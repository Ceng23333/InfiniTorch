"""infinitorch v3 graph coordinator — registry / lifecycle / stitch (M4).

The graph-management decoupling from InfiniLM: capture ownership lives in the
shim's coordinator, not in an engine. Design per PROPOSAL-aten-with-graph (S²):
ic segments capture via InfiniRT segmented-graph recording (bitwise
input-tracking proven by the G-M4-1 oracle), torch segments capture via
torch.cuda.graph on hcPytorch (proven on this build with contiguous operands);
both replay on the shared stream (M0 contract), sequential by stream order.

Lifecycle per segment: IDLE -> WARMUP -> CAPTURE -> READY -> (INVALID on error
or shape change -> re-capture). Cancel-on-error is mandatory (carried A7
caveat: a failed capture leaves the recording ACTIVE and poisons the runtime —
`cancel_graph_recording()` in every error path).
"""
import torch as _torch

from infinicore import context as _ctx


IDLE = "IDLE"
WARMUP = "WARMUP"
CAPTURE = "CAPTURE"
READY = "READY"
INVALID = "INVALID"


class IcSegment:
    """A segment of infinicore ops captured into an InfiniRT graph.

    `fn` runs the op sequence over STATIC buffers (fixed addresses, allocated
    and registered before capture; no allocation inside the capture window —
    the ATU rule). Replay re-executes the recorded kernels over the SAME
    buffers: mutate buffer contents between replays and the outputs track
    (proven bitwise, G-M4-1).
    """

    def __init__(self, name, fn, warmup=2):
        self.name = name
        self._fn = fn
        self.warmup = int(warmup)
        self.graph = None
        self.state = IDLE
        self.capture_error = None

    def capture(self):
        self.state = WARMUP
        try:
            for _ in range(self.warmup):
                self._fn()
            _ctx.sync_stream()
            self.state = CAPTURE
            _ctx.start_graph_recording()
            self._fn()
            self.graph = _ctx.stop_graph_recording()
            self.state = READY
            self.capture_error = None
            return self
        except Exception as e:
            # A7 caveat: a failed capture leaves the recording ACTIVE — cancel
            # unconditionally or the runtime is poisoned for the next eager op
            try:
                _ctx.cancel_graph_recording()
            except Exception:
                pass
            self.state = INVALID
            self.graph = None
            self.capture_error = f"{type(e).__name__}: {e}"
            raise

    def replay(self):
        if self.state != READY or self.graph is None:
            raise RuntimeError(f"segment {self.name}: replay in state {self.state}")
        self.graph.run()

    def invalidate(self):
        self.graph = None
        self.state = INVALID


class TorchSegment:
    """A segment of torch ops captured with torch.cuda.graph (hcPytorch).

    Operands must be static and CONTIGUOUS (a transposed-view operand inside
    the capture window mis-shapes on this build — probe finding). Run `fn`
    once eagerly before capture (graph-pool warmup).
    """

    def __init__(self, name, fn, warmup=1, pool=None):
        self.name = name
        self._fn = fn
        self.warmup = int(warmup)
        self.pool = pool            # shared graph-pool handle (multi-graph pattern)
        self.graph = None
        self.state = IDLE
        self.capture_error = None

    def capture(self):
        self.state = WARMUP
        try:
            for _ in range(self.warmup):
                self._fn()
            _torch.cuda.synchronize()
            self.state = CAPTURE
            g = _torch.cuda.CUDAGraph()
            if self.pool is not None:
                with _torch.cuda.graph(g, pool=self.pool):
                    self._fn()
            else:
                with _torch.cuda.graph(g):
                    self._fn()
            self.graph = g
            self.state = READY
            self.capture_error = None
            return self
        except Exception as e:
            self.state = INVALID
            self.graph = None
            self.capture_error = f"{type(e).__name__}: {e}"
            raise

    def replay(self):
        if self.state != READY or self.graph is None:
            raise RuntimeError(f"segment {self.name}: replay in state {self.state}")
        self.graph.replay()

    def invalidate(self):
        self.graph = None
        self.state = INVALID


class GraphCoordinator:
    """Registry + lifecycle over named segments (ic and torch)."""

    def __init__(self):
        self._segments = {}

    def register(self, name, segment):
        self._segments[name] = segment
        return segment

    def ic(self, name, fn, warmup=2):
        return self.register(name, IcSegment(name, fn, warmup))

    def torch_seg(self, name, fn, warmup=1, pool=None):
        return self.register(name, TorchSegment(name, fn, warmup, pool=pool))

    def get(self, name):
        return self._segments[name]

    def replay(self, *names):
        for n in names:
            self._segments[n].replay()

    def capture(self, *names):
        for n in names:
            self._segments[n].capture()

    def invalidate(self, *names):
        names = names or list(self._segments)
        for n in names:
            self._segments[n].invalidate()

    def states(self):
        return {n: s.state for n, s in self._segments.items()}

    def ready(self):
        return all(s.state == READY for s in self._segments.values())
