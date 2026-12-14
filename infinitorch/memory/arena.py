"""infinitorch v3 activation arena — static buffers for captured segments (M4).

The capture contract (PROPOSAL-aten-with-graph step 1): every operand of a
captured segment lives at a FIXED address, allocated and registered before
recording; no allocation may happen inside a capture window (the ATU rule).
The arena pre-allocates named ic-owned buffers once and hands out the same
shim Tensors every time — the fixed addresses the coordinator captures over.
"""
from ..tensor import empty
from . import foreign_register_region as _register_region


class ActivationArena:
    def __init__(self, spec, dtype, device):
        """spec: {name: shape}. Buffers are ic-owned, registered per region."""
        self._bufs = {}
        self._regions = []
        for name, shape in spec.items():
            buf = empty(*shape, dtype=dtype, device=device)
            region = _register_region(buf.data_ptr(), buf.nbytes, holder=buf,
                                      dtype=buf.dtype, device=buf.device,
                                      shape=buf.shape, strides=buf.strides)
            buf._prov = region
            self._regions.append(region)
            self._bufs[name] = buf

    def get(self, name):
        return self._bufs[name]

    def __getitem__(self, name):
        return self._bufs[name]

    def regions(self):
        return list(self._regions)

    def release(self):
        from . import release as _release_region
        for region in self._regions:
            _release_region(region)
        self._regions = []
