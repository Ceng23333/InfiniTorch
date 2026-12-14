"""infinitorch v3 services — cross-stream handle (M2) and graph coordinator (M4).

foreign_stream is the ONLY stream mechanism in v3 (spec §1; carries the M0
F-2 contract): the attach primitive makes the torch current stream and the
infinicore stream the same stream, which is what removes the need for any
sync pair. No sync-policy API exists in v3 (G-M2-3 census: ≤ 2/step, the two
justified sampling/logits syncs).
"""
from .foreign_stream import foreign_stream_attach  # noqa: F401
