"""infinitorch.backends — explicit engine backends (M14).

An engine backend is a construction/resource-scoped object with a lifecycle
(attach -> warm -> generate/step -> stats -> release); it is NOT a
`generate(backend=...)` kwarg (operator review: the CP captured path changes
the deployment shape — TP4 sharding, arena sizing, capture-once warm-up —
so it belongs at construction time; `model.generate()` stays untouched).

M13 naming rule: `captured_tp` is the engine name of record; the
campaign-era `cp_tp4` survives ONLY as the legacy import alias below.
"""
from infinitorch.backends import captured_tp  # noqa: F401  (engine of record)

# M13 standard-form mapping table, legacy-alias row: campaign jargon never
# becomes the public API surface; this alias is recorded for historical prose.
cp_tp4 = captured_tp
