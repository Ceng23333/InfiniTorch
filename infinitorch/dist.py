"""infinitorch.dist — the dist lowering table (M13 standard form).

M15 commits the `noop` lowering ONLY: identity collectives for the provider
path's DistConfig surface at tp=1 (the committed M15 regime — REGIME in
vendored_vllm/vllm_compat_il.py). The `il_engine` lowering — the engine's
exposed DistConfig collectives over the M14 _SHARD_PLAN shard semantics —
is M15b, together with the TP4 gates G-C/G-D (both committed gates THERE;
see PLAN-M15-il-provider-ruleset-20261212.md).

Public surface is deliberately tiny: `lower("noop", dist_config)` returns a
NoopCollectives; any other name fails LOUD with the M15b pointer (NI-ledger
style — a recorded decline, never a silent identity).
"""
from __future__ import annotations

__all__ = ["NoopCollectives", "noop", "lower", "LOWERS"]


class NoopCollectives:
    """TP1 identity collectives. Every op returns its input unchanged —
    correct ONLY at world size 1; `tp_size` is asserted, not assumed."""

    tp_size = 1

    def __init__(self, dist_config=None):
        tp = int(getattr(dist_config, "tp_size", 1) or 1)
        if tp != 1:
            raise ValueError(
                f"noop lowering requires tp_size == 1, got {tp} — "
                "TP4 is M15b (`il_engine` lowering), not a noop concern")
        self.dist_config = dist_config

    def rank(self) -> int:
        return 0

    def all_reduce(self, t, op: str = "sum"):
        return t  # identity at TP1

    def all_gather(self, t):
        return [t]  # single rank: the "gathered" list is the tensor itself

    def broadcast(self, t, src: int = 0):
        return t

    def barrier(self) -> None:
        return None


def noop(dist_config=None) -> NoopCollectives:
    """The `noop` lowering (TP1 identity) — committed in M15."""
    return NoopCollectives(dist_config)


LOWERS = {
    "noop": noop,
    # "il_engine": M15b — engine-exposed DistConfig collectives + the M14
    # _SHARD_PLAN shard semantics; lands with gates G-C/G-D (see the plan).
}


def lower(name: str, dist_config=None):
    """Resolve a lowering by name; unknown names decline LOUD (recorded
    decline, NI-ledger style — M15b owns `il_engine`, not this file)."""
    fn = LOWERS.get(name)
    if fn is None:
        raise NotImplementedError(
            f"infinitorch.dist: no lowering {name!r} "
            f"(known: {sorted(LOWERS)}); 'il_engine' is M15b scope "
            "(PLAN-M15: gates G-C/G-D, both committed M15b gates)")
    return fn(dist_config)
