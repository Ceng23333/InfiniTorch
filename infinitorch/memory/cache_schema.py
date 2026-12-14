"""infinitorch.memory.cache_schema — the per-layer cache record schema
(DEC-M1, seam 5).

The M8 paged KV pool is GQA-shaped (kvh, head_dim) — it serves every Qwen3
family member unchanged (dense 8B and both MoE targets are 4–8 KV-head GQA).
This module makes that shape DATA so DEC-M4 (DeepSeek-V4 flash: MLA latent +
compressor/indexer state records) generalizes the pool WITHOUT editing the
pool under the serving path.

Qwen3-family identity: cache_schema_from_config produces exactly today's
single kv_gqa record — byte-identical pool geometry (gated in
tests/dec_m1_local_proofs.py, `cache_schema_identity`).

Torch-free (pure stdlib).
"""
from ..ni import ni_raise


class CacheRecord:
    """One per-layer cache record class.

    kind "kv_gqa": kvh x d per token — today's M8PagedKV record.
    kind "paged_blob": fixed-size state bytes per block (DSv4's c4/c128/c4ix
    compressor/indexer caches) — DECLARED here, implemented only in DEC-M4
    from the real DSv4 config/modeling evidence (never invented shapes).
    kind "mla_latent": DEC-M4 — not built here."""

    __slots__ = ("kind", "kvh", "d", "nbytes")

    def __init__(self, kind, kvh=None, d=None, nbytes=None):
        self.kind = kind
        self.kvh = kvh
        self.d = d
        self.nbytes = nbytes

    def as_dict(self):
        return {"kind": self.kind, "kvh": self.kvh, "d": self.d,
                "nbytes": self.nbytes}


class CacheSchema:
    def __init__(self, records):
        self.records = tuple(records)

    def as_dict(self):
        return {"records": [r.as_dict() for r in self.records]}


def cache_schema_from_config(cfg):
    """The schema for a checkpoint config mapping.

    Qwen3 family (dense + MoE): ONE kv_gqa record (num_key_value_heads,
    head_dim) — the identity of today's pool. Anything whose config carries
    non-GQA attention fields (MLA latent dims, indexer state sizes) is
    DECLINED here with the structured signal until DEC-M4 implements the
    record kinds from real evidence."""
    g = lambda k, d=None: getattr(cfg, k, cfg.get(k, d) if isinstance(cfg, dict) else d)  # noqa: E731
    kvh = int(g("num_key_value_heads", 0) or 0)
    H = int(g("hidden_size", 0) or 0)
    HQ = int(g("num_attention_heads", 0) or 0)
    hd = g("head_dim")
    hd = int(hd) if hd else (H // HQ if HQ else 0)
    if kvh <= 0 or hd <= 0:
        ni_raise("cache-schema", "gqa", kind="cache",
                 reason="config lacks GQA cache geometry (num_key_value_heads/"
                        "head_dim)",
                 hint="only the Qwen3 family (dense + MoE) has a schema today; "
                      "MLA/state-bearing models are DEC-M4 (re-derived from "
                      "the real modeling file, never invented here)",
                 detail=f"model_type={cfg.get('model_type')!r}")
    mla_markers = ("kv_lora_rank", "q_lora_rank", "qk_rope_head_dim",
                   "v_head_dim", "index_n_heads", "index_head_dim",
                   "compress_ratios")
    if any(k in cfg for k in mla_markers):
        ni_raise("cache-schema", "mla_state", kind="cache",
                 reason="MLA/state cache fields present but no implemented "
                        "record kinds",
                 hint="DEC-M4 derives the record set from the checkpoint's "
                      "modeling file + the native deepseek_v4_ops evidence "
                      "(c4/c128/c4ix paged pools, compressor/indexer state)",
                 detail=sorted(k for k in cfg if k in mla_markers))
    return CacheSchema([CacheRecord("kv_gqa", kvh=kvh, d=hd)])
