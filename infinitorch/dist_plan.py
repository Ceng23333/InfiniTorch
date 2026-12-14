"""infinitorch.dist_plan — the TP shard plan table (DEC-M1, seam 2).

Replaces vllm_compat_il's `_TP_INTER_TOTAL` single-size marker: the row /
col-total / col-local decision for every Linear becomes DATA derived from the
checkpoint config, not a shape-equality against one intermediate size.

Torch-free by design: pure stdlib, so the dense-identity gates run on any
python3 (the DEC-M1 local-proof discipline).

Legacy contract being reproduced VERBATIM (vllm_compat_il.TPLinear L414-445,
fresh base 47df5e16 — CONSTRUCTOR shape conventions per kind):
  down_proj  ROW        constructor receives in = inter_total (TOTAL);
                       local_in = total//tp stored; AR in forward;
                       loader slices checkpoint COLUMNS.
  gate/up    COL_TOTAL  constructor receives out = inter_total (TOTAL);
                       local_out = total//tp stored; no collective;
                       loader slices checkpoint ROWS (total check).
  q/k/v      COL_LOCAL  the model file already divided the heads —
                       constructor receives out = out_total//tp (LOCAL);
                       loader slices checkpoint ROWS with full-total check.
  o_proj     ROW        by class (TPRowParallelLinear), total in passed.
  lm_head    COL_LOCAL  full vocab constructed per rank (replicated math),
                       loader slices rows — same slicing grammar as q/k/v.
"""
import re


class ShardKind:
    """Parallel kinds (loader dim: 0 = checkpoint rows, 1 = checkpoint cols)."""
    COL_LOCAL = "col-local"       # q/k/v, lm_head: constructor sees LOCAL out
    COL_TOTAL = "col"             # gate/up: constructor sees TOTAL out
    ROW = "row"                   # down/o: constructor sees TOTAL in, one AR
    REPLICATED = "replicated"     # norms/embed/router: full copy every rank
    EXPERT_COL_TOTAL = "expert-col"   # DEC-M2: expert gate/up (per-expert 2-D)
    EXPERT_ROW = "expert-row"         # DEC-M2: expert down
    EXPERT_LOCAL = "expert-local"     # DEC-M2 EP variant: whole experts/rank


# loader slice dim per kind (mirror of load_tp_weights: row-kind -> cols)
LOADER_DIM = {ShardKind.COL_LOCAL: 0, ShardKind.COL_TOTAL: 0, ShardKind.ROW: 1,
              ShardKind.REPLICATED: None,
              ShardKind.EXPERT_COL_TOTAL: 0, ShardKind.EXPERT_ROW: 1,
              ShardKind.EXPERT_LOCAL: None}


class TPShardSpec:
    """One linear role's parallel contract.

    total shapes are the CHECKPOINT (full) shapes. `constructed(tp)` is the
    (in, out) pair the TP constructor receives for this role at world size
    tp; `matches(in_f, out_f, tp)` decides whether a constructor call belongs
    to this role; `local(tp)` is the stored shard shape.
    """

    __slots__ = ("role", "kind", "in_total", "out_total", "reduce")

    def __init__(self, role, kind, in_total, out_total, reduce=None):
        self.role = role
        self.kind = kind
        self.in_total = int(in_total)
        self.out_total = int(out_total)
        self.reduce = reduce           # "ar" | None

    def constructed(self, tp):
        if self.kind == ShardKind.COL_LOCAL:
            return self.in_total, self.out_total // tp
        return self.in_total, self.out_total     # ROW / COL_TOTAL / replicated

    def matches(self, in_f, out_f, tp):
        ci, co = self.constructed(tp)
        return int(in_f) == ci and int(out_f) == co

    def local(self, tp):
        """The stored (rank-local) weight shape."""
        if self.kind == ShardKind.ROW:
            return self.out_total, self.in_total // tp
        if self.kind in (ShardKind.COL_TOTAL, ShardKind.COL_LOCAL,
                         ShardKind.EXPERT_COL_TOTAL):
            return self.out_total // tp, self.in_total
        return self.out_total, self.in_total


def tp_plan_from_config(cfg):
    """Build the spec table from a config MAPPING (the checkpoint config.json
    dict or any object exposing the HF fields).

    Dense Qwen3 identity: the table resolves every (in, out) the vendored
    model constructs to EXACTLY the legacy size-equality decisions (gated by
    tests/dec_m1_local_proofs.py, `tp_plan_identity`).

    MoE (DEC-M2): router is REPLICATED (deterministic top-k on every rank —
    no collective); expert gate/up/down get the expert kinds over the
    per-expert 2-D checkpoint keys. The EP variant (expert-local) is a
    recorded DEC-M2 decision, not built here.
    """
    g = lambda k, d=None: getattr(cfg, k, cfg.get(k, d) if isinstance(cfg, dict) else d)  # noqa: E731
    H = int(g("hidden_size"))
    HD = int(g("head_dim") or (H // int(g("num_attention_heads"))))
    HQ = int(g("num_attention_heads"))
    KVH = int(g("num_key_value_heads"))
    I = int(g("intermediate_size"))
    V = int(g("vocab_size"))
    E = g("num_experts", None)
    specs = [
        TPShardSpec("q_proj", ShardKind.COL_LOCAL, H, HQ * HD),
        TPShardSpec("k_proj", ShardKind.COL_LOCAL, H, KVH * HD),
        TPShardSpec("v_proj", ShardKind.COL_LOCAL, H, KVH * HD),
        TPShardSpec("o_proj", ShardKind.ROW, HQ * HD, H, reduce="ar"),
        TPShardSpec("gate_proj", ShardKind.COL_TOTAL, H, I),
        TPShardSpec("up_proj", ShardKind.COL_TOTAL, H, I),
        TPShardSpec("down_proj", ShardKind.ROW, I, H, reduce="ar"),
        # lm_head builds via ParallelLMHead (vllm_compat_v3 stub, NOT the
        # shadowed Linear) and the loader copies it WITHOUT a marker ->
        # replicated full copy (untied 8B: logits identical across ranks).
        TPShardSpec("lm_head", ShardKind.REPLICATED, H, V),
    ]
    if E:
        n_e = int(E)
        i_m = int(g("moe_intermediate_size") or I)
        specs += [
            TPShardSpec("router", ShardKind.REPLICATED, H, n_e),
            # per-expert 2-D checkpoint keys; totals are PER EXPERT
            TPShardSpec("expert_gate_proj", ShardKind.EXPERT_COL_TOTAL, H, i_m),
            TPShardSpec("expert_up_proj", ShardKind.EXPERT_COL_TOTAL, H, i_m),
            TPShardSpec("expert_down_proj", ShardKind.EXPERT_ROW, i_m, H, reduce="ar"),
        ]
    return tuple(specs)


def resolve_linear(specs, in_f, out_f, tp, inter_total):
    """The DEC-M1 decision function. Returns (kind, role) or None.

    Legacy mirror for the identity gate: with the dense table this returns
    the same kind TPLinear's size-equality would pick for every (in, out)
    the model constructs. `inter_total` is the legacy marker — kept as an
    ARGUMENT so the identity test can compare both paths; the caller logs a
    loud DEC_PLAN_MISS when a shape resolves through the fallback."""
    for s in specs:
        if s.matches(in_f, out_f, tp):
            return s.kind, s.role
    if int(in_f) == int(inter_total):
        return ShardKind.ROW, "legacy-down"
    if int(out_f) == int(inter_total):
        return ShardKind.COL_TOTAL, "legacy-gateup"
    return ShardKind.COL_LOCAL, "legacy-qkv"


def plan_hits(specs, constructed, tp, inter_total):
    """Identity gate helper: `constructed` is a list of (in_f, out_f) pairs
    in construction order (the shapes the TP constructors RECEIVE). Returns
    (plan_decisions, legacy_decisions, mismatches); a mismatch row is
    ((in_f, out_f), plan_kind, legacy_kind)."""
    plan, legacy, mism = [], [], []
    for in_f, out_f in constructed:
        pk = resolve_linear(specs, in_f, out_f, tp, inter_total)
        lk = resolve_linear((), in_f, out_f, tp, inter_total)
        plan.append(pk[0] if pk else None)
        legacy.append(lk[0])
        if (pk[0] if pk else None) != lk[0]:
            mism.append(((in_f, out_f), pk[0], lk[0]))
    return plan, legacy, mism


def construction_pairs(cfg, tp):
    """The (in, out) pairs the TPLinear constructors receive, in vendored-model
    construction order (q/k/v pre-divided local; gate/up totals; down total).
    o_proj (TPRowParallelLinear — row by CLASS) and lm_head (ParallelLMHead
    stub, replicated) are NOT TPLinear constructions — excluded. The identity
    test's input, derived from config, not hard-coded per model."""
    g = lambda k, d=None: getattr(cfg, k, cfg.get(k, d) if isinstance(cfg, dict) else d)  # noqa: E731
    H = int(g("hidden_size"))
    HD = int(g("head_dim") or (H // int(g("num_attention_heads"))))
    HQ = int(g("num_attention_heads"))
    KVH = int(g("num_key_value_heads"))
    I = int(g("intermediate_size"))
    pairs = [
        (H, HQ * HD // tp), (H, KVH * HD // tp), (H, KVH * HD // tp),  # q k v
        (H, I), (H, I),                                                # gate up
        (I, H),                                                        # down
    ]
    return pairs
