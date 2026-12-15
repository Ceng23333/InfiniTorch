"""infinitorch.loader_plan — the checkpoint key grammar as data (DEC-M1, seam 3).

The TP loader (vllm_compat_il.load_tp_weights, base 47df5e16) classifies keys
by module markers set at construction; the GG serve-surface gate
(serve_surface_decline L534-628) classifies the CHECKPOINT INDEX key space to
fail-closed before any device work. This module makes that classification
DATA: one rule table per model kind, consumed by
  * serve_surface_decline (mapped-key set built from the rules — the DEC-M2
    lift extends the table, not the gate's code),
  * the loader verification policy (exhaustive checksum at small tensor
    counts, sampled-strided above — the DEC-M3 36k-tensor class).

Torch-free (pure stdlib + re) — local-proof discipline.
"""
import re


class LoadRule:
    """One checkpoint-key family: regex -> parallel kind + loader dim.

    dim follows infinitorch.dist_plan.LOADER_DIM semantics:
    0 = slice checkpoint ROWS (col kinds), 1 = slice COLUMNS (row kinds),
    None = replicated full copy. transform is the load-time op chain name
    ("identity" today; "split_fused_*"/"dequant_int8_w8" arrive with their
    phases)."""

    __slots__ = ("pattern", "kind", "dim", "transform", "ni_class")

    def __init__(self, pattern, kind, dim, transform="identity", ni_class=""):
        self.pattern = re.compile(pattern)
        self.kind = kind
        self.dim = dim
        self.transform = transform
        self.ni_class = ni_class   # the NI (surface/op) class when unmapped


def _dense_rules():
    R = LoadRule
    K = __import__("infinitorch.dist_plan", fromlist=["ShardKind"]).ShardKind
    L = r"model\.layers\.(\d+)\."
    return (
        R(L + r"self_attn\.(q|k|v)_proj\.weight$", K.COL_LOCAL, 0),
        R(L + r"self_attn\.o_proj\.weight$", K.ROW, 1),
        R(L + r"mlp\.gate_proj\.weight$", K.COL_TOTAL, 0),
        R(L + r"mlp\.up_proj\.weight$", K.COL_TOTAL, 0),
        R(L + r"mlp\.down_proj\.weight$", K.ROW, 1),
        R(L + r"(input_layernorm|post_attention_layernorm)\.weight$",
          K.REPLICATED, None),
        R(L + r"self_attn\.(q|k)_norm\.weight$", K.REPLICATED, None),
        R(r"model\.norm\.weight$", K.REPLICATED, None),
        R(r"model\.embed_tokens\.weight$", K.REPLICATED, None),
        R(r"lm_head\.weight$", K.REPLICATED, None, "identity"),
    )


def _moe_rules():
    """DEC-M2 rows: the classes serve_surface_decline already pre-declares,
    becoming IMPLEMENTED when the MoE paths land (the lift = appending these
    rules to the bundle's table, nothing else)."""
    R = LoadRule
    K = __import__("infinitorch.dist_plan", fromlist=["ShardKind"]).ShardKind
    L = r"model\.layers\.(\d+)\."
    return (
        R(L + r"mlp\.gate\.weight$", K.REPLICATED, None),            # router
        R(L + r"mlp\.experts\.(\d+)\.gate_proj\.weight$",
          K.EXPERT_COL_TOTAL, 0),
        R(L + r"mlp\.experts\.(\d+)\.up_proj\.weight$",
          K.EXPERT_COL_TOTAL, 0),
        R(L + r"mlp\.experts\.(\d+)\.down_proj\.weight$", K.EXPERT_ROW, 1),
        R(L + r"mlp\.e_score_correction_bias$", K.REPLICATED, None),
    )


def loader_rules_from_config(cfg, include_moe=False):
    """Rules for a checkpoint config mapping.

    include_moe=False (the DEFAULT, the IMPLEMENTED surface): dense table
    only — a MoE checkpoint keeps failing the serve-surface gate with the
    MoE class report until DEC-M2 lands the MoE paths.
    include_moe=True (the DEC-M2 lift): dense + MoE rows — the gate's mapped
    set grows to the implemented MoE keys by appending rule rows, with no
    further change to the gate's code."""
    g = lambda k, d=None: getattr(cfg, k, cfg.get(k, d) if isinstance(cfg, dict) else d)  # noqa: E731
    E = g("num_experts", None)
    mt = str(g("model_type", "")).lower()
    rules = _dense_rules()
    if include_moe and (E or "moe" in mt):
        rules = rules + _moe_rules()
    return rules


def union_rules():
    """dense + MoE rows regardless of any config — the ADAPTER-PLAN
    vocabulary (adapter_plan.derive classifies any checkpoint against EVERY
    implemented family so a decline enumerates the full known surface)."""
    return _dense_rules() + _moe_rules()


def classify_keys(keys, rules):
    """Classify checkpoint keys. Returns (mapped, unmapped) where mapped is
    {key: LoadRule} (FIRST match wins — order the table most-specific first)
    and unmapped is a {ni_class: [keys]} dict using the same class vocabulary
    serve_surface_decline prints today:
      moe.router/softmax_topk_route, moe.experts/grouped_gemm,
      moe.dispatch/token_expert_scatter_gather, unknown/<leaf>."""
    mapped, unmapped = {}, {}
    for k in keys:
        for r in rules:
            if r.pattern.search(k):
                mapped[k] = r
                break
        else:
            m = __import__("re").match(r"model\.layers\.(\d+)\.mlp\.(.*)", k)
            if m and m.group(2) == "gate.weight":
                cls = "moe.router/softmax_topk_route"
            elif m and m.group(2).startswith("experts."):
                cls = "moe.experts/grouped_gemm"
            elif m:
                cls = "moe.dispatch/token_expert_scatter_gather"
            else:
                cls = "unknown/" + k.rpartition(".")[2]
            unmapped.setdefault(cls, []).append(k)
    return mapped, unmapped


VERIFY_EXHAUSTIVE_MAX = 512   # tensors; above this the checksum is sampled


def verify_policy(n_shard_tensors):
    """(mode, arg): EXHAUSTIVE sha256 reconstruction at small counts (the
    M12/M14 gate verbatim), SAMPLED-STRIDED above (DEC-M3: stride chosen so
    ~512 tensors are checked; the sample rate is recorded in the report)."""
    if n_shard_tensors <= VERIFY_EXHAUSTIVE_MAX:
        return "exhaustive", n_shard_tensors
    stride = max(1, (n_shard_tensors + VERIFY_EXHAUSTIVE_MAX - 1)
                 // VERIFY_EXHAUSTIVE_MAX)
    return "strided", stride


def ni_decline_unmapped(unmapped, *, model_dir=None, cfg=None):
    """The loader-gate fail-closed AS the structured NI signal (DEC-M3).

    classify_keys' unmapped classes ARE the ni op vocabulary (the same class
    names serve_surface_decline prints). One ledger row per class, then
    ShimNotImplemented raised on the dominant class — the decline stays
    fail-closed and gains the ledger record + its own development pointer
    (the missing loader_plan rows; for the quant-scale family, the vendor
    quantized-GEMM ask = the DEC-M3 blocker).

    model_dir/cfg: when given, the exception carries `.adapter_plan`
    (adapter_plan.derive) — the full adapting plan, not only the counts
    (operator goal 2026-12-15: derive the work order from the exception)."""
    import json as _json
    from infinitorch.ni import ni_raise, record
    total = sum(len(v) for v in unmapped.values())
    classes = sorted(unmapped, key=lambda c: (-len(unmapped[c]), c))
    scale_like = any(k.endswith(("weight_scale", "weight_scale_inv", "scales"))
                     for keys in unmapped.values() for k in keys)
    reason = ("%d checkpoint keys match no loader rule — fail-closed at the "
              "loader gate" % total)
    if scale_like:
        reason += ("; quant-scale keys present: the DEC-M3 int8 loader row "
                   "and the vendor W8A16/W8A8 GEMM exposure are the open gates")
    hint = ("extend infinitorch/loader_plan.py rules to consume the unmapped "
            "classes (DEC-M3: per-expert/per-channel int8 scale keys ride the "
            "W8 row); the int8 serving surface is the vendor ask "
            "(profile/wd_handoff_dec_m3/) — never hand-build the kernel (R-G)")
    detail = _json.dumps({c: len(unmapped[c]) for c in classes})
    for cls in classes[1:]:
        record("loader", cls, kind="feature", reason=reason, hint=hint,
               detail=detail)
    sample = sorted(unmapped[classes[0]])[:4]
    plan = None
    if model_dir is not None:
        try:
            from infinitorch.adapter_plan import derive
            plan = derive(model_dir, cfg, kind=None, recognized=True,
                          pre_unmapped=unmapped)
            detail = (detail + " sample=" + _json.dumps(sample))[:1200] \
                + " adapter_plan=on-exception(.adapter_plan)"
        except Exception as e:      # the decline must never lose to the plan
            detail = (detail + " sample=" + _json.dumps(sample))[:1500] \
                + " adapter_plan_error=%r" % (e,)
    else:
        detail = (detail + " sample=" + _json.dumps(sample))[:1500]
    ni_raise("loader", classes[0], kind="feature", reason=reason, hint=hint,
             detail=detail, attach=plan)
