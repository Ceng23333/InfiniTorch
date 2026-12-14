"""infinitorch v3 hf.models.qwen3_moe — the MoE plan template (M12).

Mirrors the dense-template pattern (hf/models/qwen3.py): the HF modeling file
is READ, never executed; this template carries the forward semantics and binds
structurally against modeling_qwen3_moe.py (transformers 5.20.2,
sha256 58387f2c...).

M12 contract: every site this template cannot execute with the implemented
surface (IC_NATIVE_OPS + BRIDGE_SANCTIONED_OPS) throws a structured
ShimNotImplemented via ni.ni_raise — never a silent torch fallback, never an
opaque error. The dense parts (attention projections, per-head RMSNorm math,
rotary, eager attention, dense MLP) reuse the implemented paths verbatim; the
MoE-specific pieces (router softmax/top-k, grouped expert GEMMs, token-expert
dispatch) throw with a development pointer each.

Checkpoint shape note (surfaced by the M12 gate): the on-disk Qwen3-30B-A3B
checkpoint stores PER-EXPERT 2-D keys (mlp.experts.{i}.{gate,up,down}_proj),
while this transformers version's file declares FUSED 3-D expert parameters
(gate_up_proj (E, 2I, H) / down_proj (E, H, I)). The reconciliation is part of
the loader work the summary points to.
"""
import os

import torch as _torch

from ...nn.modules import Module, ModuleList, Linear, Embedding, RMSNorm
from ...ni import ni_raise
from .. import plan as _plan

_HF_SHA = ""  # filled by from_modeling_file_moe before any forward


def _sha():
    return _HF_SHA


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
class Qwen3MoeConfig:
    """Mirrors the HF config fields the MoE template consumes."""

    def __init__(self, hidden_size=2048, intermediate_size=6144, moe_intermediate_size=768,
                 num_hidden_layers=48, num_attention_heads=32, num_key_value_heads=4,
                 head_dim=None, vocab_size=151936, max_position_embeddings=262144,
                 rms_norm_eps=1e-6, rope_theta=1000000.0, tie_word_embeddings=False,
                 hidden_act="silu", attention_bias=False, attention_dropout=0.0,
                 num_experts=128, num_experts_per_tok=8, norm_topk_prob=True,
                 decoder_sparse_step=1, mlp_only_layers=None, attn_implementation="eager",
                 pad_token_id=None, rotary_dim=None, layer_types=None, sliding_window=None,
                 **extra):
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim if head_dim is not None else hidden_size // num_attention_heads
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.tie_word_embeddings = tie_word_embeddings
        self.hidden_act = hidden_act
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.norm_topk_prob = norm_topk_prob
        self.decoder_sparse_step = decoder_sparse_step
        self.mlp_only_layers = mlp_only_layers if mlp_only_layers is not None else []
        self._attn_implementation = attn_implementation
        self.pad_token_id = pad_token_id
        self.rotary_dim = rotary_dim
        self.layer_types = layer_types if layer_types is not None else ["full_attention"] * num_hidden_layers
        self.sliding_window = sliding_window
        self.extra = extra


# --------------------------------------------------------------------------------------
# bridge-tier math — REUSED from the dense template (implemented surface)
# --------------------------------------------------------------------------------------
from .qwen3 import (Qwen3RotaryEmbedding, _apply_rotary_pos_emb, _repeat_kv,  # noqa: E402
                    _eager_attention, _causal_mask)


# --------------------------------------------------------------------------------------
# modules (names mirror HF exactly — bind + WATCH lists depend on it)
# --------------------------------------------------------------------------------------
class Qwen3MoeRMSNorm(RMSNorm):
    """Same contract as the dense RMSNorm (ic kernel, 2-D rows). Kind-equiv'd
    to the file's Qwen3MoeRMSNorm at bind time."""


class Qwen3MoeAttention(Module):
    """Dense attention (Qwen3-family): q/k/v/o + per-head q/k norms — the
    IMPLEMENTED dense template path, verbatim. The file's dropout config field
    is read but inference-eager ignores it (documented, not an NI site)."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.q_proj = Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen3MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3MoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.config = config

    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None):
        input_shape = tuple(hidden_states.shape)[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        q = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_values is not None:
            k, v = past_key_values.update(self.layer_idx, k, v)

        kk = _repeat_kv(k, self.num_key_value_groups)
        vv = _repeat_kv(v, self.num_key_value_groups)
        attn_output = _eager_attention(q, kk, vv, attention_mask, self.scaling, q.to_torch().dtype)

        attn_output = attn_output.reshape(*input_shape, -1)
        return self.o_proj(attn_output)


class Qwen3MoeMLP(Module):
    """Dense MLP (used by non-sparse layers when decoder_sparse_step < 1 or
    mlp_only_layers selects them) — implemented dense path."""

    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = intermediate_size if intermediate_size is not None else config.intermediate_size
        self.gate_proj = Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = Linear(self.intermediate_size, self.hidden_size, bias=False)

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        h = _torch.nn.functional.silu(gate.to_torch()) * up.to_torch()
        return self.down_proj(h if not isinstance(h, _torch.Tensor) else __import__("infinitorch").from_torch(h))


class Qwen3MoeExperts(Module):
    """THE grouped-expert kernel sites (M12 NI — the summary's headline items).

    The file declares fused 3-D parameters; the checkpoint stores per-expert
    2-D tensors. Neither the fused grouped GEMM nor the per-expert loop nor
    the token->expert dispatch exists in the implemented surface yet.
    """

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.intermediate_dim = config.moe_intermediate_size
        self.hidden_dim = config.hidden_size
        self.gate_up_proj = _torch.zeros(config.num_experts, 2 * config.moe_intermediate_size, config.hidden_size)
        self.down_proj = _torch.zeros(config.num_experts, config.hidden_size, config.moe_intermediate_size)

    def forward(self, hidden_by_expert):
        ni_raise(
            "moe.experts", "grouped_gemm_gate_up",
            kind="kernel", cls=type(self).__name__, hf_file_sha=_sha(),
            reason="no grouped/3-D expert GEMM: gate_up_proj is (E, 2I, H) — ic matmul_ is 2-D/ND-equal-batch only",
            hint="either (a) loop E × ic matmul_ per expert on gathered tokens (correctness-first, slow) "
                 "or (b) add a vendored grouped-GEMM kernel (E-batched, ragged token counts per expert); "
                 "checkpoint reconciliation: per-expert 2-D keys -> fused (E, 2I, H) at load",
            detail=f"num_experts={self.num_experts} I={self.intermediate_dim} H={self.hidden_dim}")

    def down(self, expert_hidden):
        """Second expert GEMM: (E, H, I) grouped down-projection — its own site."""
        ni_raise(
            "moe.experts", "grouped_gemm_down",
            kind="kernel", cls=type(self).__name__, hf_file_sha=_sha(),
            reason="grouped down-projection (E, H, I) not implemented",
            hint="same grouped-GEMM family as grouped_gemm_gate_up; second GEMM of the expert FFN",
            detail=f"num_experts={self.num_experts}")


class Qwen3MoeTopKRouter(Module):
    """THE router site (M12 NI): softmax over E logits + top-k + optional
    renorm. Softmax alone is bridge-sanctioned, but the router's fused
    routing (select top-k experts per token, gather their rows, renorm) has
    no implemented path; thrown as one routing feature."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = _torch.zeros(config.num_experts, config.hidden_size)

    def forward(self, x):
        ni_raise(
            "moe.router", "softmax_topk_route",
            kind="feature", cls=type(self).__name__, hf_file_sha=_sha(),
            reason="router = softmax(x @ W^T) -> top-k expert ids + normalized weights per token; "
                   "top-k selection/renorm has no shim path",
            hint="bridge-computable for correctness-first (torch on the zero-copy view; scores are tiny: "
                 "tokens x E) — needs an explicit scatter/dispatch contract with the expert GEMM; "
                 f"norm_topk_prob={self.norm_topk_prob}, top_k={self.top_k}, E={self.num_experts}",
            detail=f"E={self.num_experts} top_k={self.top_k}")


class Qwen3MoeSparseMoeBlock(Module):
    """Token routing + weighted expert combine (the MoE block itself).

    Site order mirrors the HF forward math: router scores -> token->expert
    dispatch -> grouped expert GEMMs -> weighted combine. Each stage raises
    its OWN structured NI site so one collect run enumerates all of them
    (the M12 gate walks the stages with placeholders between sites).
    """

    def __init__(self, config):
        super().__init__()
        self.experts = Qwen3MoeExperts(config)
        self.gate = Qwen3MoeTopKRouter(config)

    def forward(self, x):
        scores = self.gate(x)                    # NI: moe.router/softmax_topk_route
        expert_hidden, weights = self.route(x, scores)   # NI: moe.dispatch/...
        out = self.experts(expert_hidden)        # NI: moe.experts/grouped_gemm_gate_up
        return self.combine(out, weights)        # weighted combine back to token order

    def route(self, x, scores):
        ni_raise(
            "moe.dispatch", "token_expert_scatter_gather",
            kind="feature", cls=type(self).__name__, hf_file_sha=_sha(),
            reason="no token->expert dispatch: grouping tokens by routed expert and the weighted "
                   "combine back to token order are unimplemented",
            hint="index-sort + segment boundaries on the bridge (torch) for correctness-first; "
                 "a fused dispatch kernel is the perf follow-up; combine weights come from the router",
            detail="stages after this site: grouped_gemm_gate_up -> grouped_gemm_down -> combine")

    def combine(self, expert_out, weights):
        ni_raise(
            "moe.dispatch", "weighted_combine",
            kind="feature", cls=type(self).__name__, hf_file_sha=_sha(),
            reason="weighted combine of per-expert outputs back to token order (sum_k w_k * E_k(x)) "
                   "has no implemented path",
            hint="scatter-add on the bridge (torch index_add_) for correctness-first; fused with "
                 "dispatch later",
            detail="consumes router weights and the grouped GEMM outputs")


class Qwen3MoeDecoderLayer(Module):
    """One decoder layer: sparse OR dense MLP by decoder_sparse_step /
    mlp_only_layers (the file assigns ONE of the two to self.mlp)."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = Qwen3MoeAttention(config, layer_idx)
        self.input_layernorm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        sparse = (layer_idx + 1) % max(1, config.decoder_sparse_step) == 0 or layer_idx in config.mlp_only_layers
        self._is_sparse = bool(sparse)
        if sparse:
            self.mlp = Qwen3MoeSparseMoeBlock(config)
        else:
            self.mlp = Qwen3MoeMLP(config, intermediate_size=config.intermediate_size)

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, past_key_values=None):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_embeddings, attention_mask, past_key_values)
        hidden_states = __import__("infinitorch").from_torch(residual.to_torch() + hidden_states.to_torch())

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = __import__("infinitorch").from_torch(residual.to_torch() + hidden_states.to_torch())
        return hidden_states


class Qwen3MoeModel(Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = ModuleList([Qwen3MoeDecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False):
        from ...tensor import to_torch as _to_torch
        it = __import__("infinitorch")
        ids = _to_torch(input_ids) if not isinstance(input_ids, _torch.Tensor) else input_ids
        inputs_embeds = self.embed_tokens(input_ids)
        past_seen = past_key_values.seq_length(0) if past_key_values is not None else 0
        if position_ids is None:
            position_ids = _torch.arange(ids.shape[1], device=ids.device) + past_seen
            position_ids = position_ids.unsqueeze(0)
        q_len = int(ids.shape[1])
        kv_len = past_seen + q_len
        mask = _causal_mask(q_len, kv_len, inputs_embeds.to_torch().dtype, ids.device)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        hidden_states = inputs_embeds
        for layer in self.layers:
            hidden_states = layer(hidden_states, mask, position_embeddings, past_key_values)
        return self.norm(hidden_states)


class CausalLMOutputWithPast:
    def __init__(self, logits=None, past_key_values=None):
        self.logits = logits
        self.past_key_values = past_key_values


class Qwen3MoeForCausalLM(Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Qwen3MoeModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False, **kwargs):
        hidden = self.model(input_ids, attention_mask, position_ids, past_key_values, use_cache)
        logits = self.lm_head(hidden)
        return CausalLMOutputWithPast(logits=logits)


# --------------------------------------------------------------------------------------
# Gate A entry for MoE: read, parse, bind (multiplicity + conditional-attr aware)
# --------------------------------------------------------------------------------------
_KIND_EQUIV_MOE = {"Qwen3MoeRMSNorm": "RMSNorm"}
# file modules the template implements as inline code (semantic equivalent)
_TEMPLATE_COVERS_MOE = {("Qwen3MoeModel", "rotary_emb")}
# conditional attributes: the file assigns ONE of several kinds to the same
# attr (self.mlp = SparseMoeBlock | MLP per decoder_sparse_step). The template
# picks by config; bind asserts the template's kind is among the file's kinds.
_CONDITIONAL_ATTRS = {("Qwen3MoeDecoderLayer", "mlp")}
# non-instantiable file base classes (transformers machinery, not shimmable)
_BIND_SKIP_CLASSES = {"Qwen3MoePreTrainedModel", "Qwen3MoeForSequenceClassification",
                      "Qwen3MoeForTokenClassification", "Qwen3MoeForQuestionAnswering",
                      # param-holder + inline-covered classes: not bound directly (the
                      # dense-template convention — RMSNorm is kind-equiv'd at the
                      # parent, rotary_emb is in _TEMPLATE_COVERS_MOE)
                      "Qwen3MoeRMSNorm", "Qwen3MoeRotaryEmbedding"}


def template_inventory_moe(cfg_like, num_hidden_layers=0):
    """The MoE template's per-class module inventory in the FILE's kind vocabulary."""
    import copy
    cfg0 = copy.copy(cfg_like)
    cfg0.num_hidden_layers = num_hidden_layers
    constructors = {
        "Qwen3MoeAttention": lambda c: Qwen3MoeAttention(c, 0),
        "Qwen3MoeMLP": lambda c: Qwen3MoeMLP(c),
        "Qwen3MoeExperts": lambda c: Qwen3MoeExperts(c),
        "Qwen3MoeTopKRouter": lambda c: Qwen3MoeTopKRouter(c),
        "Qwen3MoeSparseMoeBlock": lambda c: Qwen3MoeSparseMoeBlock(c),
        "Qwen3MoeDecoderLayer": lambda c: Qwen3MoeDecoderLayer(c, 0),
        "Qwen3MoeModel": lambda c: Qwen3MoeModel(c),
        "Qwen3MoeForCausalLM": lambda c: Qwen3MoeForCausalLM(c),
    }
    per_class = {}
    for cls_name, ctor in constructors.items():
        inst = ctor(cfg0)
        inv = {}
        for name, mod in inst._modules.items():
            kind = type(mod).__name__
            inv[name] = _KIND_EQUIV_MOE.get(kind, kind)
        # direct Parameter registrations (Experts/Router hold 3-D buffers as params —
        # the file's kind vocabulary for these is 'Parameter')
        for name in inst._parameters:
            inv.setdefault(name, "Parameter")
        per_class[cls_name] = inv
    return per_class


def bind_moe(file_inv, tmpl_inv):
    """bind() with MoE semantics: conditional attrs accept any of the file's
    kinds for that attr; everything else must match exactly. Raises loudly."""
    mismatches = []
    for cn, file_kinds in file_inv.items():
        if cn in _BIND_SKIP_CLASSES:
            continue
        tmpl = tmpl_inv.get(cn)
        if tmpl is None:
            mismatches.append(f"{cn}: template has no binding")
            continue
        for attr, kinds in file_kinds.items():
            if (cn, attr) in _CONDITIONAL_ATTRS:
                if tmpl.get(attr) not in kinds:
                    mismatches.append(f"{cn}.{attr}: template={tmpl.get(attr)} not in file kinds={sorted(kinds)}")
            else:
                # single-kind attr (or template module missing entirely)
                if tmpl.get(attr) not in kinds:
                    mismatches.append(f"{cn}.{attr}: file={sorted(kinds)} template={tmpl.get(attr)}")
        extra = set(tmpl) - set(file_kinds)
        if extra:
            mismatches.append(f"{cn}: template-only attrs {sorted(extra)}")
    if mismatches:
        raise RuntimeError("plan binding mismatch (HF file changed? re-derive the template): "
                           + " | ".join(mismatches))
    return True


def from_modeling_file_moe(modeling_path, checkpoint_dir, num_hidden_layers=None, device="cuda", **overrides):
    """Gate A entry (MoE): READ the HF modeling file, parse, bind to the MoE
    template, build from the checkpoint config. Sets the provenance sha for
    every NI site. `device` is validated FIRST against the supported surface —
    an unsupported (model, device) pair is declined with the structured
    ShimNotImplemented (surface="device") before any compute (M13 standard
    decline). Returns (model, provenance)."""
    import json as _json
    global _HF_SHA

    from ...ni import require_device
    require_device(device, surface="shim-hf-model")

    record = _plan.read_modeling_file(modeling_path)
    structure = _plan.parse_structure(record["source"])
    summary = _plan.summarize(
        record, structure,
        layer_classes=("Qwen3MoeAttention", "Qwen3MoeMLP", "Qwen3MoeExperts",
                       "Qwen3MoeTopKRouter", "Qwen3MoeSparseMoeBlock", "Qwen3MoeDecoderLayer"),
        model_classes=("Qwen3MoeModel", "Qwen3MoeForCausalLM"))
    _HF_SHA = record["sha256"]

    with open(os.path.join(checkpoint_dir, "config.json"), encoding="utf-8") as fh:
        raw = _json.load(fh)
    layers = num_hidden_layers or raw["num_hidden_layers"]
    cfg = Qwen3MoeConfig(
        hidden_size=raw["hidden_size"], intermediate_size=raw["intermediate_size"],
        moe_intermediate_size=raw.get("moe_intermediate_size", raw["intermediate_size"]),
        num_hidden_layers=layers, num_attention_heads=raw["num_attention_heads"],
        num_key_value_heads=raw["num_key_value_heads"], head_dim=raw.get("head_dim"),
        vocab_size=raw["vocab_size"], max_position_embeddings=raw.get("max_position_embeddings", 40960),
        rms_norm_eps=raw["rms_norm_eps"], rope_theta=raw["rope_theta"],
        tie_word_embeddings=raw.get("tie_word_embeddings", False),
        attention_bias=raw.get("attention_bias", False),
        num_experts=raw["num_experts"], num_experts_per_tok=raw["num_experts_per_tok"],
        norm_topk_prob=raw.get("norm_topk_prob", False),
        decoder_sparse_step=raw.get("decoder_sparse_step", 1),
        mlp_only_layers=raw.get("mlp_only_layers", []),
        attn_implementation="eager", **overrides)

    # file inventory: kinds per attr as MULTISETS (conditional attrs carry >1 kind)
    file_inv = {}
    for cn, info in structure["classes"].items():
        kinds = {}
        for m in info["modules"]:
            k = _KIND_EQUIV_MOE.get(m["kind"], m["kind"])
            kinds.setdefault(m["name"], set()).add(k)
        for (cls_name, attr) in _TEMPLATE_COVERS_MOE:
            if cls_name == cn:
                kinds.pop(attr, None)
        file_inv[cn] = kinds

    tmpl_inv = template_inventory_moe(cfg)
    bind_moe({cn: v for cn, v in file_inv.items() if cn not in _BIND_SKIP_CLASSES}, tmpl_inv)

    model = Qwen3MoeForCausalLM(cfg)
    provenance = {"plan_file": record["path"], "plan_sha256": record["sha256"],
                  "inventory": {cn: {a: sorted(k) for a, k in v.items()} for cn, v in file_inv.items()},
                  "ops": summary["ops"], "config_fields": sorted(
                      {f for cn in summary["inventory"] for f in structure["classes"][cn]["config_fields"]}),
                  "num_hidden_layers": layers}
    return model, provenance
