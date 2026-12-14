"""infinitorch v3 hf.models.qwen3 — the plan template (M2).

The HF file is READ, not executed (v3 pattern): state_dict keys, config fields
and shapes are parsed from it; the forward semantics are carried HERE as a
plan template that mirrors the installed transformers 5.20.2
modeling_qwen3.py eager math op-for-op, and is validated against golden refs.

Dataflow (v3 pattern): activation storage is owned by torch (foreign framework);
every heavy op (GEMM, RMSNorm, embedding) runs as an ic-native kernel on
foreign handles via infinitorch.nn.functional; exact-HF float math (softmax,
rope, mask, silu, residual add, repeat_kv) runs on the zero-copy bridge
(documented per-op below — the fused ic silu_and_mul is an M4 optimization
deliberately NOT taken in M2 to preserve HF-exact rounding).
"""
import math
import os

import torch as _torch

from ...nn.modules import Module, ModuleList, Linear, Embedding, RMSNorm
from ...nn.functional import linear as _linear, rms_norm as _rms_norm, embedding as _embedding
from ...tensor import Tensor, from_torch, empty
from ...device import device as _device


def _env(new, old, default=None):
    """Standard-form env read (M13 naming standard): the INFINITORCH_* name
    wins; the campaign-era name stays as a silent legacy alias."""
    v = os.environ.get(new)
    if v is None:
        v = os.environ.get(old)
    return v if v is not None else default


# --------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------
class Qwen3Config:
    """Mirrors the HF config fields the plan template consumes (tiny-gate superset)."""

    def __init__(self, hidden_size=896, intermediate_size=4864, num_hidden_layers=2,
                 num_attention_heads=8, num_key_value_heads=2, head_dim=None,
                 vocab_size=151936, max_position_embeddings=40960, rms_norm_eps=1e-6,
                 rope_theta=1000000.0, tie_word_embeddings=False, hidden_act="silu",
                 attention_bias=False, attention_dropout=0.0, sliding_window=None,
                 attn_implementation="eager", layer_types=None, pad_token_id=None,
                 rotary_dim=None, **extra):
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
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
        self.sliding_window = sliding_window
        self.rotary_dim = rotary_dim
        self._attn_implementation = attn_implementation
        self.layer_types = layer_types if layer_types is not None else ["full_attention"] * num_hidden_layers
        self.pad_token_id = pad_token_id
        self.extra = extra


# --------------------------------------------------------------------------------------
# bridge-tier math (exact HF float semantics, zero-copy)
# --------------------------------------------------------------------------------------
def _rotate_half(x):
    """HF rotate_half: cat(-x2, x1)."""
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return _torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    qt, kt = q.to_torch(), k.to_torch()
    q_embed = (qt * cos) + (_rotate_half(qt) * sin)
    k_embed = (kt * cos) + (_rotate_half(kt) * sin)
    return from_torch(q_embed), from_torch(k_embed)


def _repeat_kv(t, n_rep):
    """HF repeat_kv: (b, kvh, s, d) -> (b, kvh*n_rep, s, d), expand+reshape."""
    if n_rep == 1:
        return t
    ht = t.to_torch()
    b, kvh, s, d = ht.shape
    return from_torch(ht[:, :, None, :, :].expand(b, kvh, n_rep, s, d).reshape(b, kvh * n_rep, s, d))


def _eager_attention(q, k, v, attention_mask, scaling, dtype):
    """HF eager_attention_forward, op-for-op (softmax in fp32, cast back)."""
    import torch.nn.functional as _F
    qt, kt, vt = q.to_torch(), k.to_torch(), v.to_torch()
    attn_weights = _torch.matmul(qt, kt.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = _F.softmax(attn_weights, dim=-1, dtype=_torch.float32).to(qt.dtype)
    attn_output = _torch.matmul(attn_weights, vt)
    return from_torch(attn_output.transpose(1, 2).contiguous())


def _causal_mask(q_len, kv_len, dtype, device):
    """HF eager causal mask: bottom-right aligned, additive, dtype-min fills."""
    min_val = _torch.finfo(dtype).min
    base = _torch.full((q_len, kv_len), min_val, device=device, dtype=dtype)
    keep = _torch.arange(kv_len, device=device).view(1, -1) <= \
        _torch.arange(kv_len - q_len, kv_len, device=device).view(-1, 1)
    base = base.masked_fill(keep, 0.0)
    return base.unsqueeze(0).unsqueeze(0)


class Qwen3RotaryEmbedding:
    """HF Qwen3RotaryEmbedding: inv_freq cache + per-call cos/sin (scaling=1)."""

    def __init__(self, config):
        self.head_dim = config.head_dim
        self.base = config.rope_theta
        dim = config.rotary_dim if config.rotary_dim is not None else config.head_dim
        self.inv_freq = 1.0 / (self.base ** (_torch.arange(0, dim, 2, dtype=_torch.int64).float() / dim))
        self.attention_scaling = 1.0

    def __call__(self, x, position_ids):
        xt = x.to_torch()
        pos = position_ids if isinstance(position_ids, _torch.Tensor) else position_ids.to_torch()
        freqs = pos[..., None].float() * self.inv_freq.to(device=xt.device, dtype=_torch.float)
        emb = _torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos() * self.attention_scaling
        sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=xt.dtype), sin.to(dtype=xt.dtype)


# --------------------------------------------------------------------------------------
# modules (naming mirrors HF exactly — the WATCH list depends on it)
# --------------------------------------------------------------------------------------
class Qwen3MLP(Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = Linear(config.hidden_size, config.intermediate_size, bias=config.attention_bias)
        self.up_proj = Linear(config.hidden_size, config.intermediate_size, bias=config.attention_bias)
        self.down_proj = Linear(config.intermediate_size, config.hidden_size, bias=config.attention_bias)

    def forward(self, x):
        # HF: down_proj(act_fn(gate_proj(x)) * up_proj(x)); bridge silu+mul for
        # exact rounding (ic fused silu_and_mul deferred to M4, documented)
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        h = _torch.nn.functional.silu(gate.to_torch()) * up.to_torch()
        return self.down_proj(from_torch(h))


class Qwen3Attention(Module):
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
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # head-dim norm, Qwen3-specific
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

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


class Qwen3DecoderLayer(Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Qwen3Attention(config, layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, past_key_values=None):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_embeddings, attention_mask, past_key_values)
        hidden_states = from_torch(residual.to_torch() + hidden_states.to_torch())

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = from_torch(residual.to_torch() + hidden_states.to_torch())
        return hidden_states


class Qwen3Model(Module):
    def __init__(self, config):
        super().__init__()
        self.embed_tokens = Embedding(config.vocab_size, config.hidden_size)
        self.layers = ModuleList([Qwen3DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False):
        ids = input_ids.to_torch() if isinstance(input_ids, Tensor) else input_ids
        inputs_embeds = self.embed_tokens(input_ids)  # module call: captured by differential harnesses
        if _env("INFINITORCH_DEBUG", "IT_DBG"):
            print(f"[dbg-model] ids={tuple(ids.shape)} emb={tuple(inputs_embeds.shape)} "
                  f"past={type(past_key_values).__name__}", flush=True)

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


class Qwen3Cache:
    """Minimal per-layer KV cache (HF DynamicCache.update semantics: cat)."""

    def __init__(self):
        self._k, self._v = {}, {}

    def seq_length(self, layer_idx):
        return int(self._k[layer_idx].shape[2]) if layer_idx in self._k else 0

    def update(self, layer_idx, k, v):
        if layer_idx in self._k:
            k = from_torch(_torch.cat([self._k[layer_idx].to_torch(), k.to_torch()], dim=2))
            v = from_torch(_torch.cat([self._v[layer_idx].to_torch(), v.to_torch()], dim=2))
        self._k[layer_idx], self._v[layer_idx] = k, v
        return k, v


class Qwen3ForCausalLM(Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Qwen3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False, **kwargs):
        hidden = self.model(input_ids, attention_mask, position_ids, past_key_values, use_cache)
        logits = self.lm_head(hidden)  # module call: captured by differential harnesses
        return CausalLMOutputWithPast(logits=logits)

    def generate(self, input_ids, max_new_tokens=16, cache="dynamic", **kwargs):
        """Greedy loop mirroring HF generate: argmax over last-position logits.

        cache="dynamic": per-step cat cache (Qwen3Cache).
        cache="static":  ic-owned arena (StaticKVCache, M3) — append-at-t,
        zero KV allocations per step; identical math (E4/S1 pattern).
        """
        ids = input_ids.to_torch() if isinstance(input_ids, Tensor) else input_ids
        if cache == "static":
            from ...memory import StaticKVCache
            from ...dtype import from_torch as _dtype_from_torch
            pdt = next(self.parameters()).dtype
            past = StaticKVCache(self.config.num_hidden_layers, self.config.num_key_value_heads,
                                 self.config.head_dim,
                                 min(self.config.max_position_embeddings, int(ids.shape[1]) + max_new_tokens),
                                 _dtype_from_torch(pdt), _device("mars", int(ids.device.index or 0)))
        else:
            past = Qwen3Cache()
        try:
            out = self.forward(input_ids=ids, past_key_values=past, use_cache=True)
            next_token = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
            generated = [next_token]
            for _ in range(max_new_tokens - 1):
                out = self.forward(input_ids=from_torch(next_token), past_key_values=past, use_cache=True)
                next_token = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
                generated.append(next_token)
            return _torch.cat([ids] + generated, dim=1)
        finally:
            # per-call caches must not leak: release arena regions even on error
            # (smoke@scale caught this: every generate pinned 2*L arenas forever)
            if hasattr(past, "release"):
                past.release()

# --------------------------------------------------------------------------------------
# Gate A (v3 design): the HF modeling file IS the entry — read, parsed, bound
# --------------------------------------------------------------------------------------
# kind equivalence: file class name -> template class (the template's RMSNorm
# implements the file's Qwen3RMSNorm; both are the same module contract).
_KIND_EQUIV = {"Qwen3RMSNorm": "RMSNorm"}
# file modules the template implements as inline code (semantic equivalent, not a module)
_TEMPLATE_COVERS = {("Qwen3Model", "rotary_emb")}


def template_inventory(cfg_like, num_hidden_layers=0):
    """The template's per-class module inventory in the FILE's kind vocabulary.
    Built with an empty layer stack (cheap) — structure only, not weights."""
    import copy
    cfg0 = copy.copy(cfg_like)
    cfg0.num_hidden_layers = num_hidden_layers
    cfg0.layer_types = ["full_attention"] * 0
    per_class = {}
    constructors = {"Qwen3Attention": lambda c: Qwen3Attention(c, 0),
                    "Qwen3MLP": lambda c: Qwen3MLP(c),
                    "Qwen3DecoderLayer": lambda c: Qwen3DecoderLayer(c, 0),
                    "Qwen3Model": lambda c: Qwen3Model(c),
                    "Qwen3ForCausalLM": lambda c: Qwen3ForCausalLM(c)}
    for cls_name in ("Qwen3Attention", "Qwen3MLP", "Qwen3DecoderLayer", "Qwen3Model", "Qwen3ForCausalLM"):
        inst = constructors[cls_name](cfg0)
        inv = {}
        for name, mod in inst._modules.items():
            kind = type(mod).__name__
            inv[name] = _KIND_EQUIV.get(kind, kind)
        per_class[cls_name] = inv
    return per_class


def from_modeling_file(modeling_path, checkpoint_dir, num_hidden_layers=None, device="cuda", **overrides):
    """Gate A entry (v3): READ the real HF modeling file, parse its structure,
    bind it to the template, and build the ic-native model from the checkpoint
    config. `device` is validated first against the supported surface — an
    unsupported (model, device) pair is declined with the structured
    ShimNotImplemented before any compute (M13 standard decline).
    Returns (model, provenance). Raises loudly on binding mismatch."""
    import json as _json
    from .. import plan as _plan
    from ...ni import require_device

    require_device(device, surface="shim-hf-model")

    record = _plan.read_modeling_file(modeling_path)
    structure = _plan.parse_structure(record["source"])
    summary = _plan.summarize(record, structure)

    with open(os.path.join(checkpoint_dir, "config.json")) as fh:
        raw = _json.load(fh)
    layers = num_hidden_layers or raw["num_hidden_layers"]
    cfg = Qwen3Config(
        hidden_size=raw["hidden_size"], intermediate_size=raw["intermediate_size"],
        num_hidden_layers=layers, num_attention_heads=raw["num_attention_heads"],
        num_key_value_heads=raw["num_key_value_heads"], head_dim=raw.get("head_dim"),
        vocab_size=raw["vocab_size"], max_position_embeddings=raw["max_position_embeddings"],
        rms_norm_eps=raw["rms_norm_eps"], rope_theta=raw["rope_theta"],
        tie_word_embeddings=raw.get("tie_word_embeddings", False),
        attention_bias=raw.get("attention_bias", False),
        attn_implementation="eager", **overrides)

    file_inv = {cn: {k: _KIND_EQUIV.get(v, v) for k, v in inv.items()}
                for cn, inv in summary["inventory"].items()}
    for (cls_name, attr) in _TEMPLATE_COVERS:
        file_inv.get(cls_name, {}).pop(attr, None)
    tmpl_inv = template_inventory(cfg)
    _plan.bind({"inventory": file_inv}, tmpl_inv)

    model = Qwen3ForCausalLM(cfg)
    provenance = {"plan_file": record["path"], "plan_sha256": record["sha256"],
                  "inventory": file_inv, "ops": summary["ops"],
                  "config_fields": sorted({f for cn in summary["inventory"]
                                           for f in structure["classes"][cn]["config_fields"]}),
                  "num_hidden_layers": layers}
    return model, provenance


# --------------------------------------------------------------------------------------
# M4-continued: static-shape captured decode (S^2 dual capture over the M3 arena)
# --------------------------------------------------------------------------------------
import torch as _torch  # real vendor torch (external; safe at module import)


class CapturedStaticDecoder:
    """Fixed-buffer decode over the M3 KV arena: per-layer ic segments
    (projections+norms, o_proj+residual, MLP+residual) and a per-layer torch
    attention segment (padded-KV fixed shapes, per-step mask device-buffer
    updates), captured through the coordinator (S^2 dual capture, shared
    stream). KV append stays eager outside the graphs (E4/S1 — position varies
    per step). Residual adds are ic ops INSIDE the segments (recordable).

    After capture(), step(token_id) runs one decode step as segment replays +
    eager stitch (embed, rope, appends, mask/position updates, lm_head).
    """

    def __init__(self, model, kv_cache, device_index=0):
        from ...services.graph import GraphCoordinator
        from ...services.foreign_stream import foreign_stream_attach
        from ... import dtype as _dt
        from infinicore.lib import _infinicore as _C
        from infinicore import context as _ctx
        import infinitorch as _it

        self._C, self._it, self._dt = _C, _it, _dt
        self.model = model
        self.cfg = c = model.config
        self.cache = kv_cache
        self.max_len = kv_cache.max_seq_len
        foreign_stream_attach()

        L, H, KV, HD = c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.L, self.H, self.KV, self.HD, self.scale = L, H, KV, HD, HD ** -0.5
        self.layers = list(model.model.layers)
        self.dtype = _dt.from_torch(model.model.embed_tokens.weight.dtype)
        self.dev = f"mars:{device_index}"
        self.torch_dev = _torch.device("cuda", device_index)
        self._w = {}

        def W(t):
            if isinstance(t, _it.Tensor):
                return t                      # already an ic handle
            key = id(t)
            if key not in self._w:
                h = _it.from_torch(t)
                # weights are static foreign memory: retain ONCE, before any
                # recording (ic graphs reject unretained foreign operands)
                _ctx.retain_external(h._prov.data, h._prov.nbytes)
                self._w[key] = h
            return self._w[key]

        self._get_w = W

        # ---- global buffers (fixed ic addresses) ----
        self.h = empty(1, c.hidden_size, dtype=self.dtype, device=self.dev)
        self.norm_out = empty(1, c.hidden_size, dtype=self.dtype, device=self.dev)
        self.logits = empty(1, c.vocab_size, dtype=self.dtype, device=self.dev)
        self.tok = empty(1, dtype=_dt.int64, device=self.dev)
        self.hn = self.h.to_torch()
        self.tokv = self.tok.to_torch()

        # ---- torch-side statics (mask/rope slices: replay tracks content updates) ----
        self.cos_step = _torch.zeros(1, 1, 1, HD, device=self.torch_dev, dtype=_torch.bfloat16)
        self.sin_step = _torch.zeros(1, 1, 1, HD, device=self.torch_dev, dtype=_torch.bfloat16)
        self.mask = _torch.zeros(1, 1, 1, self.max_len, device=self.torch_dev, dtype=_torch.bfloat16)
        inv = (1.0 / (c.rope_theta ** (_torch.arange(0, HD, 2, dtype=_torch.int64).float() / HD))).to(self.torch_dev)
        pos = _torch.arange(self.max_len, device=self.torch_dev).float()
        tab = _torch.cat((pos[:, None] * inv[None, :], pos[:, None] * inv[None, :]), -1)
        self.cos_tab = tab.cos().to(_torch.bfloat16)
        self.sin_tab = tab.sin().to(_torch.bfloat16)
        self.cos = self.cos_step
        self.sin = self.sin_step

        # ---- per-layer buffers (fixed ic addresses) ----
        mk = lambda *s: empty(*s, dtype=self.dtype, device=self.dev)  # noqa: E731
        # L4c-qkv A/B switch: IT_QKV_FUSE=1 opts in to the fused qkv GEMV
        # (8B: full bitwise parity, −0.6 ms/tok; 0.6B: token fork — NOT
        # bitwise, see L4c-RESULT). Default OFF keeps bitwise parity at every
        # scale; separate GEMVs remain the record baseline.
        import os as _os
        self._qkv_fuse = _env("INFINITORCH_QKV_FUSE", "IT_QKV_FUSE", "0") == "1"
        self.ln = [mk(1, c.hidden_size) for _ in range(L)]
        if self._qkv_fuse:
            # ONE fused qkv buffer + ONE fused (in,out) weight per layer —
            # 3 GEMVs -> 1 per layer (the L2-noted qkv fusion; weights are pre-
            # concatenated at decode-build time, zero per-step cost). q2/k2/v2
            # become torch views into the fused buffer (fixed addresses).
            self.qkv = [mk(1, (H + 2 * KV) * HD) for _ in range(L)]
        else:
            self.q2 = [mk(1, H * HD) for _ in range(L)]
            self.k2 = [mk(1, KV * HD) for _ in range(L)]
            self.v2 = [mk(1, KV * HD) for _ in range(L)]
        self.q_rope = [mk(1, H, 1, HD) for _ in range(L)]
        self.k_rope = [mk(1, KV, 1, HD) for _ in range(L)]
        self.attn_out = [mk(1, H * HD) for _ in range(L)]
        self.o_out = [mk(1, c.hidden_size) for _ in range(L)]
        self.ln2 = [mk(1, c.hidden_size) for _ in range(L)]
        self.gate = [mk(1, c.intermediate_size) for _ in range(L)]
        self.up = [mk(1, c.intermediate_size) for _ in range(L)]
        self.act = [mk(1, c.intermediate_size) for _ in range(L)]
        self.mlp_out = [mk(1, c.hidden_size) for _ in range(L)]
        if self._qkv_fuse:
            self.q2v = [self.qkv[li].to_torch()[:, : H * HD] for li in range(L)]
            self.k2v = [self.qkv[li].to_torch()[:, H * HD: (H + KV) * HD] for li in range(L)]
            self.v2v = [self.qkv[li].to_torch()[:, (H + KV) * HD:] for li in range(L)]
        else:
            self.q2v = [b.to_torch() for b in self.q2]
            self.k2v = [b.to_torch() for b in self.k2]
            self.v2v = [b.to_torch() for b in self.v2]
        # L4a (rope hygiene, order-preserving; contract per L3-ROOTCAUSE):
        # static rope state staged once — cached per-head weight views (drops
        # 2L per-step ic<->torch wraps) and a negsign table so the rotate pays
        # one swapcat per tensor instead of neg+cat per layer (IEEE sign-flip
        # exactness; bit-parity proven in artifacts/postfix/l4a_probe.json).
        self._HD2 = HD // 2
        self._negsign = _torch.cat(
            (_torch.full((1, 1, 1, self._HD2), -1.0, device=self.torch_dev, dtype=_torch.bfloat16),
             _torch.ones((1, 1, 1, self._HD2), device=self.torch_dev, dtype=_torch.bfloat16)), dim=-1)
        self._wqn_t = [l.self_attn.q_norm.weight for l in self.layers]
        self._wkn_t = [l.self_attn.k_norm.weight for l in self.layers]
        if self._qkv_fuse:
            # L4c-qkv: fused qkv weights (in, out) — concatenated ONCE at build;
            # W() retains the foreign memory for the captured graphs.
            self._wqkv = [W(_torch.cat((l.self_attn.q_proj.weight, l.self_attn.k_proj.weight,
                                        l.self_attn.v_proj.weight), dim=1).contiguous())
                          for l in self.layers]
        else:
            self._wqkv = [[W(l.self_attn.q_proj.weight), W(l.self_attn.k_proj.weight),
                           W(l.self_attn.v_proj.weight)] for l in self.layers]
        # L4b: sin_neg must live at a FIXED address — the captured pre_attn
        # graphs bake this pointer in, so the per-step value is written IN
        # PLACE (the eager form re-created the tensor each step).
        self._sin_neg_buf = _torch.empty(1, 1, 1, HD, device=self.torch_dev, dtype=_torch.bfloat16)

        # ---- coordinator segments (per layer) ----
        self.coord = GraphCoordinator()
        self.graph_pool = _torch.cuda.graph_pool_handle()   # shared pool: multi-graph pattern
        C = _C
        for li, layer in enumerate(self.layers):
            attn = layer.self_attn
            wq, wk, wv, wo = (attn.q_proj.weight, attn.k_proj.weight,
                              attn.v_proj.weight, attn.o_proj.weight)
            wg, wu, wd = (layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight, layer.mlp.down_proj.weight)
            wln, wpln = layer.input_layernorm.weight, layer.post_attention_layernorm.weight
            wemb = model.model.embed_tokens.weight

            def seg_proj(li=li, wln=wln):
                C.rms_norm_(self.ln[li]._u, self.h._u, W(wln)._u, c.rms_norm_eps)
                if self._qkv_fuse:
                    # L4c-qkv: fused qkv GEMV (weights concatenated out-of-step)
                    C.matmul_(self.qkv[li]._u, self.ln[li]._u, self._wqkv[li]._u, 1.0)
                else:
                    wq, wk, wv = self._wqkv[li]
                    C.matmul_(self.q2[li]._u, self.ln[li]._u, wq._u, 1.0)
                    C.matmul_(self.k2[li]._u, self.ln[li]._u, wk._u, 1.0)
                    C.matmul_(self.v2[li]._u, self.ln[li]._u, wv._u, 1.0)

            def seg_o(li=li, wo=wo):
                C.matmul_(self.o_out[li]._u, self.attn_out[li]._u, W(wo)._u, 1.0)
                C.add_(self.h._u, self.h._u, self.o_out[li]._u)   # residual, recorded

            def seg_mlp(li=li, wg=wg, wu=wu, wd=wd, wpln=wpln):
                C.rms_norm_(self.ln2[li]._u, self.h._u, W(wpln)._u, c.rms_norm_eps)
                C.matmul_(self.gate[li]._u, self.ln2[li]._u, W(wg)._u, 1.0)
                C.matmul_(self.up[li]._u, self.ln2[li]._u, W(wu)._u, 1.0)
                C.silu_(self.act[li]._u, self.gate[li]._u)
                C.mul_(self.act[li]._u, self.act[li]._u, self.up[li]._u)
                C.matmul_(self.mlp_out[li]._u, self.act[li]._u, W(wd)._u, 1.0)
                C.add_(self.h._u, self.h._u, self.mlp_out[li]._u)  # residual, recorded

            self.coord.ic(f"proj_{li}", seg_proj)
            self.coord.ic(f"o_{li}", seg_o)
            self.coord.ic(f"mlp_{li}", seg_mlp)

            def attn_seg(li=li, q_rope_ic=self.q_rope[li], k_rope_ic=self.k_rope[li]):
                import torch.nn.functional as F
                # FIX (rope-order defect): q_rope/k_rope are written EAGERLY in
                # step() BEFORE the KV append (position varies per step); this
                # captured segment only does scores/softmax/AV over the padded
                # arena with fixed shapes.
                q_rot = q_rope_ic.to_torch()
                k_rot = k_rope_ic.to_torch()
                # scores against the PADDED ARENA (the eager append has already
                # written position t before this segment replays)
                k_full = self.cache._k[li].to_torch()   # (1, KV, max_len, HD), fixed address
                v_full = self.cache._v[li].to_torch()
                n_rep = self.H // self.KV
                kr = k_full[:, :, None, :, :].expand(1, self.KV, n_rep, self.max_len, self.HD).reshape(1, self.KV * n_rep, self.max_len, self.HD)
                vr = v_full[:, :, None, :, :].expand(1, self.KV, n_rep, self.max_len, self.HD).reshape(1, self.KV * n_rep, self.max_len, self.HD)
                sc = _torch.matmul(q_rot, kr.transpose(2, 3)) * self.scale + self.mask
                p = F.softmax(sc, dim=-1, dtype=_torch.float32).to(q_rot.dtype)
                ao = _torch.matmul(p, vr).transpose(1, 2).contiguous().view(1, self.H * self.HD)
                self.attn_out[li].to_torch().copy_(ao)

            self.coord.torch_seg(f"attn_{li}", attn_seg, pool=self.graph_pool)

            # ---- L4b: captured pre-attention rope segment -----------------
            # The per-layer rope (per-head RMSNorm + L4a fused rotate) moves
            # INTO a captured torch segment replayed between proj_{li} and
            # attn_{li} — L3-contract-compliant (order untouched; proj_li has
            # written q2/k2 at fixed addresses before this replays, and the
            # graph reads see the update). Removes ~2L eager torch op chains
            # per token. The KV append STAYS EAGER: in-graph dynamic-position
            # writes (index_copy_ AND index_put_ with a device index tensor)
            # silently corrupt on this vendor build (probe bisect,
            # artifacts/postfix/l4b_probe_appendonly.json — rope-only variant
            # is bit-exact, append-in-graph is NaN).
            def pre_attn_seg(li=li, q2v=self.q2v[li], k2v=self.k2v[li],
                             wqn=self._wqn_t[li], wkn=self._wkn_t[li],
                             q_rope=self.q_rope[li], k_rope=self.k_rope[li],
                             H=self.H, KV=self.KV, HD=self.HD, cos=self.cos_step,
                             sin_neg=self._sin_neg_buf):
                def rn(x4, w):
                    xf = x4.float()
                    return w * (xf * _torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-06)).to(x4.dtype)
                def rot(x4):
                    x1, x2 = x4[..., :HD // 2], x4[..., HD // 2:]
                    return x4 * cos + _torch.cat((x2, x1), dim=-1) * sin_neg
                q4 = rn(q2v.view(1, H, 1, HD), wqn)
                k4 = rn(k2v.view(1, KV, 1, HD), wkn)
                q_rope.to_torch().copy_(rot(q4))
                k_rope.to_torch().copy_(rot(k4))

            self.coord.torch_seg(f"pre_attn_{li}", pre_attn_seg, pool=self.graph_pool)

        # ---- L4c: captured tail (final norm + lm_head) ----------------------
        # Fixed shapes; replays after the last mlp in stream order (no
        # reorder). Removes the last two eager ic dispatches per token.
        wnorm = self.model.model.norm.weight
        wlm = self.model.lm_head.weight

        def seg_tail():
            C.rms_norm_(self.norm_out._u, self.h._u, W(wnorm)._u, c.rms_norm_eps)
            C.matmul_(self.logits._u, self.norm_out._u, W(wlm)._u, 1.0)

        self.coord.ic("tail", seg_tail)

    def _rotate_fast(self, x4):
        """L4a: x4*cos + rot_half(x4)*sin == x4*cos + swapcat(x4)*sin_neg
        (IEEE sign-flip exactness; halves launches vs the neg+cat form).
        L4b: reads the FIXED _sin_neg_buf address (captured graphs bake it)."""
        h2 = x4.shape[-1] // 2
        x1, x2 = x4[..., :h2], x4[..., h2:]
        return x4 * self.cos + _torch.cat((x2, x1), dim=-1) * self._sin_neg_buf

    @staticmethod
    def _rope_rn(x4, w):
        """Per-head RMSNorm (fp32 math, matching the eager path) — input (1, n, 1, HD)."""
        xf = x4.float()
        return w * (xf * _torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-06)).to(x4.dtype)

    def capture(self):
        self.coord.capture(*[n for n in self.coord._segments if not n.startswith(("attn_", "pre_attn_"))])
        self.coord.capture(*[n for n in self.coord._segments if n.startswith(("attn_", "pre_attn_"))])

    def states(self):
        return self.coord.states()

    def step(self, token_id):
        """One captured decode step; returns the logits shim Tensor (1, vocab)."""
        C, it = self._C, self._it
        self.tokv.fill_(int(token_id))
        C.embedding_(self.h._u, self.tok._u, self._get_w(self.model.model.embed_tokens.weight)._u)
        t = self.cache.seq_length(0)
        self.cos_step.copy_(self.cos_tab[t:t + 1].view(1, 1, 1, self.HD))
        self.sin_step.copy_(self.sin_tab[t:t + 1].view(1, 1, 1, self.HD))
        self.mask[:, :, :, :t + 1] = 0
        self.mask[:, :, :, t + 1:] = _torch.finfo(_torch.bfloat16).min
        # L4b: sin_neg written IN PLACE into the fixed buffer the captured
        # pre_attn graphs read (was: self._sin_neg = sin_step * negsign, a new
        # tensor each step — invisible to a captured graph).
        _torch.mul(self.sin_step, self._negsign, out=self._sin_neg_buf)
        self._cos, self._sin = self.cos_step, self.sin_step
        import os as _os
        from infinicore import context as _ctx
        _dbg = _env("INFINITORCH_DEBUG_STEP", "IT_DBG2")
        for li in range(self.L):
            self.coord.replay(f"proj_{li}")
            # L4b: rope (per-head norm + fused rotate + q_rope/k_rope writes)
            # runs inside the captured pre_attn_{li} segment — between proj_li
            # and the append, honoring the L3 execution-order contract. The
            # KV append STAYS EAGER (in-graph dynamic-position writes corrupt
            # on this vendor build — see the pre_attn_seg comment).
            self.coord.replay(f"pre_attn_{li}")
            # E4/S1: append the current token's k/v BEFORE attention — the
            # captured torch segment reads the padded arena [0..max_len] with
            # the per-step mask admitting [0..t] (append is eager: position
            # varies per step, outside the graphs)
            self.cache.update(li, self.k_rope[li],
                              from_torch(self.v2v[li].view(1, self.KV, 1, self.HD).contiguous()))
            self.coord.replay(f"attn_{li}")
            if _dbg:
                _ctx.sync_stream()
                print(f"[dbg2] L{li} attn_out norm={float(self.attn_out[li].to_torch().float().norm()):.3e} "
                      f"k_rope norm={float(self.k_rope[li].to_torch().float().norm()):.3e} "
                      f"arena norm={float(self.cache.k_view(li).to_torch().float().norm()):.3e}", flush=True)
            self.coord.replay(f"o_{li}")
            if _dbg:
                _ctx.sync_stream()
                print(f"[dbg2] L{li} o_out norm={float(self.o_out[li].to_torch().float().norm()):.3e} "
                      f"h norm={float(self.h.to_torch().float().norm()):.3e}", flush=True)
            self.coord.replay(f"mlp_{li}")
            if _dbg:
                _ctx.sync_stream()
                print(f"[dbg2] L{li} mlp_out norm={float(self.mlp_out[li].to_torch().float().norm()):.3e} "
                      f"h norm={float(self.h.to_torch().float().norm()):.3e}", flush=True)
        # L4c: captured tail replaces the two eager ic calls
        self.coord.replay("tail")
        # FIX: sync the ic stream before returning — torch.cuda.synchronize
        # does not cover ic-side work, so callers read stale logits.
        from infinicore import context as _ctx
        _ctx.sync_stream()
        return self.logits


def rh_t(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return _torch.cat((-x2, x1), dim=-1)
