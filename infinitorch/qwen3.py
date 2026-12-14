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

import torch as _torch

from ...nn.modules import Module, ModuleList, Linear, Embedding, RMSNorm
from ...nn.functional import linear as _linear, rms_norm as _rms_norm, embedding as _embedding
from ...tensor import Tensor, from_torch
from ...device import device as _device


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
        out = self.forward(input_ids=ids, past_key_values=past, use_cache=True)
        next_token = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
        generated = [next_token]
        for _ in range(max_new_tokens - 1):
            out = self.forward(input_ids=from_torch(next_token), past_key_values=past, use_cache=True)
            next_token = out.logits.to_torch()[:, -1, :].argmax(-1, keepdim=True)
            generated.append(next_token)
        return _torch.cat([ids] + generated, dim=1)
