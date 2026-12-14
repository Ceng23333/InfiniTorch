"""infinitorch.moe — bridge-tier MoE math (DEC-M2, work item 1).

Correctness-first closure of the five NI sites pre-declared in
hf/models/qwen3_moe.py:
  moe.router/softmax_topk_route            -> router_route
  moe.dispatch/token_expert_scatter_gather -> experts_forward_masked (eager)
                                             + route_slots (capture-safe)
  moe.dispatch/weighted_combine            -> inside both forwards
  moe.experts/grouped_gemm_gate_up         -> separate gate/up GEMMs per expert
  moe.experts/grouped_gemm_down            -> down GEMM per expert

Reference math mirrored OP-FOR-OP from the installed transformers
modeling_qwen3_moe.py (pod site-packages, read 2026-12-15):
  router: F.linear(x, W) -> softmax(fp32) -> topk -> renorm (norm_topk_prob)
          -> cast back to logits dtype
  experts: per-hit-expert loop; silu(gate)*up; down; weight-scale; index_add_

TWO execution variants:
  eager  — `router_route` + `experts_forward_masked`: dynamic shapes allowed
           (the eager arm + the parity reference).
  slots  — `route_slots` + `experts_forward_slots`: FIXED-shape, capture-safe
           (device index_select/topk/sort/bmm only; no host loop over experts,
           no .item()/D2H). Decode bs1 exact: exactly top_k expert invocations
           per token, run as per-slot gathered bmm.

Weight layout (the shim's own reconciliation of the M12 checkpoint note):
the on-disk per-expert 2-D keys mlp.experts.{i}.{gate,up,down}_proj stack at
LOAD into 3-D (E, I, H) tensors (gate/up SEPARATE — HF's fused (E, 2I, H) is
its own in-file layout; the math is identical: chunk-after-fused-linear ==
separate linears). TP-per-expert slices dim 1 of gate/up and dim 2 of down;
the module is TP-agnostic (operates on the rank-local shards as given).

Capture discipline (the FF/GG laws): every tensor here is a device tensor at
a fixed address for the captured path; index_select/topk/bmm are graph-safe
on this stack (the FF-M1b per-op bisect proved shim ops capture-faithful);
the caller owns buffer retention — the segment builder passes the retained
statics in, this module allocates nothing persistent.
"""
import torch


def router_route(x, weight, top_k, norm_topk_prob=True):
    """HF Qwen3MoeTopKRouter op-for-op. x (T, H); weight (E, H).
    Returns (logits (T, E), weights (T, K), ids (T, K) int64)."""
    logits = torch.nn.functional.linear(x, weight)
    probs = torch.nn.functional.softmax(logits, dtype=torch.float, dim=-1)
    top_v, top_i = torch.topk(probs, top_k, dim=-1)
    if norm_topk_prob:
        top_v = top_v / top_v.sum(dim=-1, keepdim=True)
    return logits, top_v.to(logits.dtype), top_i


def experts_forward_masked(x, gate_w, up_w, down_w, ids, weights,
                           act_fn=None):
    """Eager per-hit-expert loop (HF Qwen3MoeExperts semantics with the
    shim's separate gate/up layout).

    x (T, H); gate_w/up_w (E, I, H); down_w (E, H, I);
    ids/weights (T, K) from router_route. Returns (T, H)."""
    if act_fn is None:
        act_fn = torch.nn.functional.silu
    T, H = x.shape
    E = gate_w.shape[0]
    out = torch.zeros_like(x)
    # the HF mask construction: one_hot over experts, find (slot, token) hits
    mask = torch.nn.functional.one_hot(ids, num_classes=E + 1)
    mask = mask.permute(2, 1, 0)                      # (E+1, K, T)
    hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
    for e in hit:
        e = e[0]
        if int(e) == E:
            continue
        pos, tok = torch.where(mask[e])
        cur = x[tok]                                  # (n, H)
        g = torch.nn.functional.linear(cur, gate_w[e])
        u = torch.nn.functional.linear(cur, up_w[e])
        h = act_fn(g) * u
        o = torch.nn.functional.linear(h, down_w[e])  # (n, H)
        o = o * weights[tok, pos, None]
        out.index_add_(0, tok, o.to(out.dtype))
    return out


def route_slots(ids, num_experts):
    """Capture-safe slot mapping: (T, K) expert ids -> per-slot expert ids
    (already the (T*K,) identity at bs1; kept as the seam where a batched
    token layout would sort). Returns (slot_ids (K,), order) — bs1 decode
    contract: T == 1, so slot s runs expert ids[0, s] with weight w[0, s]."""
    return ids.reshape(-1), None


def experts_forward_slots(x1, gate_w, up_w, down_w, ids_k, w_k, act_fn=None):
    """CAPTURE-SAFE bs1 expert pass: exactly K = top_k fixed-shape invocations.

    x1 (1, H); gate_w/up_w (E, I, H); down_w (E, H, I);
    ids_k (K,) int64 device; w_k (K,) device. Returns (1, H).

    All ops fixed-shape: index_select gathers each slot's expert weights
    (device indices), bmm runs the K GEMMs as one batched op, the weighted
    combine is an elementwise mul + sum over the fixed K axis. No host
    branch, no dynamic shape, no D2H — capturable end-to-end (the segment
    builder retains the buffers; law: retained statics, device-index all)."""
    if act_fn is None:
        act_fn = torch.nn.functional.silu
    K = ids_k.shape[0]
    wg = gate_w.index_select(0, ids_k)                # (K, I, H)
    wu = up_w.index_select(0, ids_k)                  # (K, I, H)
    wd = down_w.index_select(0, ids_k)                # (K, H, I)
    xs = x1.expand(K, 1, x1.shape[1])                 # (K, 1, H) view
    g = torch.bmm(xs, wg.transpose(1, 2))             # (K, 1, I)
    u = torch.bmm(xs, wu.transpose(1, 2))             # (K, 1, I)
    h = act_fn(g) * u                                 # (K, 1, I)
    o = torch.bmm(h, wd.transpose(1, 2))              # (K, 1, H)
    return (o.squeeze(1) * w_k.reshape(K, 1)).sum(dim=0, keepdim=True)


def moe_block_forward(x, router_w, gate_w, up_w, down_w, top_k,
                      norm_topk_prob=True, captured=False, act_fn=None):
    """The whole sparse FFN block (router + experts + combine) in one call.
    captured=False -> masked eager variant; True -> the bs1 slots variant
    (x must be (1, H)). Returns (T, H) plus (logits, weights, ids) for
    parity instrumentation."""
    logits, w, ids = router_route(x, router_w, top_k, norm_topk_prob)
    if captured:
        slot_ids, _ = route_slots(ids, gate_w.shape[0])
        out = experts_forward_slots(x, gate_w, up_w, down_w, slot_ids,
                                    w.reshape(-1), act_fn)
    else:
        out = experts_forward_masked(x, gate_w, up_w, down_w, ids, w, act_fn)
    return out, logits, w, ids


def stack_expert_weights(ck_gate, ck_up, ck_down):
    """Load-time reconciliation: per-expert 2-D checkpoint tensors (lists of
    (I, H) gate/up and (H, I) down, ordered by expert id) -> contiguous
    3-D (E, I, H) / (E, I, H) / (E, H, I). One-time, outside the step path.
    down needs NO permute: F.linear(h, down_w[e]) wants (H, I) per expert,
    which is already the checkpoint layout."""
    gate_w = torch.stack(ck_gate, dim=0).contiguous()
    up_w = torch.stack(ck_up, dim=0).contiguous()
    down_w = torch.stack(ck_down, dim=0).contiguous()
    return gate_w, up_w, down_w
