"""infinitorch.adapter_plan — the decline that carries its own work order.

Operator goal (2026-12-15): when a brand-new model arrives, the shim throws
ShimNotImplemented AND the exception carries what the user needs to DERIVE
THE ADAPTATION PLAN — no second tool run, no guessing:

    exc.adapter_plan = {
      "schema": "adapter-plan-v1",
      "model": <checkpoint dir>,
      "recognized": true|false|null,     # kind known to the registry?
      "kind": <model_type>,
      "config_facts": {...},             # the architecture as the config states it
      "checkpoint": {"keys": N, "mapped": M,
                     "unmapped_classes": {cls: {"count": n, "sample": [...]}},
                     "note": ...},
      "attention_face": "gqa|mha|mla-class candidate|unknown",
      "gates": [{"gate": ..., "status": ..., "need": ...}, ...],
      "next_actions": ["1. ...", "2. ...", ...],   # the ordered adaptation ladder
    }

Torch-free (JSON + the torch-free seam modules only): deriving the plan must
never need torch or weight tensors — the scan reads config.json and the
safetensors INDEX (key NAMES only; no tensors are opened).

Contract discipline unchanged: declines stay fail-closed
(infinitorch.ni.ShimNotImplemented) and the ledger records the per-class
rows (collect-mode runs still enumerate the complete missing surface).
"""
import json
import os

from .ni import ni_raise
from .loader_plan import classify_keys, union_rules

# checkpoint-key suffixes that mark the quantized-weight family (the
# DEC-M3/M4 vendor-ask class — W8A16/W8A8 per-tensor/per-channel scales)
_SCALE_SUFFIXES = ("weight_scale", "weight_scale_inv", "scales",
                   "weight_scale_2", "_scale_inv")


def _config_facts(cfg):
    """The architecture facts the plan tables and gates are derived from."""
    g = lambda k, d=None: cfg.get(k, d)  # noqa: E731
    q, kv = g("num_attention_heads"), g("num_key_value_heads")
    hd = g("head_dim")
    if hd is None and q and g("hidden_size"):
        hd = int(g("hidden_size")) // int(q)
    qc = g("quantization_config") or {}
    rope = g("rope_theta")
    rp = g("rope_parameters") or g("rope_scaling")
    if isinstance(rp, dict) and rp.get("rope_theta") is not None:
        rope = rp.get("rope_theta")
    return {
        "model_type": g("model_type"),
        "architectures": g("architectures"),
        "layers": g("num_hidden_layers"),
        "hidden": g("hidden_size"),
        "intermediate": g("intermediate_size"),
        "heads_q": q,
        "heads_kv": kv,
        "head_dim": hd,
        "vocab": g("vocab_size"),
        "max_ctx": g("max_position_embeddings"),
        "moe": {
            "routed_experts": g("num_experts") or g("n_routed_experts"),
            "shared_experts": g("n_shared_experts"),
            "topk": g("num_experts_per_tok"),
            "moe_intermediate": g("moe_intermediate_size"),
        },
        "quant": {
            "expert_dtype": g("expert_dtype"),
            "quantization_config": qc if isinstance(qc, dict) else {"raw": qc},
        },
        "rope_theta": rope,
    }


def _attention_face_guess(facts):
    """Candidate attention face from config alone — a HINT for the plan, the
    verdict comes from the modeling file at Gate A (never from this guess)."""
    q, kv, hd = facts["heads_q"], facts["heads_kv"], facts["head_dim"]
    if not q or not kv:
        return "unknown"
    if q == kv:
        return "mha"
    if kv == 1 and hd and int(hd) >= 256:
        return "mla-class candidate (kv=1, large head_dim) — confirm at Gate A"
    return "gqa"


def _checkpoint_scan(model_dir):
    """Classify the checkpoint key space against the UNION of implemented
    rule families (dense + MoE). Key names only — never opens tensors."""
    idxp = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.exists(idxp):
        return {"keys": None, "mapped": 0, "unmapped_classes": {},
                "scale_keys": 0,
                "note": "no model.safetensors.index.json — key-space scan "
                        "skipped (single-file or non-safetensors checkpoint)"}
    try:
        with open(idxp, encoding="utf-8") as fh:
            weight_map = json.load(fh).get("weight_map") or {}
    except (OSError, ValueError) as e:
        return {"keys": None, "mapped": 0, "unmapped_classes": {},
                "scale_keys": 0, "note": f"index unreadable: {e}"}
    keys = sorted(weight_map)
    scale_keys = [k for k in keys if k.endswith(_SCALE_SUFFIXES)]
    core = [k for k in keys if k not in set(scale_keys)]
    mapped, unmapped = classify_keys(core, union_rules())
    classes = {}
    if scale_keys:
        classes["quant/weight_scale"] = {
            "count": len(scale_keys),
            "sample": sorted(scale_keys)[:4],
        }
    for cls, ks in unmapped.items():
        classes[cls] = {"count": len(ks), "sample": sorted(ks)[:4]}
    return {"keys": len(keys), "mapped": len(mapped),
            "unmapped_classes": classes, "scale_keys": len(scale_keys),
            "note": ""}


def _gates(scan, facts, recognized):
    """Seam-by-seam status. declined = this exception's gate; unscanned =
    needs artifacts this plan cannot read (modeling file / native reference);
    open = the implemented surface covers it for the known classes."""
    has_unknown = any(c != "quant/weight_scale"
                      for c in scan.get("unmapped_classes") or {})
    has_quant = bool(scan.get("scale_keys")) or \
        (facts.get("quant") or {}).get("expert_dtype")
    moe = facts.get("moe") or {}
    gates = [
        {"gate": "registry", "status": "open" if recognized else "declined",
         "need": "" if recognized else
         "hf/registry.py: kind row (_TEMPLATES) + bundle assembly (Gate A "
         "from_modeling_file) — implemented kinds: qwen3, qwen3_moe "
         "(+ deepseek_v4 recognized-decline)"},
        {"gate": "loader",
         "status": "declined" if (has_unknown or has_quant or
                                  scan.get("keys") is None) else "open",
         "need": "" if not (has_unknown or has_quant) else
         "loader_plan.py: rule rows for the unmapped classes"
         + ("; quant-scale keys ride the W8 row (DEC-M3 int8 class)" if has_quant else "")},
        {"gate": "cache_schema", "status": "unscanned",
         "need": "memory/cache_schema.py: per-layer record schema from the "
                 "modeling file at Gate A (attention face: %s)"
                 % facts.get("attention_face", "unknown")},
        {"gate": "segment_plan", "status": "unscanned",
         "need": "per-layer segment map from the modeling/native "
                 "implementation (the FF-M0 / §15.5 discipline)"},
        {"gate": "kernels", "status": "unscanned",
         "need": "NI-ledger expansion needs the modeling file (or the native "
                 "reference) sha-pinned at Gate A — the DEC-M4 §15.4 pattern"},
    ]
    if has_quant:
        gates.append(
            {"gate": "quant_surface", "status": "vendor-ask",
             "need": "quantized-GEMM exposure through the python bridge "
                     "(WD pattern, profile/wd_handoff_dec_m3/); never "
                     "hand-build the kernel (R-G)"})
    if moe.get("routed_experts"):
        gates.append(
            {"gate": "moe_math", "status": "unscanned",
             "need": "router/dispatch/combine + expert GEMMs as parity units "
                     "vs the modeling file (the DEC-M2 order: math parity "
                     "first, decline lift last)"})
    return gates


def _next_actions(scan, facts, recognized):
    acts = []
    if not recognized:
        acts.append(
            "Pin the semantics source (Gate A): the HF modeling file if "
            "one exists, else the native implementation — sha it and "
            "re-derive the architecture section from it (never invent)")
        acts.append(
            "hf/registry.py: add the kind row (_TEMPLATES + "
            "loader_rules_from_config / cache_schema wiring) or a "
            "recognized-decline row naming the phase (the deepseek_v4 "
            "pattern)")
    else:
        acts.append(
            "The kind is RECOGNIZED — keep the phase row until its gates "
            "pass; the plan template derives from the pinned modeling/"
            "native file (Gate A)")
    if scan.get("keys") is not None:
        if scan.get("unmapped_classes"):
            cls_list = ", ".join(sorted(scan["unmapped_classes"]))
            acts.append(
                "loader_plan.py: append rule rows for: %s (dim/kind per "
                "shape; reconstruction checksum extends to the new keys)"
                % cls_list)
        if scan.get("scale_keys"):
            acts.append(
                "Quant surface: %d scale keys — file the WD vendor ask "
                "for the quantized-GEMM exposure (profile/wd_handoff_dec_m3/ "
                "pattern); loader W8 row consumes the scales"
                % scan["scale_keys"])
    acts.append(
        "Cache-face schema from the attention face (%s); segment map "
        "from the modeling/native implementation; then the DEC-M2-style "
        "ladder: math parity units -> vendored ruleset -> captured "
        "segments -> decline lift" % facts.get("attention_face", "unknown"))
    # sequential numbering — items are conditional, numbers must not skip
    return ["%d. %s" % (i, a) for i, a in enumerate(acts, 1)]


def derive(model_dir, cfg=None, *, kind=None, recognized=None,
           pre_unmapped=None):
    """Build the adapter plan for a checkpoint dir. Torch-free.

    pre_unmapped: the loader gate's own authoritative classification
    ({cls: [keys]}) — used verbatim when the caller already ran it."""
    if cfg is None:
        try:
            with open(os.path.join(model_dir, "config.json"),
                      encoding="utf-8") as fh:
                cfg = json.load(fh)
        except (OSError, ValueError):
            cfg = {}
    facts = _config_facts(cfg)
    facts["attention_face"] = _attention_face_guess(facts)
    if kind is None:
        kind = facts.get("model_type") or "unknown"
    if recognized is None:
        recognized = False
    scan = _checkpoint_scan(model_dir)
    if pre_unmapped is not None:
        classes = {}
        scale = 0
        for cls, ks in sorted(pre_unmapped.items()):
            s = [k for k in ks if k.endswith(_SCALE_SUFFIXES)]
            scale += len(s)
            classes[cls] = {"count": len(ks), "sample": sorted(ks)[:4]}
        if scale:
            classes["quant/weight_scale"] = {
                "count": scale,
                "sample": sorted((k for ks in pre_unmapped.values()
                                  for k in ks
                                  if k.endswith(_SCALE_SUFFIXES)))[:4],
            }
        scan["unmapped_classes"] = classes
        scan["scale_keys"] = scale
    return {
        "schema": "adapter-plan-v1",
        "model": model_dir,
        "recognized": recognized,
        "kind": kind,
        "config_facts": facts,
        "checkpoint": {"keys": scan.get("keys"),
                       "mapped": scan.get("mapped"),
                       "unmapped_classes": scan.get("unmapped_classes") or {},
                       "note": scan.get("note", "")},
        "attention_face": facts["attention_face"],
        "gates": _gates(scan, facts, recognized),
        "next_actions": _next_actions(scan, facts, recognized),
    }


def render(plan):
    """Human-readable text of the plan — what the user reads to adapt."""
    out = []
    out.append("ADAPTER PLAN (%s) — model: %s" % (plan["schema"], plan["model"]))
    out.append("  kind=%r recognized=%r attention_face=%s"
               % (plan["kind"], plan["recognized"], plan["attention_face"]))
    f = plan["config_facts"]
    out.append("  facts: layers=%s hidden=%s heads_q=%s heads_kv=%s head_dim=%s "
               "vocab=%s max_ctx=%s" % (f["layers"], f["hidden"], f["heads_q"],
                                        f["heads_kv"], f["head_dim"],
                                        f["vocab"], f["max_ctx"]))
    m = f["moe"]
    if m.get("routed_experts"):
        out.append("  moe: routed=%s shared=%s topk=%s I_moe=%s"
                   % (m["routed_experts"], m["shared_experts"], m["topk"],
                      m["moe_intermediate"]))
    q = f["quant"]
    if q.get("expert_dtype") or q.get("quantization_config"):
        out.append("  quant: expert_dtype=%s qconfig=%s"
                   % (q["expert_dtype"],
                      json.dumps(q["quantization_config"])[:120]))
    cp = plan["checkpoint"]
    out.append("  checkpoint: keys=%s mapped=%s %s"
               % (cp["keys"], cp["mapped"], cp["note"]))
    for cls, info in sorted((cp["unmapped_classes"] or {}).items()):
        out.append("    unmapped %-42s count=%-7d sample=%s"
                   % (cls, info["count"], info["sample"][:2]))
    out.append("  gates:")
    for g in plan["gates"]:
        out.append("    %-14s %-11s %s" % (g["gate"], g["status"], g["need"]))
    out.append("  next_actions:")
    for a in plan["next_actions"]:
        out.append("    " + a)
    return "\n".join(out)


def decline(surface, op, model_dir, cfg=None, *, recognized=None, kind=None,
            reason="", hint="", detail=""):
    """Derive the plan and raise the structured decline carrying it. The
    ONE raise path for brand-new-arch / recognized-but-unimplemented models."""
    plan = derive(model_dir, cfg, kind=kind, recognized=recognized)
    ni_raise(surface, op, kind="feature", reason=reason, hint=hint,
             detail=detail, attach=plan)
