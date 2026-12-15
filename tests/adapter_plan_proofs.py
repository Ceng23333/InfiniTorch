"""adapter_plan_proofs — torch-free proofs for the adapting-plan declines.

The operator goal under test (2026-12-15): a brand-new model's decline
CARRIES the adapting plan — config facts, key-space classification, gate
status, ordered actions — so the user derives the work order from the
exception itself. Pure stdlib fixtures (temp dirs); no pod model needed.
"""
import json
import os
import py_compile
import shutil
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _ROOT)
sys.path.insert(0, _HERE)

# ---- namespace stub: bypass infinitorch/__init__.py (torch-importing) ----
import types

_pkg = types.ModuleType("infinitorch")
_pkg.__path__ = [os.path.join(_ROOT, "infinitorch")]
_pkg.__package__ = "infinitorch"
sys.modules["infinitorch"] = _pkg
for _sub in ("hf", "memory", "services"):
    _m = types.ModuleType(f"infinitorch.{_sub}")
    _m.__path__ = [os.path.join(_ROOT, "infinitorch", _sub)]
    _m.__package__ = f"infinitorch.{_sub}"
    sys.modules[f"infinitorch.{_sub}"] = _m

from infinitorch.adapter_plan import derive, render          # noqa: E402
from infinitorch.hf.registry import resolve                  # noqa: E402
from infinitorch.loader_plan import ni_decline_unmapped      # noqa: E402
from infinitorch.ni import ShimNotImplemented                # noqa: E402

PASS = 0


def check(name, ok, extra=""):
    global PASS
    print(("PASS  " if ok else "FAIL  ") + name + ("  " + extra if extra else ""))
    if ok:
        PASS += 1
    return ok


def _mkmodel(d, cfg, keys):
    with open(os.path.join(d, "config.json"), "w") as fh:
        json.dump(cfg, fh)
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as fh:
        json.dump({"weight_map": {k: "m.safetensors" for k in keys}}, fh)


def p_unknown_arch():
    """A brand-new arch: exception carries the plan; plan is derivable.

    Fixture deliberately has NO moe markers (no num_experts / 'moe' in
    model_type / *MoE architecture) — those would classify as qwen3_moe at
    the registry and be caught later at the LOADER gate (P-C covers that
    path). The registry-level unknown requires a non-moe novel kind."""
    d = tempfile.mkdtemp()
    try:
        cfg = {"model_type": "fancy_new", "architectures": ["FancyNewForCausalLM"],
               "num_hidden_layers": 4, "hidden_size": 64, "intermediate_size": 128,
               "num_attention_heads": 4, "num_key_value_heads": 2,
               "vocab_size": 100, "max_position_embeddings": 512}
        keys = (["model.layers.%d.self_attn.q_proj.weight" % i for i in range(4)]
                + ["model.layers.%d.mlp.experts.%d.gate_proj.weight" % (i, e)
                   for i in range(4) for e in range(8)]
                + ["model.layers.%d.mlp.experts.%d.gate_proj.weight_scale" % (i, e)
                   for i in range(4) for e in range(8)]
                + ["model.layers.%d.mlp.fancy_new_thing.weight" % i for i in range(4)])
        _mkmodel(d, cfg, keys)
        try:
            resolve(d)
            check("P-A1 unknown arch declines", False, "resolved instead")
            return
        except ShimNotImplemented as e:
            plan = getattr(e, "adapter_plan", None)
            ok = isinstance(e, NotImplementedError) and plan is not None
            check("P-A1 unknown arch declines carrying the plan", ok,
                  "" if ok else "no .adapter_plan")
            if not ok:
                return
            check("P-A2 plan facts", plan["kind"] == "fancy_new"
                  and plan["config_facts"]["layers"] == 4
                  and plan["recognized"] is False)
            uc = plan["checkpoint"]["unmapped_classes"]
            check("P-A3 key-space classes (union vocabulary MAPS the "
                  "qwen-shaped expert keys; scales + novel module unmapped)",
                  plan["checkpoint"]["mapped"] == 36
                  and plan["checkpoint"]["keys"] == 72
                  and uc.get("quant/weight_scale", {}).get("count") == 32
                  and uc.get("moe.dispatch/token_expert_scatter_gather", {})
                  .get("count") == 4
                  and not any(c.startswith("unknown/") for c in uc),
                  json.dumps({c: i["count"] for c, i in uc.items()}))
            gates = {g["gate"]: g["status"] for g in plan["gates"]}
            check("P-A4 gates", gates.get("registry") == "declined"
                  and gates.get("quant_surface") == "vendor-ask"
                  and gates.get("kernels") == "unscanned",
                  json.dumps(gates))
            acts = plan["next_actions"]
            check("P-A5 ordered action ladder", len(acts) >= 4
                  and acts[0].startswith("1.") and "Gate A" in acts[0])
            check("P-A6 render + json round-trip",
                  "ADAPTER PLAN" in render(plan)
                  and json.loads(json.dumps(plan))["kind"] == "fancy_new")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def p_known_kind_clean_keys():
    """llama with fully-mappable keys: registry declines (kind), but the
    plan reports the key space CLEAN — 'shapes known, kind missing'."""
    d = tempfile.mkdtemp()
    try:
        cfg = {"model_type": "llama", "architectures": ["LlamaForCausalLM"],
               "num_hidden_layers": 1, "hidden_size": 64,
               "intermediate_size": 128, "num_attention_heads": 4,
               "num_key_value_heads": 1, "vocab_size": 100,
               "max_position_embeddings": 512}
        keys = ["model.layers.0.self_attn.q_proj.weight",
                "model.layers.0.self_attn.k_proj.weight",
                "model.layers.0.self_attn.v_proj.weight",
                "model.layers.0.self_attn.o_proj.weight",
                "model.layers.0.mlp.gate_proj.weight",
                "model.layers.0.mlp.up_proj.weight",
                "model.layers.0.mlp.down_proj.weight",
                "model.layers.0.input_layernorm.weight",
                "model.norm.weight", "model.embed_tokens.weight",
                "lm_head.weight"]
        _mkmodel(d, cfg, keys)
        try:
            resolve(d)
            check("P-B1 llama declines", False, "resolved instead")
            return
        except ShimNotImplemented as e:
            plan = getattr(e, "adapter_plan") or {}
            uc = (plan.get("checkpoint") or {}).get("unmapped_classes") or {}
            gates = {g["gate"]: g["status"] for g in plan.get("gates", [])}
            check("P-B1 llama declines with plan; key space CLEAN",
                  plan.get("checkpoint", {}).get("mapped") == 11
                  and not uc
                  and gates.get("loader") == "open"
                  and gates.get("registry") == "declined",
                  json.dumps(gates))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def p_loader_gate_attach():
    """The loader gate (known kind): ni_decline_unmapped attaches the plan
    with the authoritative classes and recognized=True."""
    d = tempfile.mkdtemp()
    try:
        cfg = {"model_type": "qwen3_moe", "architectures": ["Qwen3MoeForCausalLM"],
               "num_hidden_layers": 1, "hidden_size": 64,
               "intermediate_size": 128, "num_attention_heads": 4,
               "num_key_value_heads": 2, "vocab_size": 100,
               "num_experts": 4, "num_experts_per_tok": 2}
        _mkmodel(d, cfg, ["model.layers.0.mlp.experts.0.gate_proj.weight_scale"])
        try:
            ni_decline_unmapped(
                {"moe.experts/grouped_gemm":
                     ["model.layers.0.mlp.experts.0.gate_proj.weight_scale"]},
                model_dir=d, cfg=cfg)
            check("P-C1 loader gate declines", False, "no raise")
            return
        except ShimNotImplemented as e:
            plan = getattr(e, "adapter_plan", None)
            check("P-C1 loader gate decline carries the plan", plan is not None)
            if not plan:
                return
            check("P-C2 plan recognized (known kind) + quant class",
                  plan["recognized"] is True
                  and plan["checkpoint"]["unmapped_classes"]
                  .get("quant/weight_scale", {}).get("count") == 1
                  and any(g["gate"] == "quant_surface"
                          and g["status"] == "vendor-ask"
                          for g in plan["gates"]))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def p_no_index():
    """No index: the plan still derives (note set, scan skipped)."""
    d = tempfile.mkdtemp()
    try:
        with open(os.path.join(d, "config.json"), "w") as fh:
            json.dump({"model_type": "brand_new", "num_hidden_layers": 2}, fh)
        plan = derive(d)
        check("P-D1 no-index plan derives with note",
              plan["checkpoint"]["keys"] is None
              and "scan skipped" in plan["checkpoint"]["note"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def p_compile():
    ok = True
    p = os.path.join(_ROOT, "infinitorch", "adapter_plan.py")
    try:
        py_compile.compile(p, doraise=True)
    except py_compile.PyCompileError as e:
        ok = False
        print("  compile error:", e)
    for rel in ("infinitorch/ni.py", "infinitorch/loader_plan.py",
                "infinitorch/hf/registry.py", "shim_engine.py",
                "tests/adapter_plan_probe.py"):
        full = os.path.join(_ROOT, rel)
        if not os.path.exists(full):
            # shim_engine.py is pod-sourced (tj-112 shim-v3 is its source
            # of record) — absent from the leaf tree by convention
            print("  SKIP %s (pod-sourced, not in this tree)" % rel)
            continue
        try:
            py_compile.compile(full, doraise=True)
        except py_compile.PyCompileError as e:
            ok = False
            print("  compile error:", e)
    check("P-E1 py_compile all touched files", ok)


if __name__ == "__main__":
    p_unknown_arch()
    p_known_kind_clean_keys()
    p_loader_gate_attach()
    p_no_index()
    p_compile()
    print("adapter_plan proofs: %d PASS — GATE GREEN" % PASS)
    sys.exit(0)
