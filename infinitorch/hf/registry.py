"""infinitorch.hf.registry — the model-kind registry (DEC-M1, seam 1).

One entry point replaces the engine's direct Qwen3Config/qwen3 imports: read
the checkpoint config, classify the model kind, assemble the bundle (plan
template, vendored model name, plan tables, cache schema, EOS, context
ceiling, capabilities). Unknown kinds keep the structured decline — the ni
contract (infinitorch/ni.py) working as designed; every DEC phase narrows
the declined set only after its gates.

Torch-free: reads JSON, imports only the torch-free seam modules
(dist_plan / loader_plan / cache_schema). The plan template and vendored
model are carried as NAMES; the engine imports them where torch exists.

Dense identity: resolve(<Qwen3-8B dir>).kind == "qwen3" and the bundle's
eos_ids == the engine's _EOS_IDS (151645, 151643) — gated in
tests/dec_m1_local_proofs.py against the real pod config fixture.
"""
import json
import os

from ..ni import ni_raise
from ..dist_plan import tp_plan_from_config          # torch-free
from ..loader_plan import loader_rules_from_config   # torch-free
from ..memory.cache_schema import cache_schema_from_config  # torch-free

# kind -> (plan template module, vendored model module) — imported BY THE
# ENGINE (torch side) from these names; the registry itself never imports.
_TEMPLATES = {
    "qwen3": ("infinitorch.hf.models.qwen3", "vllm_qwen3_model_v3"),
    "qwen3_moe": ("infinitorch.hf.models.qwen3_moe", "vllm_qwen3_moe_model_v3"),
}


def _is_moe(cfg):
    if any(k in cfg for k in ("num_experts", "num_routed_experts",
                              "experts_per_token")):
        return True
    if "moe" in str(cfg.get("model_type", "")).lower():
        return True
    archs = cfg.get("architectures") or [""]
    return str(archs[0]).lower().endswith("moe")


def _eos_ids(model_dir, cfg):
    """The engine's _EOS_IDS comes from generation_config.json eos_token_id
    (int or list), falling back to config.json. Qwen3-8B identity:
    generation eos [151645, 151643] == _EOS_IDS."""
    eos = None
    gen_p = os.path.join(model_dir, "generation_config.json")
    if os.path.exists(gen_p):
        try:
            eos = json.load(open(gen_p)).get("eos_token_id")
        except (OSError, ValueError):
            eos = None
    if eos is None:
        eos = cfg.get("eos_token_id")
    if eos is None:
        return ()
    if isinstance(eos, (list, tuple)):
        return tuple(int(x) for x in eos)
    return (int(eos),)


class ModelBundle:
    """Everything the engine consumes, derived from the checkpoint dir."""

    def __init__(self, kind, model_dir, cfg):
        self.kind = kind
        self.model_dir = model_dir
        self.cfg = cfg
        tmpl, vend = _TEMPLATES[kind]
        self.plan_template = tmpl          # module NAME (engine imports it)
        self.vendored_model = vend         # module NAME for the import flip
        self.hf_modeling_rel = "qwen3/modeling_qwen3.py" if kind == "qwen3" \
            else "qwen3_moe/modeling_qwen3_moe.py"
        self.eos_ids = _eos_ids(model_dir, cfg)
        self.max_ctx = int(cfg.get("max_position_embeddings", 0)) or None
        self.capabilities = frozenset(("moe",) if kind == "qwen3_moe" else ())
        self.tp_plan = tp_plan_from_config(cfg)
        # DEC-M2 LIFT (2026-12-15): the MoE eager path is implemented and
        # parity-proven (moe_math_parity_pod 22/22 vs the real HF classes;
        # vendored model smoke green; the five NI sites closed) — the
        # qwen3_moe bundle's rule table now INCLUDES the MoE rows, so the
        # serve-surface gate accepts MoE checkpoints on the implemented
        # eager path. (History: dense-only until the lift; the captured
        # MoE segB integration is the remaining work item and runs under
        # CAPTURE=0 until it lands.)
        self.loader_rules = loader_rules_from_config(cfg,
                                                     include_moe=True)
        self.cache_schema = cache_schema_from_config(cfg)

    # convenience fields the engine reads today off hf_cfg / literals
    def __getattr__(self, name):     # noqa: C901 — config passthrough only
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self.__dict__:
            return self.__dict__[name]
        return self.cfg.get(name)


def resolve(model_dir):
    """Read config.json, classify the kind, assemble the bundle.

    Unknown kind -> ni_raise("registry", model_type) — the structured
    decline; the engine then routes to serve_surface_decline for the
    checkpoint-key-level report (GPU-silent, fail-closed)."""
    cfg_p = os.path.join(model_dir, "config.json")
    try:
        with open(cfg_p, encoding="utf-8") as fh:
            cfg = json.load(fh)
    except OSError as e:
        ni_raise("registry", "config", kind="config",
                 reason=f"config.json not readable: {e}",
                 hint="pass a HF checkpoint dir with config.json",
                 detail=model_dir)
    mt = str(cfg.get("model_type", ""))
    moe = _is_moe(cfg)
    kind = "qwen3_moe" if moe else ("qwen3" if mt == "qwen3" else None)
    if kind is None:
        ni_raise("registry", mt or "unknown", kind="feature",
                 reason=f"model_type {mt!r} has no implemented shim bundle",
                 hint="implemented kinds: %s; the serving engine declines "
                      "via serve_surface_decline with the per-key report"
                      % ", ".join(sorted(_TEMPLATES)),
                 detail=f"architectures={cfg.get('architectures')}")
    # required config fields for the plan tables — fail STRUCTURED here
    # (never a TypeError deep in dist_plan on a malformed checkpoint)
    missing = [k for k in ("hidden_size", "intermediate_size",
                           "num_attention_heads", "num_key_value_heads",
                           "vocab_size") if cfg.get(k) is None]
    if missing:
        ni_raise("registry", f"{kind}:missing_fields", kind="config",
                 reason=f"checkpoint config lacks required fields: {missing}",
                 hint="the TP plan table derives every shard decision from "
                      "these; a config without them is not a servable "
                      "checkpoint of this kind",
                 detail=model_dir)
    return ModelBundle(kind, model_dir, cfg)
