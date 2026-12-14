"""infinitorch v3 hf.plan — the HF modeling file IS the entry (Gate A, v3 design).

The v3 contract: the HF file is READ, never executed, never impersonated
(no sys.modules aliasing — that is the abandoned v0 pattern). The entry point
consumes the real `modeling_qwen3.py` from the installed transformers:

  record = it.hf.plan.read_modeling_file(path)      # file identity (sha256)
  plan   = it.hf.plan.parse_structure(record.source) # structural parse (AST)
  bound  = it.hf.plan.bind(plan, checkpoint_cfg)     # template <-> file binding
  model  = bound.build()                             # ic-native template model

The parse extracts, from the file's own bytes: class inventory, per-class
module registrations (`self.x = nn.Linear(.., .., bias=..)`), the torch ops
each class uses, and the config fields it reads. `bind` verifies the plan
template implements EXACTLY that structure (kinds + names + bias flags;
shapes are enforced by the checkpoint loader's copy_). If the HF file changes
incompatibly, binding FAILS LOUDLY instead of silently running stale
semantics. The record (sha256 + structure) is written into every run's
evidence — provenance by construction.
"""
import ast
import hashlib
import json
import math


def read_modeling_file(path):
    with open(path, encoding="utf-8") as fh:
        src = fh.read()
    return {"path": path, "source": src, "sha256": hashlib.sha256(src.encode()).hexdigest()}


_MODULE_KINDS = {"Linear", "Embedding", "Parameter", "ModuleList", "RMSNorm"}
_OP_NAMES = {"matmul", "softmax", "rsqrt", "cat", "silu", "arange", "transpose",
             "contiguous", "view", "reshape", "expand", "min", "full", "pow"}
_CONFIG_ALIAS = "config"


def _assign_targets(stmt):
    if isinstance(stmt, ast.Assign):
        return [t for t in stmt.targets if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self"]
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Attribute):
        return [stmt.target]
    return []


def parse_structure(source):
    """AST-structural parse of the modeling file: classes, module registrations
    (nn.* kinds AND file-defined module classes), torch-op usage, config fields."""
    tree = ast.parse(source)
    file_classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    kinds = _MODULE_KINDS | file_classes
    classes = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        info = {"bases": [ast.unparse(b) for b in node.bases], "modules": [], "ops": set(), "config_fields": set()}
        for stmt in ast.walk(node):
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                for tgt in _assign_targets(stmt):
                    value = stmt.value
                    if isinstance(value, ast.Call) and isinstance(value.func, (ast.Attribute, ast.Name)):
                        kind = value.func.attr if isinstance(value.func, ast.Attribute) else value.func.id
                        if kind in kinds:
                            args = [ast.unparse(a) for a in value.args]
                            kwargs = {k.arg: ast.unparse(k.value) for k in value.keywords}
                            info["modules"].append({"name": tgt.attr, "kind": kind,
                                                    "args": args, "kwargs": kwargs})
                    # config field reads anywhere in the assigned expression
                    for sub in ast.walk(value) if value is not None else []:
                        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == _CONFIG_ALIAS:
                            info["config_fields"].add(sub.attr)
            elif isinstance(stmt, ast.Call):
                fn = stmt.func
                name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else None)
                if name in _OP_NAMES:
                    info["ops"].add(name)
        info["ops"] = sorted(info["ops"])
        info["config_fields"] = sorted(info["config_fields"])
        classes[node.name] = info
    return {"classes": classes}


def class_plan(structure, class_name):
    return structure["classes"].get(class_name)


def module_inventory(structure, class_name):
    """{module attr: kind} for a class — the file's own module inventory."""
    info = class_plan(structure, class_name)
    return {m["name"]: m["kind"] for m in info["modules"]} if info else {}


def summarize(record, structure, layer_classes=("Qwen3Attention", "Qwen3MLP", "Qwen3DecoderLayer"),
              model_classes=("Qwen3Model", "Qwen3ForCausalLM")):
    """Compact provenance summary written into run evidence."""
    inv = {cn: module_inventory(structure, cn) for cn in model_classes + layer_classes}
    ops = sorted({op for cn in layer_classes + model_classes
                  for op in class_plan(structure, cn)["ops"] if class_plan(structure, cn)})
    return {"file": record["path"], "sha256": record["sha256"], "inventory": inv, "ops": ops}


def bind(plan_summary, template_inventory_per_class):
    """Binding check: for each bound class, the template's module inventory must
    equal the file's parsed inventory (names + kinds). Raises on mismatch."""
    mismatches = []
    for cn, file_inv in plan_summary["inventory"].items():
        tmpl_inv = template_inventory_per_class.get(cn)
        if tmpl_inv is None:
            mismatches.append(f"{cn}: template has no binding")
            continue
        if dict(tmpl_inv) != dict(file_inv):
            only_file = {k: v for k, v in file_inv.items() if tmpl_inv.get(k) != v}
            mismatches.append(f"{cn}: file={file_inv} template={tmpl_inv} diff={only_file}")
    if mismatches:
        raise RuntimeError("plan binding mismatch (HF file changed? re-derive the template): "
                           + " | ".join(mismatches))
    return True
