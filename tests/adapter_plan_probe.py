"""adapter_plan_probe — the user-facing reader of the shim's adapting plan.

Goal (operator, 2026-12-15): when a brand-new model arrives, the shim throws
ShimNotImplemented and the USER DERIVES THE ADAPTING PLAN FROM THE
EXCEPTION. This tool runs the same fail-closed gates torch-free and renders
exc.adapter_plan — the work order.

Usage:
  python tests/adapter_plan_probe.py /path/to/checkpoint            # registry gate
  python tests/adapter_plan_probe.py /path/to/checkpoint --loader   # loader gate
  ... | tee adapter_plan.txt          (append --json for the raw plan)

Torch-free: imports only the seam modules (registry/loader_plan/ni).
Exit 0 = implemented kind, no decline; exit 1 = the structured decline.
"""
import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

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

from infinitorch.hf.registry import resolve              # noqa: E402
from infinitorch.loader_plan import classify_keys        # noqa: E402
from infinitorch.ni import ShimNotImplemented            # noqa: E402


def _read_index(model_dir):
    idxp = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.exists(idxp):
        return None
    with open(idxp, encoding="utf-8") as fh:
        return json.load(fh).get("weight_map") or {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--loader", action="store_true",
                    help="run the loader gate (bundle rules) instead of the "
                         "registry gate")
    ap.add_argument("--json", action="store_true", help="print the raw plan")
    a = ap.parse_args()

    if not a.loader:
        try:
            resolve(a.model)
            print("RESOLVED — implemented kind, no decline:", a.model)
            return 0
        except ShimNotImplemented as e:
            _emit(e)
            return 1

    # --loader: reproduce the engine's loader gate torch-free
    bundle = resolve(a.model)            # raises here for unknown kinds
    weight_map = _read_index(a.model)
    if weight_map is None:
        print("no safetensors index — loader gate skipped")
        return 0
    mapped, unmapped = classify_keys(list(weight_map.keys()),
                                     bundle.loader_rules)
    print("loader gate: %d keys, %d mapped, %d unmapped classes"
          % (len(weight_map), len(mapped), len(unmapped)))
    if not unmapped:
        print("gate would PASS (0 unmapped) — no decline to show")
        return 0
    try:
        from infinitorch.loader_plan import ni_decline_unmapped
        ni_decline_unmapped(unmapped, model_dir=a.model, cfg=bundle.cfg)
    except ShimNotImplemented as e:
        _emit(e)
        return 1
    return 0


def _emit(exc):
    print("ShimNotImplemented:", exc)
    plan = getattr(exc, "adapter_plan", None)
    if plan is None:
        print("(no adapter plan attached)")
        return
    if a_json():
        print(json.dumps(plan, indent=1, ensure_ascii=False))
    else:
        from infinitorch.adapter_plan import render
        print()
        print(render(plan))


def a_json():
    return "--json" in sys.argv


if __name__ == "__main__":
    sys.exit(main())
