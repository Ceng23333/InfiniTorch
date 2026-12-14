"""infinitorch.backends.captured_tp — the CP captured-TP4 path as an
EXPLICIT underlying engine of the infinitorch shim (M14).

Lifecycle (resource-scoped; construction concerns live here, not in a
generate() kwarg):

    from infinitorch.backends import captured_tp
    engine = captured_tp.attach(hf_dir=..., cards=(4, 5, 6, 7), max_len=8192)
    engine.warm(positions=3136)      # capture attention graphs ahead of traffic
    out = engine.generate(input_ids, max_new_tokens=128)
    engine.stats()                   # decode p50, votes, parity
    engine.release()                 # free the 4 cards

Unsupported combinations decline AT ATTACH with the structured
ShimNotImplemented (surface="engine") via ni.require_engine:
  moe x captured_tp, <4 cards, non-dense template, arena overflow.

ADAPTER-ONLY: the math is frozen in vendored_vllm/m9_tp4_captured.py
(CapturedTP4, iter-4 tree, md5-checked at attach) and vendored_vllm/
m9_tp4_model.py (TP4Rank) — this module edits NEITHER. It ports the proven
m11_cp_tp4_server.py cycle (build -> warm -> begin -> eval -> stats) from
the HTTP level into the shim engine object:
  * W2 sharding loader: TP4Rank per-rank shards + reconstruction checksum
    (concat of rank shards == whole checkpoint tensor) + key parity vs the
    checkpoint index (the M12 fused-vs-per-expert lesson applied).
  * W3 plan-binding audit: AST inventory of the HF modeling file vs the
    TP4Rank module-kind plan; drift fails LOUDLY at attach.
  * warm(): span-by-span /admin/warm logic (lazy-build counter must be 0 in
    measured traffic) + parity probes (captured-vs-eager short + at-context).
  * generate(): served step loop (rank-0 decode-loop wall / nsteps),
    cross-rank votes checked every request, parity at context.

F-M9-13: capture state is process-wide (class lock) — ONE engine instance
per process; a second attach declines.
"""
import hashlib
import json
import os
import sys
import threading
import time
import traceback

from infinitorch import ni

# ---- frozen-module resolution (vendored_vllm + tests/m9ccl), same as the
# m11_cp_tp4_server.py shell: the engine binds the WORKTREE files, and the
# provenance check below refuses any other CapturedTP4 resolution. ----
WORKTREE = os.path.abspath(os.path.join(os.path.dirname(
    os.path.abspath(__file__)), "..", ".."))
if not os.path.isdir(os.path.join(WORKTREE, "vendored_vllm")):
    WORKTREE = os.environ.get("SHIM_V3", WORKTREE)
TESTS = os.path.join(WORKTREE, "tests")
VENDORED = os.path.join(WORKTREE, "vendored_vllm")
for p in (VENDORED, TESTS):
    if p not in sys.path:
        sys.path.insert(1 if p == TESTS else 0, p)

FROZEN_MD5 = "961917921f7603809944df17ae1c716c"  # vendored_vllm/m9_tp4_captured.py
FROZEN_REL = "vendored_vllm/m9_tp4_captured.py"
NR = 4
GAT_SPAN = 65            # decode steps per L-capattn build span (frozen module)
DEFAULT_MARGIN = 16
EOS = (151645, 151643)

_ENGINE_LOCK = threading.Lock()
_ENGINE = None           # F-M9-13: one engine per process


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def _p50(v):
    s = sorted(v)
    return s[len(s) // 2] if s else None


# ------------------------------------------------------------------ W3 ----
# The TP4Rank plan (module kinds the shard loader binds), keyed by the HF
# modeling-file inventory. Drift (e.g. a MoE router/expert set appearing in
# the HF class bodies) fails loudly — the v3 "file is the entry" contract.
_TP4RANK_PLAN = {
    "self_attn": {"q_proj", "k_proj", "v_proj", "o_proj",
                  "q_norm", "k_norm"},
    "mlp": {"gate_proj", "up_proj", "down_proj"},
    "layer": {"input_layernorm", "post_attention_layernorm",
              "self_attn", "mlp"},
    "model": {"embed_tokens", "layers", "norm"},
    "top": {"lm_head"},
}


def audit_hf_modeling_file(hf_file):
    """W3 plan-binding audit: AST-parse the HF modeling file, inventory the
    module kinds/names its class bodies allocate, and diff vs _TP4RANK_PLAN.
    Returns the audit dict; raises ni.ShimNotImplemented on drift."""
    import ast
    try:
        src = open(hf_file, encoding="utf-8").read()
    except OSError as e:
        ni.ni_raise("engine.bind_audit", "hf_file", kind="config",
                    reason="HF modeling file not readable: %s" % e,
                    hint="pass hf_file=<modeling_qwen3.py> at attach()")
    tree = ast.parse(src)
    found = {"layer": set(), "self_attn": set(), "mlp": set(),
             "model": set(), "top": set()}

    def attrs_of(node):
        """Module-kind allocations only: self.x = <ClassName>(...) — a class
        instantiation (nn.Linear, Qwen3RMSNorm, Qwen3Attention, ...). Plain
        scalar/config/function attributes are NOT module kinds."""
        out = set()
        for n in ast.walk(node):
            if not isinstance(n, ast.Assign):
                continue
            for t in n.targets:
                if not (isinstance(t, ast.Attribute)
                        and isinstance(t.value, ast.Name)
                        and t.value.id == "self"):
                    continue
                v = n.value
                if not isinstance(v, ast.Call):
                    continue
                f = v.func
                base = f.attr if isinstance(f, ast.Attribute) else (
                    f.id if isinstance(f, ast.Name) else "")
                if base[:1].isupper():
                    out.add(t.attr)
        return out

    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        names = attrs_of(node)
        if node.name.endswith("Attention"):
            found["self_attn"] |= names
        elif node.name.endswith("MLP"):
            found["mlp"] |= names
        elif node.name.endswith("DecoderLayer"):
            found["layer"] |= names
        elif node.name == "Qwen3Model":
            found["model"] |= names
        elif node.name == "Qwen3ForCausalLM":
            found["top"] |= names

    drift = {}
    # known-benign module kinds the TP4Rank plan does not allocate (rope is
    # computed as tables in TP4Rank; caching helpers are not math modules)
    benign = {"rotary_emb", "model"}   # rope tables in TP4Rank; the
    # ForCausalLM->Model holder is flattened away by the rank-shard loader
    for grp, want in _TP4RANK_PLAN.items():
        got = found.get(grp, set()) - benign
        missing = sorted(want - got)
        extra = sorted(got - want)
        if missing or extra:
            drift[grp] = {"missing": missing, "extra": extra}
    audit = {"hf_file": hf_file, "groups": {g: sorted(v) for g, v in found.items()},
             "drift": drift, "ok": not drift}
    if drift:
        ni.ni_raise("engine.bind_audit", "plan_drift", kind="feature",
                    reason="HF modeling file drifted from the TP4Rank plan: %s"
                           % json.dumps(drift),
                    hint="the captured engine binds the dense Qwen3 plan; "
                         "re-audit _TP4RANK_PLAN after any HF file change",
                    detail=hf_file)
    return audit


# ------------------------------------------------------------------ W2 ----
# TP4 shard plan mirror of m9_tp4_model.py (frozen): key-suffix -> concat dim
# for reconstruction. Column-parallel: dim0; row-parallel: dim1; vocab-parallel
# lm_head: dim0; replicated: skipped (identical across ranks).
_SHARD_PLAN = {
    "self_attn.q_proj.weight": 0, "self_attn.k_proj.weight": 0,
    "self_attn.v_proj.weight": 0, "self_attn.o_proj.weight": 1,
    "mlp.gate_proj.weight": 0, "mlp.up_proj.weight": 0,
    "mlp.down_proj.weight": 1, "lm_head.weight": 0,
}
_REPL_PLAN = {
    "input_layernorm.weight", "post_attention_layernorm.weight",
    "self_attn.q_norm.weight", "self_attn.k_norm.weight",
    "norm.weight", "embed_tokens.weight",
}


def _loader_check(model_dir, models, max_tensors=10 ** 9):
    """W2 verification over the LOADED per-rank shards:
    (a) key parity: every checkpoint weight maps to a rank-shard key exactly
        once (0 missing / 0 unexpected per the shard/replicated plans);
    (b) reconstruction checksum: concat of the 4 rank shards (on CPU) equals
        the whole checkpoint tensor (sha256), for the shard-plan weights."""
    from safetensors import safe_open
    import torch
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    import glob
    if os.path.exists(idx_path):
        weight_map = json.load(open(idx_path))["weight_map"]
    else:
        f0 = glob.glob(os.path.join(model_dir, "*.safetensors"))[0]
        with safe_open(f0, framework="pt") as fh:
            weight_map = {k: f0 for k in fh.keys()}

    import re
    missing, unexpected = [], []
    n_recon = 0
    recon_fail = []
    for key in sorted(weight_map):
        if key == "model.rotary_emb.inv_freq":
            continue
        # every rank stores EVERY layer's shard: W keys are "layers.<N>.<sfx>"
        # with N = the checkpoint layer index (rank identity is the instance)
        ml = re.match(r"^model\.layers\.(\d+)\.(.+)$", key)
        if ml:
            sfx = ml.group(2)
            wkey = ml.group(0)[len("model."):]      # layers.<N>.<sfx>
        else:
            sfx = key[len("model."):] if key.startswith("model.") else key
            wkey = sfx
        if sfx in _SHARD_PLAN:
            if not all(wkey in m._w for m in models):
                missing.append(key)
                continue
            dim = _SHARD_PLAN[sfx]
            if n_recon >= max_tensors:
                continue
            # whole-tensor reference straight from the checkpoint
            with safe_open(os.path.join(model_dir, weight_map[key]),
                           framework="pt") as fh:
                whole = fh.get_tensor(key)
            parts = [m._w[wkey].detach().to("cpu", torch.float32)
                     for m in models]
            recon = torch.cat(parts, dim=dim)
            # bf16 is not numpy-serializable; compare as fp32 (bf16->fp32 is
            # exact, so equal fp32 bytes <=> equal bf16 values)
            if (recon.shape != whole.shape
                    or hashlib.sha256(recon.to(torch.float32).contiguous()
                                      .numpy().tobytes()).hexdigest()
                    != hashlib.sha256(whole.to(torch.float32).contiguous()
                                      .numpy().tobytes()).hexdigest()):
                recon_fail.append(key)
            n_recon += 1
        elif sfx in _REPL_PLAN:
            if not all(wkey in m._w for m in models):
                missing.append(key)
        else:
            unexpected.append(key)
    return {"key_parity": {"checkpoint_keys": len(weight_map),
                           "missing": missing, "unexpected": unexpected},
            "reconstruction": {"tensors_checked": n_recon,
                               "failures": recon_fail},
            "ok": not (missing or unexpected or recon_fail)}


# ---------------------------------------------------------------- engine ----
class CapturedTPEngine:
    """The captured-TP4 engine object (one per process, F-M9-13)."""

    def __init__(self):
        raise RuntimeError("use captured_tp.attach(...)")

    @classmethod
    def _attach(cls, hf_dir, cards, max_len, margin, hf_file, pchunk,
                ignore_eos, skip_loader_check):
        global _ENGINE
        import torch
        from transformers import AutoTokenizer

        desc = ni.require_engine("captured_tp", "dense", cards,
                                 dense=True, max_len=max_len)
        for c in cards:      # (dense, cpu) declines at the device gate
            ni.require_device("cuda" if isinstance(c, int) else str(c),
                              surface="engine")
        # model_kind from the checkpoint config itself (moe x captured_tp)
        cfg = json.load(open(os.path.join(hf_dir, "config.json")))
        moe = any(k in cfg for k in ("num_experts", "num_routed_experts",
                                     "experts_per_token")) \
            or "moe" in str(cfg.get("model_type", "")).lower() \
            or str(cfg.get("architectures", [""])[0]).lower().endswith("moe")
        if moe:
            ni.require_engine("captured_tp", "moe", cards)
        if not (int(cfg.get("num_attention_heads", 0)) % NR == 0
                and int(cfg.get("num_key_value_heads", 0)) % NR == 0
                and int(cfg.get("num_key_value_heads", 0)) >= NR):
            ni.require_engine("captured_tp", "dense", cards, dense=False)

        hf_file = hf_file or os.path.join(
            os.path.dirname(__import__("transformers").__file__),
            "models", "qwen3", "modeling_qwen3.py")
        audit = audit_hf_modeling_file(hf_file)   # W3, fail loudly

        # frozen-module provenance: refuse any other CapturedTP4 resolution
        frozen_path = os.path.join(WORKTREE, FROZEN_REL)
        got_md5 = _md5(frozen_path)
        if got_md5 != FROZEN_MD5:
            ni.ni_raise("engine.provenance", "frozen_md5", kind="config",
                        reason="frozen CapturedTP4 module md5 mismatch "
                               "(got %s, want %s)" % (got_md5, FROZEN_MD5),
                        hint="the m10-m12 frozen-module rule forbids edits to "
                             + FROZEN_REL)
        import m9ccl
        from m9_tp4_model import TP4Rank, LIBIRT
        from m9_tp4_captured import CapturedTP4
        import ctypes
        import inspect
        if "/vendored_vllm/" not in inspect.getfile(CapturedTP4).replace("\\", "/"):
            ni.ni_raise("engine.provenance", "module_resolution", kind="config",
                        reason="CapturedTP4 resolved outside vendored_vllm: %s"
                               % inspect.getfile(CapturedTP4),
                        hint="sys.path binding in backends/captured_tp.py")

        self = object.__new__(cls)
        self.hf_dir = hf_dir
        self.cards = tuple(cards)
        self.max_len = int(max_len)
        self.margin = int(margin)
        self.pchunk = int(pchunk)
        self.ignore_eos = bool(ignore_eos)
        self.audit = audit
        self.frozen_md5 = got_md5
        self.tok = AutoTokenizer.from_pretrained(hf_dir)
        self.reqs = []
        self.warms = []
        self.parity_log = []
        self._lock = threading.Lock()
        self._released = False

        ccl = m9ccl.CCL()
        rt_set = ctypes.CDLL(LIBIRT)._ZN6infini2rt7runtime9SetDeviceEi
        rt_set.argtypes = [ctypes.c_int]
        base = min(self.cards)
        rt_set(base)
        uid = ccl.get_unique_id()
        errs = [None] * NR
        comms = [None] * NR

        def _run(fn, barrier=None):
            ths = [threading.Thread(target=lambda r=r: _guard(r, fn, barrier),
                                    daemon=True) for r in range(NR)]
            t0 = time.perf_counter()
            for t in ths:
                t.start()
            for t in ths:
                t.join(max(5.0, 3600.0 - (time.perf_counter() - t0)))
            if any(errs) or any(t.is_alive() for t in ths):
                raise RuntimeError("rank threads failed: %s"
                                   % [(e or "")[-500:] for e in errs if e])

        def _guard(r, fn, barrier):
            try:
                fn(r)
            except Exception:  # noqa: BLE001
                errs[r] = traceback.format_exc()
                if barrier is not None:
                    barrier.abort()
                sb = getattr(CapturedTP4, "_SPAN_BARRIER", None)
                if sb is not None:
                    try:
                        sb.abort()
                    except Exception:  # noqa: BLE001
                        pass

        def init_rank(r):
            assert rt_set(self.cards[r]) == 0
            torch.cuda.set_device(self.cards[r])
            comms[r], rc = ccl.comm_init_rank(NR, uid, r)
            if rc:
                errs[r] = m9ccl.str_result(rc)

        _run(init_rank)
        if any(errs):
            raise RuntimeError("comm init FAILED: %s" % errs)

        t0 = time.perf_counter()

        def load_rank(r):
            self.models[r] = CapturedTP4(
                r, hf_dir, ccl, comms[r],
                max_tokens=max(1, self.max_len // 4))
            torch.cuda.synchronize(self.cards[r])

        self.models = [None] * NR
        _run(load_rank)
        self.load_s = round(time.perf_counter() - t0, 1)

        if not skip_loader_check:
            t = time.perf_counter()
            self.loader_check = _loader_check(hf_dir, self.models)
            self.loader_check["wall_s"] = round(time.perf_counter() - t, 1)
            if not self.loader_check["ok"]:
                ni.ni_raise("engine.loader", "shard_check", kind="config",
                            reason="TP4 shard verification FAILED: %s"
                                   % json.dumps(self.loader_check),
                            hint="the M12 reconstruction-check lesson: fail "
                                 "closed on shard/whole mismatch")
        else:
            self.loader_check = {"skipped": True, "ok": True}

        t1 = time.perf_counter()
        for r in range(NR):            # F-M9-13: serialized capture
            self.models[r].build_graphs(self.max_len)
        self.base_capture_s = round(time.perf_counter() - t1, 1)
        self.prov = {"frozen_md5": got_md5, "hf_dir": hf_dir,
                     "cards": list(self.cards), "max_len": self.max_len,
                     "load_s": self.load_s, "base_capture_s": self.base_capture_s,
                     "loader_check": self.loader_check, "bind_audit": audit}
        _ENGINE = self
        return self

    # ---- internal serving primitives (m11_cp_tp4_server cycle, ported) ----
    def _prefill(self, m, ids):
        if self.pchunk <= 0 or len(ids) <= self.pchunk:
            return m.prefill(ids)
        caches = m.new_cache()
        logits = None
        for i in range(0, len(ids), self.pchunk):
            logits = m.forward(ids[i:i + self.pchunk], caches)
        return logits, caches

    def _run_ranks(self, fn, barrier=None):
        errs = [None] * NR
        models = self.models

        def wrap(r):
            try:
                fn(r)
            except Exception:  # noqa: BLE001
                errs[r] = traceback.format_exc()
                if barrier is not None:
                    barrier.abort()
                sb = getattr(type(models[r]), "_SPAN_BARRIER", None)
                if sb is not None:
                    try:
                        sb.abort()
                    except Exception:  # noqa: BLE001
                        pass

        t_all = time.perf_counter()
        ths = [threading.Thread(target=wrap, args=(r,), daemon=True)
               for r in range(NR)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(max(5.0, 3600.0 - (time.perf_counter() - t_all)))
        if any(errs) or any(t.is_alive() for t in ths):
            raise RuntimeError("rank threads failed: alive=%s errs=%s"
                               % ([t.is_alive() for t in ths],
                                  [(e or "")[-700:] for e in errs if e]))

    def _stream_captured(self, ids, max_new, ignore_eos):
        import torch
        barrier = threading.Barrier(NR)
        st = {"token": None, "stop": False}
        votes = [[] for _ in range(NR)]
        step_ms = [[] for _ in range(NR)]
        bto = 900.0

        def fn(r):
            m = self.models[r]
            torch.cuda.set_device(m.torch_dev)
            tp0 = time.perf_counter()
            logits, caches = self._prefill(m, ids)
            s = m.seed_cache(caches)
            vote = int(logits[-1].float().argmax())
            if r == 0:
                st["t_dec0"] = time.perf_counter()
                st["prefill_s"] = st["t_dec0"] - tp0
                st["tokens"] = [vote]
                st["eos_seen"] = vote in EOS
                st["eos_suppressed"] = 0
                st["token"] = vote
            barrier.wait(bto)
            for _ in range(max_new - 1):
                ts = time.perf_counter()
                lg = m.decode_step(st["token"], s)
                step_ms[r].append((time.perf_counter() - ts) * 1000.0)
                vote = int(lg[0].float().argmax())
                votes[r].append(vote)
                if r == 0:
                    st["token"] = vote
                    st["tokens"].append(vote)
                    if vote in EOS:
                        st["eos_seen"] = True
                        if ignore_eos:
                            st["eos_suppressed"] += 1
                        else:
                            st["stop"] = True
                barrier.wait(bto)
                s += 1
                if st["stop"]:
                    break
            if r == 0:
                st["t_dec1"] = time.perf_counter()

        self._run_ranks(fn, barrier)
        toks = st["tokens"]
        nsteps = len(toks) - 1
        out = {"tokens": toks, "gen_tokens": len(toks), "nsteps": nsteps,
               "prefill_s": round(st["prefill_s"], 4),
               "eos_seen": st["eos_seen"],
               "eos_suppressed": st["eos_suppressed"],
               "stopped_early": st["stop"],
               "votes_match": bool(len(votes[0]) == nsteps
                                   and all(votes[r] == votes[0]
                                           for r in range(NR))),
               "step_ms_p50": _p50(step_ms[0]),
               "step_ms_mean": (sum(step_ms[0]) / len(step_ms[0]))
                               if step_ms[0] else None,
               "step_ms_max": max(step_ms[0]) if step_ms[0] else None}
        if nsteps > 0:
            out["decode_s"] = round(st["t_dec1"] - st["t_dec0"], 4)
        return out

    def _stream_eager(self, ids, max_new, ignore_eos):
        import torch
        barrier = threading.Barrier(NR)
        st = {"token": None, "stop": False}
        step_ms = [[] for _ in range(NR)]
        bto = 900.0

        def fn(r):
            m = self.models[r]
            torch.cuda.set_device(m.torch_dev)
            logits, caches = self._prefill(m, ids)
            vote = int(logits[-1].float().argmax())
            if r == 0:
                st["tokens"] = [vote]
                st["token"] = vote
            barrier.wait(bto)
            for _ in range(max_new - 1):
                t = st["token"]
                if t in EOS and not ignore_eos:
                    break
                ts = time.perf_counter()
                logits = m.forward([t], caches)
                step_ms[r].append((time.perf_counter() - ts) * 1000.0)
                vote = int(logits[-1].float().argmax())
                if r == 0:
                    st["token"] = vote
                    st["tokens"].append(vote)
                barrier.wait(bto)

        self._run_ranks(fn)
        return {"tokens": st["tokens"], "eager_step_ms_p50": _p50(step_ms[0])}

    def _parity_probe(self, label, ids, max_new, ignore_eos):
        t0 = time.perf_counter()
        e = self._stream_eager(ids, max_new, ignore_eos)
        c = self._stream_captured(ids, max_new, ignore_eos)
        rec = {"label": label, "prompt_tokens": len(ids), "max_new": max_new,
               "steps_compared": c["nsteps"],
               "eager_tokens": e["tokens"], "captured_tokens": c["tokens"],
               "bitwise_vs_eager_tokens": bool(e["tokens"] == c["tokens"]),
               "votes_match": c["votes_match"],
               "wall_s": round(time.perf_counter() - t0, 1)}
        self.parity_log.append(rec)
        return rec

    # ---- lifecycle: warm ----
    def warm(self, positions):
        """Capture the per-(layer, s) attention graphs for every s < positions,
        span by span (the /admin/warm logic), then re-prove captured-vs-eager
        parity + votes at that context. Fail closed: parity failure raises."""
        import torch
        if self._released:
            raise RuntimeError("engine released")
        target = int(min(int(positions), self.max_len))
        his = []
        hi = self.models[0]._gat_hi
        while hi < target - 1:
            hi = min(hi + 1 + GAT_SPAN, self.max_len - 1)
            his.append(hi)
        res = [None] * NR

        def fn(r):
            m = self.models[r]
            t0 = time.perf_counter()
            g0 = len(m.gat)
            spans = []
            for h in his:
                ts = time.perf_counter()
                m._build_attn_graphs(h)
                spans.append({"hi": h,
                              "s": round(time.perf_counter() - ts, 2)})
            res[r] = {"spans": len(spans),
                      "wall_s": round(time.perf_counter() - t0, 1),
                      "graphs_before": g0, "graphs_after": len(m.gat),
                      "gat_hi": m._gat_hi,
                      "span_wall_s": [x["s"] for x in spans]}

        self._run_ranks(fn)
        expect = (self.models[0]._gat_hi + 1) * self.models[0].L
        w = {"target": target, "gat_hi": self.models[0]._gat_hi,
             "positions_covered": self.models[0]._gat_hi + 1,
             "per_rank": res,
             "attn_graphs_per_rank": [len(m.gat) for m in self.models],
             "attn_eager_fallbacks_per_rank":
                 [expect - len(m.gat) for m in self.models],
             "at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        # parity: short canonical probe + long probe at the warmed context
        probes = [self._parity_probe("short_canonical",
                                     self.tok("The capital of France is")
                                     ["input_ids"], 32, False)]
        long_pos = min(target - 40, self.max_len - 64)
        if long_pos >= 192:
            filler = "The quick brown fox jumps over the lazy dog. "
            ids = self.tok(filler * (long_pos // 6 + 4))["input_ids"][:long_pos]
            probes.append(self._parity_probe(
                "long_at_%d" % len(ids), ids, 32, True))
        w["probes"] = probes
        w["ok"] = bool(all(p["bitwise_vs_eager_tokens"] and p["votes_match"]
                           for p in probes))
        self.warms.append(w)
        if not w["ok"]:
            raise RuntimeError(
                "warm parity FAIL at positions<%d: %s"
                % (target, [(p["label"], p["bitwise_vs_eager_tokens"],
                             p["votes_match"]) for p in probes]))
        return w

    # ---- lifecycle: generate ----
    def generate(self, input_ids, max_new_tokens=128, ignore_eos=None):
        """Served step loop (greedy, B=1). input_ids: list[int] or str.
        Returns dict: tokens, decode_ms_per_tok, votes_match, lazy_positions,
        prefill_s, step_ms_*. Declines (config error) when
        prompt+max_new_tokens exceeds the arena."""
        if self._released:
            raise RuntimeError("engine released")
        import torch
        ignore_eos = self.ignore_eos if ignore_eos is None else bool(ignore_eos)
        if isinstance(input_ids, str):
            ids = self.tok(input_ids)["input_ids"]
        else:
            ids = list(input_ids)
        P = len(ids)
        if P + max_new_tokens + self.margin > self.max_len:
            ni.ni_raise("engine", "arena", kind="config",
                        reason="prompt(%d)+max_new(%d)+margin(%d) exceeds "
                               "arena max_len(%d)"
                               % (P, max_new_tokens, self.margin, self.max_len),
                        hint="shorten the prompt, lower max_new_tokens, or "
                             "attach with a larger max_len")
        hi0 = self.models[0]._gat_hi
        t_req = time.perf_counter()
        out = self._stream_captured(ids, max_new_tokens, ignore_eos)
        n = out["nsteps"]
        rec = {"prompt_tokens": P, "max_new": max_new_tokens,
               "gen_tokens": out["gen_tokens"], "nsteps": n,
               "votes_match": out["votes_match"],
               "decode_ms_per_tok": (round(out["decode_s"] * 1000.0 / n, 4)
                                     if n else None),
               "step_ms_p50": out["step_ms_p50"],
               "step_ms_mean": out["step_ms_mean"],
               "prefill_ms_per_tok": (round(out["prefill_s"] * 1000.0 / P, 4)
                                      if P else None),
               "prefill_s": out["prefill_s"],
               "eos_seen": out["eos_seen"],
               "eos_suppressed": out["eos_suppressed"],
               "lazy_positions": self.models[0]._gat_hi - hi0,
               "e2e_s": round(time.perf_counter() - t_req, 3)}
        self.reqs.append(rec)
        if not rec["votes_match"]:
            raise RuntimeError("cross-rank votes MISMATCH on request: %s"
                               % rec)
        return rec

    # ---- lifecycle: stats ----
    def stats(self):
        reqs = self.reqs
        d = sorted(r["decode_ms_per_tok"] for r in reqs
                   if r.get("decode_ms_per_tok") is not None)
        return {"engine": "captured_tp", "cards": list(self.cards),
                "max_len": self.max_len, "request_count": len(reqs),
                "decode_ms_per_tok_p50": d[len(d) // 2] if d else None,
                "decode_ms_per_tok_mean": (sum(d) / len(d)) if d else None,
                "votes_mismatch_requests":
                    sum(1 for r in reqs if not r.get("votes_match", True)),
                "lazy_build_requests":
                    sum(1 for r in reqs if r.get("lazy_positions", 0) > 0),
                "parity": self.parity_log, "warms": self.warms,
                "prov": self.prov, "released": self._released}

    # ---- lifecycle: release ----
    def release(self):
        import torch
        if self._released:
            return {"released": True}
        self._released = True
        gb = [round(torch.cuda.memory_allocated(m.torch_dev) / 2 ** 30, 2)
              for m in self.models if m is not None]
        self.models = [None] * NR
        torch.cuda.empty_cache()
        return {"released": True, "freed_gb_per_rank_was": gb,
                "cards": list(self.cards)}


def attach(hf_dir, cards=(4, 5, 6, 7), max_len=8192, *, margin=DEFAULT_MARGIN,
           hf_file=None, prefill_chunk=1024, ignore_eos=True,
           skip_loader_check=False):
    """Build the captured_tp engine: declines at ATTACH (structured), then
    shards + binds + sizes the arena + captures base graphs. One engine per
    process (F-M9-13); a second attach declines."""
    with _ENGINE_LOCK:
        if _ENGINE is not None and not _ENGINE._released:
            ni.ni_raise("engine", "single_instance", kind="feature",
                        reason="F-M9-13: capture state is process-wide — one "
                               "captured_tp engine per process",
                        hint="release() the current engine first")
        return CapturedTPEngine._attach(hf_dir, cards, max_len, margin,
                                        hf_file, prefill_chunk, ignore_eos,
                                        skip_loader_check)


def engine():
    """The live engine instance (or None)."""
    return _ENGINE
