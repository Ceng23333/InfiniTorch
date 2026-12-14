# InfiniTorch — the infinitorch shim package (source of record)

The `infinitorch/` Python package: the plan-and-execute shim that lets
InfiniLM/vLLM-style engine code run model math on infinicore (ic) kernels —
HF modeling files are READ and bound (never edited); semantics live in plan
templates; heavy ops dispatch to ic kernels; a structured
`ShimNotImplemented` contract marks every unimplemented surface (see
`infinitorch/ni.py`).

## Layout

- `infinitorch/` — the package: tensor/device/cuda/dtype primitives, `nn/`,
  `hf/` (modeling-file binding + Qwen3 dense/MoE models), `services/`
  (foreign stream, graph coordinator — the captured-serving machinery),
  `memory/` (arena + static cache), `ni.py` (not-implemented contract),
  `oracle.py`, `selftest.py`.
- Drop-in use: put this repo on `PYTHONPATH` and `import infinitorch`.

## Provenance

- Source of record: tj-112 `/private/zenghua/worktrees-xstream-20261207/
  shim-v3/infinitorch/` (the shim-v3 campaign worktree), extracted
  2026-12-14.
- Same content ships inside the InfiniTensorWorktree freeze tags
  `v2026.12.14-shim-v3-m15b-clean-freeze(-bs1)` under
  `tags/<TAG>/infinitorch/` (587/424-file tiered snapshots).
- `manifest.md5` — md5 of every file in this push; verify with
  `md5sum -c manifest.md5`.

## Serving context (what this package powers)

The shimming leg: InfiniLM's production entry with `--model-backend shim`
dispatches model steps to the shim engine; decode runs as 36 one-graph-per-
layer CUDA-graph replays with ARs in-graph. Ladder-measured at
17.3–17.6 ms/tok flat (Qwen3-8B TP4, 0.93× the native paged path);
BS-M1 batched graphs (B=2) gated PASS. Campaign records:
InfiniTensorWorktree `tags/v2026.12.14-shim-v3-m15b-clean-freeze-bs1/`
(LOCK + plans + results).

License: to be set by the operator (code originates in the shim-v3
campaign worktree).
