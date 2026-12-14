"""infinitorch v3 hf — M0 stub.

The HF facade tree is NOT picked from v0 (pattern-bound). M2 rebuilds only what
the Qwen3 plan template needs: state_dict/config/shape parsing from the unedited
HF file (read, not executed). Until then, importing anything under
infinitorch.hf.* fails with ModuleNotFoundError = missing implementation.
"""
