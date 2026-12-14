# ported: v0 device.py (FROZEN snapshot)
"""device: infinicore device with a torch twin (mars:i <-> cuda:i on MetaX torch)."""
import builtins
import infinicore

_ALIAS = {"cuda": "mars", "nvidia": "mars", "metax": "mars", "mars": "mars", "cpu": "cpu"}


class device:
    def __init__(self, type="cpu", index=None):
        if isinstance(type, device):
            self.type, self.index = type.type, type.index
            return
        if hasattr(type, "type") and hasattr(type, "index") and not isinstance(type, str):
            # torch.device or infinicore.device
            t = type.type
            self.type = _ALIAS.get(t, t)
            self.index = type.index
            return
        if isinstance(type, int):
            self.type, self.index = "mars", type
            return
        if not isinstance(type, str):
            raise TypeError(f"unsupported device: {type!r}")
        if ":" in type:
            type, idx = type.rsplit(":", 1)
            index = builtins.int(idx)
        type = type.lower()
        self.type = _ALIAS.get(type, type)
        if self.type not in ("mars", "cpu"):
            raise ValueError(f"unsupported device type: {type}")
        self.index = (0 if self.type == "mars" else None) if index is None else builtins.int(index)

    @property
    def infinicore(self):
        return infinicore.device(self.type, 0 if self.index is None else self.index)

    @property
    def torch(self):
        if self.type == "cpu":
            return "cpu"
        import torch
        return torch.device("cuda", 0 if self.index is None else self.index)

    def __str__(self):
        return "cpu" if self.type == "cpu" else f"{self.type}:{0 if self.index is None else self.index}"

    def __repr__(self):
        return f"device(type='{self.type}', index={self.index})"

    def __eq__(self, other):
        o = device(other) if not isinstance(other, device) else other
        return self.type == o.type and (0 if self.index is None else self.index) == (0 if o.index is None else o.index)

    def __hash__(self):
        return hash((self.type, self.index))


def current_device():
    """Current accelerator as seen by infinicore (falls back to torch's current device)."""
    try:
        d = infinicore.get_device()
        return device(d.type, d.index)
    except Exception:
        import torch
        return device("mars", torch.cuda.current_device())
