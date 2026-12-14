# ported: v0 cuda.py (FROZEN snapshot; pattern-neutral torch.cuda stand-in — necessary
# bulk pick per the v3 skeleton; the mars accelerator presents itself as torch "cuda")
"""torch.cuda stand-in: MetaX torch's 'cuda' is the mars accelerator."""
import torch as _torch
import infinicore


class cuda:
    @staticmethod
    def is_available():
        return _torch.cuda.is_available()

    @staticmethod
    def device_count():
        return _torch.cuda.device_count()

    @staticmethod
    def current_device():
        return _torch.cuda.current_device()

    @staticmethod
    def set_device(index):
        idx = index.index if hasattr(index, "index") else int(index)
        _torch.cuda.set_device(idx)
        infinicore.set_device(infinicore.device("mars", idx))

    @staticmethod
    def synchronize(device=None):
        if device is not None:
            _torch.cuda.synchronize(device)
        else:
            _torch.cuda.synchronize()
        infinicore.sync_device()

    @staticmethod
    def get_device_name(device=None):
        return _torch.cuda.get_device_name(device)

    @staticmethod
    def get_device_capability(device=None):
        return _torch.cuda.get_device_capability(device)

    @staticmethod
    def get_device_properties(device=None):
        return _torch.cuda.get_device_properties(device)

    @staticmethod
    def mem_get_info(device=None):
        return _torch.cuda.mem_get_info(device)

    @staticmethod
    def max_memory_allocated(device=None):
        return _torch.cuda.max_memory_allocated(device)

    @staticmethod
    def memory_allocated(device=None):
        return _torch.cuda.memory_allocated(device)

    @staticmethod
    def empty_cache():
        _torch.cuda.empty_cache()

    @staticmethod
    def init():
        _torch.cuda.init()

    @staticmethod
    def is_initialized():
        return _torch.cuda.is_initialized()

    @staticmethod
    def is_current_stream_capturing():
        return False

    @staticmethod
    def current_stream(device=None):
        return _torch.cuda.current_stream(device)

    Stream = _torch.cuda.Stream
    Event = _torch.cuda.Event
    device = _torch.cuda.device
    OutOfMemoryError = _torch.cuda.OutOfMemoryError
