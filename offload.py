"""Activation offload to host RAM: an alternative to recomputing a layer's activations in the backward pass.

    from budgie2.offload import ActivationOffload
    off = ActivationOffload()                  # min_bytes=1 MiB, a pinned host pool that grows to what a step needs
    off.enable(model.model.layers)             # every layer's saved-for-backward tensors go to the host
    ...                                        # train as usual (no gradient checkpointing on those layers)
    off.disable()                              # restores the layers' forward

How it works. Each wrapped layer's forward runs under torch.autograd.graph.saved_tensors_hooks. `pack` is called by
autograd for every tensor a node saves for its backward (plain autograd ops and the KDA autograd Functions alike): a
CUDA tensor of at least `min_bytes` that is not a parameter's storage is copied to a pinned host buffer on a side
stream (the copy overlaps the next layer's forward; `record_stream` keeps the allocator from reusing the GPU memory
before the copy is done) and the GPU copy is dropped as soon as autograd lets go of it. Views of one storage share
one host copy. `unpack` brings it back. Backward visits layers in reverse, so the first unpack of layer j starts the
copies of layer j - 1 back to the GPU on another side stream (a prefetch of one layer: the extra GPU memory is one
layer's activations); only the last layer's tensors are fetched with nothing to overlap.

What it buys and costs (measured on the V100, docs/gpu-validation.md): the saved tensors are what a checkpointed layer
would recompute, so memory drops to about the layer's input plus one layer being run, with no extra forward FLOPs, but
every saved byte crosses PCIe twice, ~11 GB/s per direction on this machine. A KDA layer at 4,096 tokens saves ~440 MiB
(~80 ms of round trip against ~10 ms of the layer's forward): offload only pays where a layer's saved bytes are few per
FLOP, and it can be restricted to some layers (`enable(layers, only=...)`) while the rest are kept or recomputed.

Not combined with torch.utils.checkpoint on the same layer (the recomputation would offload its own tensors), nor with
CUDA-graph capture (host copies are not capturable). Without CUDA (or in no_grad) the hooks are never called.
"""

import functools

import torch
from torch.autograd.graph import saved_tensors_hooks

MIB = 1 << 20


class _Host:
    """One offloaded storage: a pinned host buffer, the event that says the device-to-host copy is done, and the
    state of its way back (`device`: the restored bytes once prefetched, with `ready`: the event of that copy)."""

    __slots__ = ("buf", "nbytes", "done", "device", "ready", "users", "pool", "layer")

    def __init__(self, buf, nbytes, done, pool, layer):
        self.buf, self.nbytes, self.done, self.pool, self.layer = buf, nbytes, done, pool, layer
        self.device, self.ready, self.users = None, None, 0

    def release(self):
        """Last user gone: the host buffer goes back to the pool and the restored GPU bytes are dropped."""
        self.device = None
        if self.buf is not None:
            self.pool.give(self.buf)
            self.buf = None


class _Saved:
    """What pack returns for an offloaded tensor: its host storage plus how to rebuild this particular view."""

    __slots__ = ("host", "dtype", "shape", "stride", "offset", "device")

    def __init__(self, host, t, contiguous_copy):
        self.host, self.dtype, self.shape, self.device = host, t.dtype, tuple(t.shape), t.device
        if contiguous_copy:                          # the host copy is just this view, laid out contiguously
            self.offset, self.stride = 0, tuple(torch.empty(t.shape, device="meta").stride())
        else:                                        # the host copy is the whole storage
            self.offset, self.stride = t.storage_offset(), t.stride()
        host.users += 1

    def __del__(self):                 # backward done with this node (or a graph freed without its backward)
        host = self.host
        if host is not None:
            self.host = None
            host.users -= 1
            if host.users <= 0:
                host.release()


class _Pool:
    """Pinned host buffers by size, reused from step to step (pinning is slow: ~0.3 s per GB)."""

    def __init__(self):
        self.free = {}
        self.total = 0

    def take(self, nbytes):
        size = -(-nbytes // (2 * MIB)) * 2 * MIB
        stack = self.free.get(size)
        if stack:
            return stack.pop()
        self.total += size
        return torch.empty(size, dtype=torch.uint8, pin_memory=True)

    def give(self, buf):
        self.free.setdefault(buf.numel(), []).append(buf)


class ActivationOffload:
    def __init__(self, min_bytes=MIB):
        self.min_bytes = min_bytes
        self.pool = _Pool()
        self._wrapped = []                           # layers whose forward enable() replaced
        self._params = set()                         # storage pointers of parameters: kept on the GPU
        self._layers = []                            # per wrapped layer run of the current forward: its _Host objects
        self._last = -1                              # position of the previously run layer (a lower one starts a new forward)
        self._current = None                         # the layer whose backward is running
        self._d2h = self._h2d = None
        self.stats = {"offloaded_bytes": 0, "kept_bytes": 0}

    # ---- installation -----------------------------------------------------------------------------------------

    def enable(self, layers, only=None):
        """Wrap `layers` (an iterable of modules; `only`: a predicate on the layer's position, to offload some layers and
        leave the others alone). Returns self."""
        layers = list(layers)
        if self._wrapped:
            raise RuntimeError("already enabled")
        for layer in layers:
            for p in layer.parameters():
                self._params.add(p.untyped_storage().data_ptr())
        for j, layer in enumerate(layers):
            if only is None or only(j):
                self._wrapped.append(layer)
                layer.forward = functools.partial(self._run, j, layer.forward)
        return self

    def disable(self):
        for layer in self._wrapped:
            del layer.forward                        # back to the class's forward
        self._wrapped.clear()
        self._params.clear()
        self._layers.clear()

    # ---- the hooks --------------------------------------------------------------------------------------------

    def _run(self, index, forward, *args, **kwargs):
        if not (torch.is_grad_enabled() and torch.cuda.is_available()):
            return forward(*args, **kwargs)
        if self._d2h is None:
            self._d2h, self._h2d = torch.cuda.Stream(), torch.cuda.Stream()
        if index <= self._last:                      # the first wrapped layer of a new forward
            self._layers.clear()
            self._current = None
        self._last = index
        hosts, seen = [], {}                         # seen: storage pointer -> (_Host, the storage), views share one copy
        self._layers.append(hosts)
        try:
            with saved_tensors_hooks(functools.partial(self._pack, len(self._layers) - 1, hosts, seen), self._unpack):
                return forward(*args, **kwargs)
        finally:
            seen.clear()                             # the layer's storages may now be freed (their copies are queued)

    def _pack(self, layer, hosts, seen, t):
        if not t.is_cuda or t.layout != torch.strided or t.untyped_storage().data_ptr() in self._params:
            return t
        nbytes = t.numel() * t.element_size()
        if nbytes < self.min_bytes:
            self.stats["kept_bytes"] += nbytes
            return t
        storage = t.untyped_storage()
        ptr, total = storage.data_ptr(), storage.nbytes()
        whole = total <= 4 * nbytes                  # a view of a much larger storage is copied alone, contiguously
        host = seen[ptr][0] if whole and ptr in seen else None
        if host is None:
            self._d2h.wait_stream(torch.cuda.current_stream())          # the tensor is complete before the copy reads it
            with torch.cuda.stream(self._d2h):
                if whole:
                    src = torch.empty(0, dtype=torch.uint8, device=t.device).set_(storage, 0, (total,))
                else:
                    src = t.contiguous().view(torch.uint8).reshape(-1)
                size = src.numel()
                buf = self.pool.take(size)
                buf[:size].copy_(src, non_blocking=True)
                src.record_stream(self._d2h)         # the GPU bytes stay reserved until the copy is done
                done = torch.cuda.Event()
                done.record(self._d2h)
            host = _Host(buf, size, done, self.pool, layer)
            hosts.append(host)
            if whole:
                seen[ptr] = (host, storage)          # holding the storage keeps its address from being reused by a
                                                     # different tensor of this layer, which would look like a view of it
        self.stats["offloaded_bytes"] += nbytes
        return _Saved(host, t, contiguous_copy=not whole)

    def _fetch(self, host, device):
        """Start the copy of one host storage back to the GPU (idempotent)."""
        if host.device is None and host.buf is not None:
            with torch.cuda.stream(self._h2d):
                self._h2d.wait_event(host.done)
                dev = torch.empty(host.nbytes, dtype=torch.uint8, device=device)
                dev.copy_(host.buf[:host.nbytes], non_blocking=True)
                host.ready = torch.cuda.Event()
                host.ready.record(self._h2d)
            host.device = dev

    def _unpack(self, saved):
        if not isinstance(saved, _Saved):
            return saved
        host = saved.host
        if self._current != host.layer:              # the first tensor of this layer's backward: prefetch the layer below
            self._current = host.layer
            if host.layer > 0:
                for h in self._layers[host.layer - 1]:
                    self._fetch(h, saved.device)
        self._fetch(host, saved.device)
        cur = torch.cuda.current_stream()
        cur.wait_event(host.ready)
        host.device.record_stream(cur)
        return torch.empty(0, dtype=saved.dtype, device=saved.device).set_(host.device.untyped_storage(), saved.offset, saved.shape, saved.stride)
