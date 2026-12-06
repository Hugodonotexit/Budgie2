"""Switch points for memory and launch-overhead features the trainer can use per (depth, sequence length):

HOST ACTIVATION OFFLOAD (depth_settings "offload": a fraction of the layers that are NOT recomputed). The tensors those
layers save for backward go to pinned host memory during the forward and come back in backward
(torch.autograd.graph.save_on_cpu), which trades PCIe traffic for GPU memory where recomputing would cost more. If
TrainConfig.activation_offload_module names an importable module (an overlapped offload; none is shipped: offload was measured slower than recompute, docs/gpu-validation.md), its
install(model, layers) is used instead; it must return an object with remove().

CUDA GRAPHS (TrainConfig.cuda_graphs). Budgie 2's per-layer launch overhead is large on a V100 (many small kernels in
the KDA and CSA paths); a CUDA-graph capture of the step removes it. That capture is cuda_graph.py's
(TrainConfig.cuda_graph_module, default budgie2.cuda_graph): when it is importable, the trainer calls
module.install(model, rows=..., seq_len=...) every time the micro-batch shape changes (start, growth, length change)
and module.remove(model) before a growth replaces the model; when it is not, the switch logs once and does nothing.

Both are no-ops unless asked for, and neither changes the arithmetic.
"""

import importlib

import torch


def external(name):
    """The module `name`, or None if it does not exist (an ImportError raised INSIDE an existing module propagates)."""
    if not name:
        return None
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as e:
        if e.name and name.startswith(e.name):
            return None
        raise


class HostOffload:
    """Saved tensors of the given decoder layers to pinned host memory (save_on_cpu around each layer's forward)."""

    def __init__(self, model, layers):
        self.handles = []
        for i in layers:
            layer = model.model.layers[i]
            self.handles.append(layer.register_forward_pre_hook(self._enter))
            self.handles.append(layer.register_forward_hook(self._exit, always_call=True))

    @staticmethod
    def _enter(module, args):
        if torch.is_grad_enabled():
            module._offload_ctx = torch.autograd.graph.save_on_cpu(pin_memory=torch.cuda.is_available())
            module._offload_ctx.__enter__()

    @staticmethod
    def _exit(module, args, output):
        ctx = module.__dict__.pop("_offload_ctx", None)
        if ctx is not None:
            ctx.__exit__(None, None, None)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def offload_layers(n_layers, checkpointed, fraction):
    """The layers to offload: `fraction` of those not in `checkpointed`, spread evenly (the deepest first left out:
    the last layers' activations are needed first in backward, so offloading them gains the least time)."""
    rest = [i for i in range(n_layers) if i not in set(checkpointed)]
    k = int(round(len(rest) * min(max(float(fraction), 0.0), 1.0)))
    if k <= 0:
        return []
    step = len(rest) / k
    return sorted({rest[int(j * step)] for j in range(k)})


def install_offload(model, layers, module_name):
    """Offload on `layers` through the external module if it exists, else HostOffload; None for no layers."""
    if not layers:
        return None
    mod = external(module_name)
    return mod.install(model, layers) if mod is not None else HostOffload(model, layers)
