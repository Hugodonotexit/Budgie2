"""CUDA-graph capture of the model's layer stack (forward and backward) at a fixed batch shape.

    from budgie2.cuda_graph import capture_body
    capture_body(model, batch=4, seq=1024)             # once, after the model is on the GPU and in train() mode
    out = model(input_ids=ids, labels=labels, use_cache=False)     # unchanged call: the stack now replays graphs
    (out.loss * scale).backward()                      # the stack's backward replays too; .grad accumulates as usual

What is captured: embedding + Engram + every layer + the final norm + the CSA indexer loss (`Budgie2Model.forward` from
input ids to the hidden states), forward and backward as two CUDA graphs (torch.cuda.make_graphed_callables). The head
and the loss stay eager: the fused loss needs the per-cluster token counts on the host, and its few dozen launches are
not what the graph is for. A step with a graphed stack launches one kernel-graph per direction instead of ~10,000
kernels, which is the CPU-bound part of a small step (docs/gpu-validation.md has the measurement).

Rules while it is active:

* Fixed shapes: input_ids of exactly [batch, seq]. Any other call (another shape, a cache, document_starts,
  attention_mask, inputs_embeds, images, no_grad or eval mode) runs the eager forward, so evaluation and generation
  need no switch. Document masking (document_starts) reads the document boundaries back to the host and cannot be
  captured; stages that use it run eagerly.
* The graphs read the parameters in place, so the optimizer may update them (in place) between steps, and
  load_state_dict is fine. Re-create the graphs (a new capture_body call after release_body) after anything that
  changes a parameter's storage: model.to(...), a replaced parameter, a changed config or kernel switch
  (kernels.configure, the BUDGIE2_BRANCH_* switches).
* The outputs of a replay are static buffers, overwritten by the next replay: call backward before the next forward
  (the usual micro-step loop does). Gradient accumulation across micro-steps works as in eager mode.
* The graphs' activation memory (the saved tensors of one micro-batch, plus a private pool) stays reserved between
  steps. Do not combine with gradient checkpointing on the layers (disable it, the capture is its own memory plan)
  or with activation offload (offload.py; host copies are not capturable).
"""

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPast

from .compressed import CompressedAttention


class _Stack(nn.Module):
    """input ids -> (hidden states, indexer loss), the part of Budgie2Model.forward that is captured. The indexer loss
    is a tensor output (zero when the model has no CSA layer) because a Python attribute set during the forward would
    not be set again on a replay."""

    def __init__(self, body, eager_forward):
        super().__init__()
        self.body, self._forward = body, eager_forward

    def forward(self, input_ids):
        out = self._forward(input_ids=input_ids, use_cache=False)
        aux = self.body.indexer_loss
        return out.last_hidden_state, (aux if aux is not None else out.last_hidden_state.new_zeros((), dtype=torch.float32))


def capture_body(model, batch, seq, warmup=3):
    """Capture `model.model` (a Budgie2Model, or the Budgie2ForCausalLM that holds it) at input ids [batch, seq].
    `warmup` forward/backward passes on dummy ids run first (Triton compilation, allocator warm-up); they leave
    gradients in the parameters, which are cleared afterwards, so capture before training starts or save grads first."""
    body = getattr(model, "model", model)
    if hasattr(body, "_graphed"):
        raise RuntimeError("already captured; call release_body first")
    if not body.training or not torch.cuda.is_available():
        raise RuntimeError("capture needs a model in train() mode on a CUDA device")
    device = next(body.parameters()).device
    eager_forward = body.forward
    stack = _Stack(body, eager_forward)
    sample = torch.full((batch, seq), body.config.bos_token_id, dtype=torch.long, device=device)
    grads = {n: p.grad for n, p in body.named_parameters() if p.grad is not None}
    has_aux = any(isinstance(layer.mixer, CompressedAttention) and layer.mixer.indexed for layer in body.layers)
    # The parameters' AccumulateGrad nodes remember the stream of any earlier eager backward (the default stream); capture
    # runs on a side stream, so those nodes are redirected to it for the duration (PyTorch's own suggestion).
    torch.autograd.graph.set_override_stale_capture_stream(True)
    try:
        graphed = torch.cuda.make_graphed_callables(stack, (sample,), num_warmup_iters=warmup, allow_unused_input=True)
    finally:
        torch.autograd.graph.set_override_stale_capture_stream(False)
    for n, p in body.named_parameters():                       # warm-up gradients are not training gradients
        p.grad = grads.get(n)
    graphed_forward = graphed.forward if isinstance(graphed, nn.Module) else graphed

    def forward(input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None,
                use_cache=None, pixel_values=None, pixel_attention_mask=None, spatial_shapes=None, document_starts=None, **kwargs):
        usable = (input_ids is not None and tuple(input_ids.shape) == (batch, seq) and input_ids.is_cuda and body.training
                  and torch.is_grad_enabled() and attention_mask is None and position_ids is None and past_key_values is None
                  and inputs_embeds is None and not use_cache and pixel_values is None and document_starts is None and not kwargs)
        if not usable:
            return eager_forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                                 past_key_values=past_key_values, inputs_embeds=inputs_embeds, use_cache=use_cache,
                                 pixel_values=pixel_values, pixel_attention_mask=pixel_attention_mask,
                                 spatial_shapes=spatial_shapes, document_starts=document_starts, **kwargs)
        hidden, aux = graphed_forward(input_ids)
        body.indexer_loss = aux if has_aux else None
        return BaseModelOutputWithPast(last_hidden_state=hidden, past_key_values=None)

    body._graphed = (eager_forward, graphed)
    body.forward = forward
    return body


def release_body(model):
    """Undo capture_body: the model runs eagerly again and the graphs' memory can be freed."""
    body = getattr(model, "model", model)
    eager_forward, _ = body.__dict__.pop("_graphed")
    del body.forward
    return body


def install(model, rows, seq_len, log=print):
    """The trainer's hook (train/hooks.py, TrainConfig.cuda_graphs): capture at [rows, seq_len], replacing an earlier
    capture of another shape. Returns whether the stack is graphed; a capture that fails (an operation the graph cannot
    hold) is logged and leaves the model eager, never half-captured."""
    remove(model)
    try:
        capture_body(model, rows, seq_len)
        return True
    except Exception as e:
        remove(model)
        torch.cuda.synchronize()
        log(f"cuda_graph: capture at {rows} x {seq_len} failed ({type(e).__name__}: {str(e).splitlines()[0][:200]}); running eagerly")
        return False


def remove(model):
    """Undo install / capture_body if the model is captured."""
    body = getattr(model, "model", model)
    if hasattr(body, "_graphed"):
        release_body(body)
