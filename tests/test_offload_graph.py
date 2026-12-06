"""GPU tests of the two speed extras on the tiny every-layer-kind model of test_model.py: host-RAM activation offload
(offload.py) and CUDA-graph capture of the layer stack (cuda_graph.py). Both must leave the loss and every gradient
as they are (fp32, so the comparison is tight); skipped without a GPU."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

from budgie2 import cuda_graph, offload  # noqa: E402
from test_model import tiny_model, tokens  # noqa: E402

B, T = 2, 32


def fresh(seed=0):
    model = tiny_model(seed).cuda().train()
    ids = tokens(B, T).cuda()
    return model, ids


def step(model, ids):
    model.zero_grad(set_to_none=True)
    out = model(input_ids=ids, labels=ids, use_cache=False)
    (out.loss * 8.0).backward()
    return out.loss.detach(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def assert_same(a, b, tol=1e-5):
    assert torch.allclose(a[0], b[0], rtol=tol, atol=tol), (a[0].item(), b[0].item())
    assert a[1].keys() == b[1].keys()
    for n in a[1]:
        err = (a[1][n] - b[1][n]).norm() / b[1][n].norm().clamp_min(1e-12)
        assert err < tol or (a[1][n] - b[1][n]).abs().max() < 1e-6, f"{n}: relative gradient difference {err.item():.2e}"


def test_offload_keeps_loss_and_gradients_and_returns_its_memory():
    model, ids = fresh()
    ref = step(model, ids)
    off = offload.ActivationOffload(min_bytes=1).enable(model.model.layers)
    got = step(model, ids)
    assert_same(got, ref)
    assert off.stats["offloaded_bytes"] > 0
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    for _ in range(3):
        step(model, ids)
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() <= before + 4096, "offload leaks GPU memory from step to step"
    pooled = sum(buf.numel() * len(stack) for buf in [s[0] for s in off.pool.free.values() if s] for stack in [off.pool.free[buf.numel()]])
    assert pooled == off.pool.total, "every pinned buffer is back in the pool after backward"
    off.disable()
    assert_same(step(model, ids), ref)


def test_offload_of_some_layers_and_no_grad_and_eval():
    model, ids = fresh()
    ref = step(model, ids)
    off = offload.ActivationOffload(min_bytes=1).enable(model.model.layers, only=lambda j: j % 3 == 0)
    assert_same(step(model, ids), ref)
    model.eval()
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False).logits
    assert torch.isfinite(out).all()
    off.disable()


def test_offload_reduces_peak_memory_of_a_big_enough_step():
    torch.manual_seed(0)
    model, _ = fresh()
    ids = tokens(8, 256).cuda()
    step(model, ids)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    step(model, ids)
    plain = torch.cuda.max_memory_allocated() - base
    off = offload.ActivationOffload(min_bytes=1).enable(model.model.layers)
    step(model, ids)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    step(model, ids)
    torch.cuda.synchronize()
    offloaded = torch.cuda.max_memory_allocated() - base
    off.disable()
    assert offloaded < plain, f"peak {offloaded} with offload, {plain} without"


def test_graph_capture_matches_eager_and_falls_back_for_other_calls():
    model, ids = fresh()
    ref = step(model, ids)
    cuda_graph.capture_body(model, B, T, warmup=2)
    got = step(model, ids)
    assert_same(got, ref)
    assert model.model.indexer_loss is not None and model.model.indexer_loss.requires_grad
    got2 = step(model, ids)                                    # a second replay: grads were reset in between
    assert_same(got2, ref)
    other = tokens(B, T + 8, seed=5).cuda()                    # another shape: eager
    assert torch.isfinite(model(input_ids=other, labels=other, use_cache=False).loss)
    model.eval()
    with torch.no_grad():                                      # eval: eager
        assert torch.isfinite(model(input_ids=ids, use_cache=False).logits).all()
    model.train()
    cuda_graph.release_body(model)
    assert_same(step(model, ids), ref)


def test_graph_capture_with_the_fused_kernels_on():
    """The Liger / xformers custom ops are capturable too (their results are compared with the same switches, eagerly)."""
    from budgie2 import kernels
    saved = dict(kernels.FLAGS)
    try:
        kernels.configure(liger=True, xformers=True)
        model, ids = fresh()
        ref = step(model, ids)
        cuda_graph.capture_body(model, B, T, warmup=2)
        assert_same(step(model, ids), ref, tol=1e-4)
        cuda_graph.release_body(model)
    finally:
        kernels.FLAGS.update(saved)


def test_graph_gradients_accumulate_over_micro_steps():
    model, ids = fresh()
    ref = step(model, ids)
    cuda_graph.capture_body(model, B, T, warmup=2)
    model.zero_grad(set_to_none=True)
    for _ in range(2):
        out = model(input_ids=ids, labels=ids, use_cache=False)
        (out.loss * 8.0).backward()
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.allclose(p.grad, 2 * ref[1][n], rtol=1e-4, atol=1e-6), n
    cuda_graph.release_body(model)
