"""Engram host offload (engram_offload.py), on the CPU: the offloaded forward equals the plain one, a training step
equals AdamW on the in-memory tables for the rows read (and leaves the rest alone), several steps follow the
sparse-Adam rule, micro-batches accumulate, staleness 0 / 1 read what they promise, caching and decoding are
unaffected, and two gloo ranks agree with one process training on both batches."""

import os
import pathlib
import socket
import subprocess
import sys

import pytest
import torch

from budgie2 import Budgie2Config, Budgie2ForCausalLM
from budgie2.documents import positions
from budgie2.engram import EngramMemory
from budgie2.engram_offload import HostEngramStore
from test_model import exact_model, tiny_config, tiny_model, tokens

LR, BETAS, EPS, WD = 0.05, (0.9, 0.99), 1e-8, 0.1


def offloaded_pair(seed=0, **kw):
    """Two identical tiny models in training mode, the second offloaded."""
    return tiny_model(seed, **kw).train(), tiny_model(seed, engram_offload=True, **kw).train()


def table_weights(model):
    return [t.weight for t in model.model.embed.engram.tables]


def memory_config(**kw):
    """An EngramMemory small enough that batches share rows (two orders and heads, document starts)."""
    return tiny_config(engram_orders=(2, 3), engram_heads=2, engram_buckets=40, engram_dim=3, **kw)


def batch(seed, B=2, T=9, vocab=50):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(2, vocab, (B, T), generator=g)
    starts = torch.zeros(B, T, dtype=torch.bool)
    starts[0, T // 2] = True
    return ids, starts


def memory_loss(mem, ids, starts, seed):
    """A fixed random linear function of the memory vectors."""
    out = mem(ids, sample_pos=positions(starts))
    w = torch.randn(out.shape, generator=torch.Generator().manual_seed(1000 + seed))
    return (out * w).sum()


def lazy_adam_reference(weights, grads, touched, state, lr, scale=1.0):
    """The sparse rule written densely: rows in `touched` take an AdamW step with their own step count; the rest
    are left exactly as they are (weights, moments, counts)."""
    for w, g, rows, (m, v, t) in zip(weights, grads, touched, state):
        g = g * scale
        mask = torch.zeros(len(w), dtype=torch.bool)
        mask[rows] = True
        t[mask] += 1
        m[mask] = m[mask] * BETAS[0] + (1 - BETAS[0]) * g[mask]
        v[mask] = v[mask] * BETAS[1] + (1 - BETAS[1]) * g[mask] ** 2
        tt = t[mask].double()[:, None]
        mhat = m[mask] / (1 - BETAS[0] ** tt).float()
        vhat = v[mask] / (1 - BETAS[1] ** tt).float()
        w.data[mask] = w.data[mask] * (1 - lr * WD) - lr * mhat / (vhat.sqrt() + EPS)


def touched_rows(mem, batches):
    """Per table, the rows the micro-batches read."""
    ids = torch.cat([mem.bucket_ids_for(i, positions(s)).reshape(-1) for i, s in batches]).unique()
    return [ids[(ids >= j * mem.buckets) & (ids < (j + 1) * mem.buckets)] - j * mem.buckets for j in range(len(mem.tables))]


def test_offloaded_tables_stay_on_the_host_in_fp32():
    plain, off = offloaded_pair()
    plain.double(), off.double()
    assert all(w.dtype == torch.float64 for w in table_weights(plain))
    assert all(w.dtype == torch.float32 and w.device.type == "cpu" for w in table_weights(off))
    assert off.model.embed.engram.tables[0].weight.data_ptr() != plain.model.embed.engram.tables[0].weight.data_ptr()


def test_store_needs_the_offload_config():
    with pytest.raises(ValueError, match="engram_offload"):
        HostEngramStore(tiny_model(), "cpu")


def test_offloaded_step_equals_adamw_on_the_rows_read():
    plain, off = offloaded_pair()
    store = HostEngramStore(off, "cpu", lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)
    assert store.ignored_parameter_names == [f"model.embed.engram.tables.{j}.weight" for j in range(3)]
    assert not any(p.requires_grad for p in table_weights(off))
    before = [w.detach().clone() for w in table_weights(off)]
    ids = tokens(2, 40, bos_at=(17,))
    starts = torch.zeros_like(ids, dtype=torch.bool)
    starts[1, 25] = True
    store.prefetch(ids, starts)
    loss_off = off(ids, labels=ids, document_starts=starts).loss
    loss_plain = plain(ids, labels=ids, document_starts=starts).loss
    assert torch.equal(loss_off, loss_plain)                     # the rows read are exactly the table's
    loss_off.backward()
    loss_plain.backward()
    dense = {n: p for n, p in plain.named_parameters()}
    for n, p in off.named_parameters():
        if p.requires_grad:
            assert torch.equal(p.grad, dense[n].grad), n
    # the row gradients are the table's gradient rows; rows never read have none
    grads = torch.cat([w.grad for w in table_weights(plain)])
    rows = store._current.rows
    assert torch.equal(store._current.grad, grads[rows])
    unread = torch.ones(len(grads), dtype=torch.bool)
    unread[rows] = False
    assert not grads[unread].any()

    torch.optim.AdamW(table_weights(plain), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD).step()
    store.step()
    store.synchronize()
    for j, (w_off, w_plain, w0) in enumerate(zip(table_weights(off), table_weights(plain), before)):
        read = (rows[(rows >= j * 64) & (rows < (j + 1) * 64)] - j * 64)
        mask = torch.zeros(64, dtype=torch.bool)
        mask[read] = True
        torch.testing.assert_close(w_off[mask], w_plain.detach()[mask], rtol=1e-6, atol=1e-7)
        assert torch.equal(w_off[~mask], w0[~mask])              # not read: untouched (dense AdamW decays them)
        torch.testing.assert_close(w_plain.detach()[~mask], w0[~mask] * (1 - LR * WD))
    assert int(store.steps.sum()) == len(rows)
    store.close()


def test_steps_and_micro_batches_follow_the_sparse_rule():
    """Three steps of two micro-batches each, a loss scale through grad_scale, against the dense reference."""
    torch.manual_seed(0)
    plain = EngramMemory(memory_config())
    torch.manual_seed(0)
    off = EngramMemory(memory_config(engram_offload=True))
    store = HostEngramStore(off, "cpu", lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)
    state = [(torch.zeros_like(t.weight), torch.zeros_like(t.weight), torch.zeros(len(t.weight), dtype=torch.long))
             for t in plain.tables]
    for k in range(3):
        micro = [batch(10 * k), batch(10 * k + 1)]
        store.prefetch([i for i, _ in micro], [s for _, s in micro])
        for t in plain.tables:
            t.weight.grad = None
        for j, (ids, starts) in enumerate(micro):
            (memory_loss(off, ids, starts, j) * 8).backward()            # loss scale 8
            (memory_loss(plain, ids, starts, j) * 8).backward()
        store.step(grad_scale=torch.tensor(1 / 8))
        with torch.no_grad():
            lazy_adam_reference([t.weight for t in plain.tables], [t.weight.grad for t in plain.tables],
                                touched_rows(plain, micro), state, LR, scale=1 / 8)
    store.synchronize()
    for a, b in zip(off.tables, plain.tables):
        torch.testing.assert_close(a.weight, b.weight.detach(), rtol=1e-5, atol=1e-6)
    for j, (m, v, t) in enumerate(state):
        n = off.buckets
        assert torch.equal(store.steps[j * n:(j + 1) * n].long(), t)
        torch.testing.assert_close(store.exp_avg[j * n:(j + 1) * n], m, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("staleness", [0, 1])
def test_staleness(staleness):
    """Step 1's rows are prefetched while step 0 trains: synchronous, they carry step 0's update; staleness 1, not."""
    torch.manual_seed(0)
    off = EngramMemory(memory_config(engram_offload=True))
    store = HostEngramStore(off, "cpu", lr=LR, staleness=staleness)
    b0, b1 = batch(0), batch(1)
    original = [t.weight.clone() for t in off.tables]
    store.prefetch(*b0)
    memory_loss(off, *b0, 0).backward()
    store.prefetch(*b1)
    store.step()
    out = off(b1[0], sample_pos=positions(b1[1]))
    store.synchronize()
    updated = [t.weight.clone() for t in off.tables]
    for t, w in zip(off.tables, original if staleness else updated):
        t.weight.data = w
    off.eval()
    with torch.no_grad():
        expect = off(b1[0], sample_pos=positions(b1[1]))
    assert torch.equal(out.detach(), expect)
    assert not torch.equal(original[0], updated[0])
    if staleness:
        with pytest.raises(RuntimeError, match="one step"):
            store.prefetch(*b0)
            store.prefetch(*b1)


def test_synchronous_prefetch_before_the_forward_still_sees_the_update():
    """The documented order (prefetch step k + 1 before step k's forward) holds the gather back until step() has queued
    step k's update, so with staleness 0 step k + 1 reads the updated rows."""
    torch.manual_seed(0)
    off = EngramMemory(memory_config(engram_offload=True))
    store = HostEngramStore(off, "cpu", lr=LR, staleness=0)
    b0, b1 = batch(0), batch(1)
    store.prefetch(*b0)
    store.prefetch(*b1)                                        # queued behind step 0, before its forward
    memory_loss(off, *b0, 0).backward()
    store.step()
    out = off(b1[0], sample_pos=positions(b1[1]))              # step 1's training forward
    store.synchronize()
    off.eval()
    with torch.no_grad():
        expect = off(b1[0], sample_pos=positions(b1[1]))       # the updated tables
    assert torch.equal(out.detach(), expect)


def test_misuse_is_caught():
    torch.manual_seed(0)
    off = EngramMemory(memory_config(engram_offload=True))
    store = HostEngramStore(off, "cpu")
    ids, starts = batch(0)
    store.prefetch(ids)
    with pytest.raises(ValueError, match="prefetched"):
        off(ids[:, :5])
    off(ids).sum().backward()
    with pytest.raises(RuntimeError, match="call step"):
        off(ids)
    store.step()
    store.prefetch(ids)                                       # no document_starts prefetched, but given to forward
    with pytest.raises(ValueError, match="document_starts"):
        off(ids, sample_pos=positions(starts))


def test_document_starts_must_agree_between_prefetch_and_forward(monkeypatch):
    """Rows depend on the document starts. A forward without them after a prefetch with them would read other rows
    (refused); starts that mark no document after position 0 are no masking at all, for the model and the store alike."""
    torch.manual_seed(0)
    plain = EngramMemory(memory_config())
    torch.manual_seed(0)
    off = EngramMemory(memory_config(engram_offload=True))
    store = HostEngramStore(off, "cpu")
    ids, starts = batch(0)
    store.prefetch(ids, starts)
    with pytest.raises(ValueError, match="has none"):
        off(ids)
    store.close()

    store = HostEngramStore(off, "cpu")
    first_only = torch.zeros_like(starts)
    first_only[:, 0] = True
    store.prefetch(ids, first_only)                           # the model drops these (has_boundaries): sample_pos None
    assert torch.equal(off(ids), plain(ids))
    store.step(skip=True)

    monkeypatch.setenv("BUDGIE2_ENGRAM_CHECK", "1")
    store = HostEngramStore(off, "cpu")
    other = starts.clone()
    other[1, 3] = True
    store.prefetch(ids, other)
    with pytest.raises(ValueError, match="document_starts differ"):
        off(ids, sample_pos=positions(starts))
    store.close()


def test_store_state_resumes_training_exactly():
    """Tables plus store.state_dict() saved after two steps and loaded into a fresh model and store: the third step
    equals the uninterrupted run's."""
    def build():
        torch.manual_seed(0)
        mem = EngramMemory(memory_config(engram_offload=True))
        return mem, HostEngramStore(mem, "cpu", lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)

    def train(mem, store, k):
        ids, starts = batch(k)
        store.prefetch(ids, starts)
        memory_loss(mem, ids, starts, k).backward()
        store.step()

    mem, store = build()
    for k in range(2):
        train(mem, store, k)
    state = store.state_dict()                               # waits for the background update: the tables are final
    saved = {"tables": [t.weight.detach().clone() for t in mem.tables], "store": {k: v.clone() for k, v in state.items()}}
    train(mem, store, 2)
    store.synchronize()

    mem2, store2 = build()
    for t, w in zip(mem2.tables, saved["tables"]):
        t.weight.data.copy_(w)
    store2.load_state_dict(saved["store"])
    train(mem2, store2, 2)
    store2.synchronize()
    for a, b in zip(mem.tables, mem2.tables):
        assert torch.equal(a.weight, b.weight)
    assert torch.equal(store.steps, store2.steps) and torch.equal(store.exp_avg_sq, store2.exp_avg_sq)


def test_training_forward_without_a_store_is_refused():
    """Tables on the host and ids elsewhere, no store: a training forward would gather gradient-free and silently leave
    the tables untrained, so it raises; evaluation does not."""
    off = EngramMemory(memory_config(engram_offload=True)).train()
    ids, starts = batch(0)
    meta_ids = ids.to("meta")                              # any device other than the tables' (no GPU needed)
    with pytest.raises(RuntimeError, match="HostEngramStore"):
        off(meta_ids)
    store = HostEngramStore(off, "cpu")
    store.close()
    with pytest.raises(RuntimeError, match="HostEngramStore"):
        off(meta_ids)
    with torch.no_grad():
        off(ids)                                            # same device: the plain path (and the eval path below)
    off.eval()
    assert off(ids).shape[:2] == ids.shape


def test_training_forward_without_prefetch_gathers_synchronously():
    torch.manual_seed(0)
    plain = EngramMemory(memory_config())
    torch.manual_seed(0)
    off = EngramMemory(memory_config(engram_offload=True))
    store = HostEngramStore(off, "cpu", lr=LR, betas=BETAS, eps=EPS)
    ids, starts = batch(3)
    memory_loss(off, ids, starts, 0).backward()
    memory_loss(plain, ids, starts, 0).backward()
    store.step()
    torch.optim.Adam([t.weight for t in plain.tables], lr=LR, betas=BETAS, eps=EPS).step()
    store.synchronize()
    rows = touched_rows(plain, [(ids, starts)])
    for a, b, r in zip(off.tables, plain.tables, rows):
        torch.testing.assert_close(a.weight[r], b.weight.detach()[r], rtol=1e-6, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("staleness", [0, 1])
def test_gpu_store_equals_the_cpu_store(staleness):
    """On a GPU (pinned buffers, side-stream copies, background update): the memory vectors equal the plain GPU
    lookup's, and three steps leave the same tables and moments as the all-CPU store."""
    dev = torch.device("cuda")
    torch.manual_seed(0)
    plain = EngramMemory(memory_config()).to(dev)
    mems, stores = [], []
    for device in (dev, "cpu"):
        torch.manual_seed(0)
        mems.append(EngramMemory(memory_config(engram_offload=True)).to(dev))
        stores.append(HostEngramStore(mems[-1], device, lr=LR, betas=BETAS, eps=EPS, weight_decay=WD,
                                      staleness=staleness))
    batches = [batch(k) for k in range(4)]
    for store in stores:
        store.prefetch(*batches[0])
    for k in range(3):
        ids, starts = batches[k]
        for mem, store in zip(mems, stores):
            if staleness:
                store.prefetch(*batches[k + 1])
            x = ids.to(store.device)
            pos = positions(starts).to(store.device)
            out = mem(x, sample_pos=pos)
            if store.device.type == "cuda" and k == 0:
                assert torch.equal(out, plain(x, sample_pos=pos))
            (out * torch.randn(out.shape, generator=torch.Generator().manual_seed(k)).to(out.device)).sum().backward()
            if not staleness:
                store.prefetch(*batches[k + 1])
            store.step(grad_scale=torch.tensor(0.5, device=store.device))
    for store in stores:
        store.synchronize()
    for a, b in zip(*(m.tables for m in mems)):
        torch.testing.assert_close(a.weight, b.weight, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(stores[0].exp_avg_sq, stores[1].exp_avg_sq, rtol=1e-6, atol=1e-12)
    for store in stores:
        store.close()


def test_decoding_with_offloaded_tables_matches_the_plain_model():
    plain = exact_model()
    off = exact_model(engram_offload=True)
    store = HostEngramStore(off, "cpu")
    ids = tokens(2, 41, bos_at=(20,))
    with torch.no_grad():
        full = plain(ids, use_cache=False).logits
        assert torch.equal(off(ids, use_cache=False).logits, full)
        out = off(ids[:, :9], use_cache=True)
        cache, parts = out.past_key_values, [out.logits]
        for t in range(9, ids.shape[1], 4):
            out = off(ids[:, t:t + 4], past_key_values=cache, use_cache=True)
            parts.append(out.logits)
    assert (torch.cat(parts, 1) - full).abs().max() < 1e-10
    store.close()


def test_save_and_reload_offloaded(tmp_path):
    model = tiny_model(engram_offload=True)
    model.save_pretrained(tmp_path)
    again = Budgie2ForCausalLM.from_pretrained(tmp_path).eval()
    assert again.config.engram_offload
    for a, b in zip(table_weights(model), table_weights(again)):
        assert b.device.type == "cpu" and b.dtype == torch.float32 and torch.equal(a, b)
    ids = tokens(2, 30)
    with torch.no_grad():
        assert torch.equal(model(ids).logits, again(ids).logits)


_GLOO_WORKER = r'''
import os, sys, torch
import torch.distributed as dist
sys.path.insert(0, sys.argv[1])
import conftest  # noqa: loads budgie2
from budgie2.engram import EngramMemory
from budgie2.engram_offload import HostEngramStore
from test_engram_offload import BETAS, EPS, LR, WD, batch, memory_config, memory_loss
rank, out = int(os.environ["RANK"]), sys.argv[2]
dist.init_process_group("gloo", rank=rank, world_size=2)
torch.manual_seed(0)
mem = EngramMemory(memory_config(engram_offload=True))
store = HostEngramStore(mem, "cpu", lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)
for k in range(2):
    ids, starts = batch(100 * k + rank)            # each rank its own batch
    store.prefetch(ids, starts)
    memory_loss(mem, ids, starts, rank).backward()
    norm = store.grad_norm_sq()
    store.step()
store.synchronize()
torch.save({"tables": [t.weight for t in mem.tables], "steps": store.steps, "norm": norm,
            "union": store.stats["union_rows"]}, out)
dist.destroy_process_group()
'''


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_two_gloo_ranks_equal_one_process_on_both_batches(tmp_path):
    tests = pathlib.Path(__file__).resolve().parent
    script = tmp_path / "worker.py"
    script.write_text(_GLOO_WORKER)
    env = dict(os.environ, MASTER_ADDR="127.0.0.1", MASTER_PORT=str(_free_port()), WORLD_SIZE="2",
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2")
    procs = [subprocess.Popen([sys.executable, str(script), str(tests), str(tmp_path / f"rank{r}.pt")],
                              env=dict(env, RANK=str(r)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for r in range(2)]
    logs = [p.communicate(timeout=300)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs), "\n".join(logs)
    r0, r1 = (torch.load(tmp_path / f"rank{r}.pt") for r in range(2))
    for a, b in zip(r0["tables"], r1["tables"]):
        assert torch.equal(a, b)                       # the replicas stay bit-identical
    assert torch.equal(r0["steps"], r1["steps"]) and torch.equal(r0["norm"], r1["norm"])

    # one process, both batches, the loss averaged over the ranks (DDP's gradient average)
    torch.manual_seed(0)
    plain = EngramMemory(memory_config())
    state = [(torch.zeros_like(t.weight), torch.zeros_like(t.weight), torch.zeros(len(t.weight), dtype=torch.long))
             for t in plain.tables]
    for k in range(2):
        micro = [batch(100 * k), batch(100 * k + 1)]
        for t in plain.tables:
            t.weight.grad = None
        loss = sum(memory_loss(plain, ids, starts, r) for r, (ids, starts) in enumerate(micro)) / 2
        loss.backward()
        if k == 1:
            grad_sq = sum(t.weight.grad.square().sum() for t in plain.tables)
            torch.testing.assert_close(r0["norm"], grad_sq)
            assert r0["union"] == sum(len(r) for r in touched_rows(plain, micro))
        with torch.no_grad():
            lazy_adam_reference([t.weight for t in plain.tables], [t.weight.grad for t in plain.tables],
                                touched_rows(plain, micro), state, LR)
    for a, b in zip(r0["tables"], plain.tables):
        torch.testing.assert_close(a, b.weight.detach(), rtol=1e-5, atol=1e-6)
    n = plain.buckets
    assert torch.equal(r0["steps"].long(), torch.cat([t for _, _, t in state]))
