"""Distillation end to end on a GPU with the real Qwen3.5-0.8B teacher (skipped without CUDA or without the
checkpoint in the local Hugging Face cache): the mapped teacher distribution on student-tokenized English text, the
fast mapped head against vocab_map's dense mapping, fp16 against fp32, and teacher server + client + kd_loss
training a tiny student. Run with -s to see the numbers:

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -m pytest -s tests/test_kd_gpu.py
"""

import glob
import pathlib
import threading

import numpy as np
import pytest
import torch

from budgie2 import Budgie2ForCausalLM
from budgie2.configuration_budgie2 import DOC_START_ID, PAD_ID, VOCAB_SIZE

SNAPSHOTS = glob.glob(str(pathlib.Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/*/config.json"))
pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and SNAPSHOTS), reason="needs CUDA and Qwen3.5-0.8B cached")
TOKENIZER = pathlib.Path(__file__).resolve().parents[1] / "tokenizer"

DOCS = [
    "The capital of France is Paris. It is known for the Eiffel Tower, which was built for the World's Fair in 1889 "
    "and was at first criticised by many of the city's artists. Today it is one of the most visited monuments in the "
    "world, and millions of people climb its stairs or ride its lifts every year.",
    "To make a simple loaf of bread, mix flour, water, salt and yeast into a dough. Knead it for about ten minutes, "
    "until it is smooth and elastic, then leave it to rise in a warm place for an hour. Shape the loaf, let it rise "
    "again, and bake it in a hot oven until the crust is golden brown and the bottom sounds hollow when tapped.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n    for _ in range(n):\n"
    "        a, b = b, a + b\n    return a\n\n\nprint(fibonacci(10))\n",
    "Photosynthesis is the process by which green plants use sunlight to turn carbon dioxide and water into glucose "
    "and oxygen. It takes place mainly in the leaves, inside small structures called chloroplasts, which contain the "
    "green pigment chlorophyll.",
]


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TOKENIZER)


@pytest.fixture(scope="module")
def batch(tok):
    """Two rows of 128 student tokens, each a packed stream of documents (each starting with <|endoftext|>),
    padded with <|pad|>."""
    rows = [sum((tok(d).input_ids for d in DOCS[:2]), []), sum((tok(d).input_ids for d in DOCS[2:]), [])]
    T = 128
    ids = np.full((2, T), PAD_ID, np.int64)
    for r, row in enumerate(rows):
        ids[r, :min(T, len(row))] = row[:T]
    return ids


@pytest.fixture(scope="module")
def teacher():
    from budgie2.kd.teacher import Teacher
    return Teacher(str(pathlib.Path(SNAPSHOTS[0]).parent), device="cuda:0", dtype=torch.float16, k=64)


def test_mapped_teacher_distribution(teacher, batch, tok):
    out = teacher(batch)
    valid = out["valid"].cpu()
    total = torch.logaddexp(torch.logsumexp(out["logp"].float(), -1), out["logp_rest"].float()).cpu()
    print(f"\nmapped top-64 + rest: max |log total| {total[valid].abs().max():.2e}; "
          f"mean top-64 mass {out['logp'].float().exp().sum(-1).cpu()[valid].mean():.4f}")
    assert total[valid].abs().max() < 5e-3                         # the mapped distribution sums to 1
    ids = torch.as_tensor(batch)
    assert valid[ids == PAD_ID].sum() == 0 and not valid[:, -1].any()
    # The teacher's argmax against the real next token, and a sensible continuation of the first document.
    top1 = out["ids"][..., 0].cpu().long()
    hits = (top1[:, :-1] == ids[:, 1:])[valid[:, :-1]]
    print(f"teacher argmax = actual next token at {hits.float().mean():.1%} of {hits.numel()} valid positions")
    assert hits.float().mean() > 0.4
    pos = len(tok("The capital of France is").input_ids) - 1
    top5 = [tok.decode([int(t)]) for t in out["ids"][0, pos, :5].cpu()]
    p5 = out["logp"][0, pos, :5].float().exp().cpu().tolist()
    shown = "".join(tok.decode([int(t)]) for t in top1[0, 1:40])
    print("top 5 after '<|endoftext|>The capital of France is': "
          + ", ".join(f"{w!r} {p:.3f}" for w, p in zip(top5, p5)))
    print(f"argmax next token at each position of doc 1: {shown!r}")
    assert " Paris" in top5      # (Qwen3.5-0.8B itself ranks ' the' first there, ' Paris' second)


def test_mapped_head_equals_the_dense_mapping(teacher, batch):
    """MappedHead (the server's fast path) against vocab_map.topk_student on the full logits, on real states."""
    qwen, _ = teacher.maps.teacher_input_ids(torch.as_tensor(batch, device="cuda:0"))
    with torch.no_grad():
        h = teacher.model.model(input_ids=teacher.head.input_map[qwen], use_cache=False).last_hidden_state
        h = h.reshape(-1, teacher.model.config.hidden_size)
        nxt = torch.roll(torch.as_tensor(batch, device="cuda:0"), -1, 1).reshape(-1)
        fast = teacher.head.topk(h, 64, nxt)
        logits = teacher.model.lm_head(h)[:, teacher.head.input_map]        # back in Qwen id order
        dense = teacher.maps.topk_student(logits, 64, nxt)
        target = dense[3]
    same_ids = (fast[0] == dense[0].int()).float().mean()
    # The two paths multiply the same fp16 hidden states by the same fp16 LM-head rows in different kernels (the server's
    # permuted, chunked head against the full head indexed afterwards), so a logit can differ by one fp16 ulp at its
    # magnitude; Qwen's logits reach ~30 (ulp 2^-6 = 0.0156 for 16-32), and a log-probability moves by about that much
    # (measured worst slot: 0.014, a log-prob of -2.4). The bound is 2 ulp of the largest logit, over the slots whose ids
    # agree (where two near-tied tokens swap rank the slot holds different tokens: 0.2-0.3% of slots).
    agree = fast[0] == dense[0].int()
    top = logits.abs().max().float()
    ulp = 2.0 ** (torch.floor(torch.log2(top)) - 10)
    dlogp = (fast[1].float() - dense[1]).abs()[agree].max() / (2 * ulp)          # in units of the bound
    print(f"\nlargest |logit| {top.item():.1f}, fp16 ulp there {ulp.item():.4f}, worst |logp diff| {dlogp.item() * 2 * ulp.item():.4f}")
    # The rest is 1 - (top-k mass), ill-conditioned in log space when tiny: compare probabilities.
    drest = (fast[2].exp() - dense[2].exp()).abs().max() / (2 * ulp * dense[2].exp().max())     # in units of 2 ulp x the largest p_rest
    print(f"\nfast vs dense mapping: ids equal {same_ids:.2%}, max |logp diff| {dlogp:.2e}, max |p_rest diff| {drest:.2e}")
    finite = torch.isfinite(target)
    dtarget = (fast[3] - target)[finite].abs().max()
    print(f"drest (units of its bound) {drest.item():.3f}; target log-prob: max |diff| {dtarget:.2e}; teacher CE on the batch "
          f"{-teacher(batch)['target_logp'].nan_to_num(0).sum() / teacher(batch)['valid'].sum():.3f} nats")
    assert same_ids > 0.97 and dlogp < 1.0 and drest < 1.0 and dtarget < 2 * ulp
    assert torch.equal(torch.isfinite(fast[3]), finite)


def dense_mapped(teacher, batch):
    """The teacher's full mapped distribution [B * T, V] (vocab_map's dense path) and the validity mask [B * T]."""
    ids = torch.as_tensor(batch, device="cuda:0")
    qwen, mask = teacher.maps.teacher_input_ids(ids)
    with torch.no_grad():
        h = teacher.model.model(input_ids=teacher.head.input_map[qwen], use_cache=False).last_hidden_state
        logits = teacher.model.lm_head(h.reshape(-1, h.shape[-1]))[:, teacher.head.input_map]   # Qwen id order
        return teacher.maps.map_teacher_logprobs(logits), teacher(batch)["valid"].reshape(-1)


def test_fp16_teacher_close_to_fp32(teacher, batch):
    from budgie2.kd.teacher import Teacher
    ref = Teacher(teacher.model_id, device="cuda:0", dtype=torch.float32, k=64, maps=teacher.maps)
    lp16, valid = dense_mapped(teacher, batch)
    lp32, _ = dense_mapped(ref, batch)
    del ref
    torch.cuda.empty_cache()
    top1 = (lp16.argmax(-1) == lp32.argmax(-1))[valid].float().mean()
    kl = (lp32.exp() * (lp32 - lp16)).nan_to_num(0.0).sum(-1)[valid]      # over the whole Budgie vocabulary
    print(f"\nfp16 vs fp32 teacher: argmax agrees {top1:.2%}, KL(fp32 || fp16) mean {kl.mean():.2e} nats, max {kl.max():.2e}")
    assert top1 > 0.97 and kl.mean() < 1e-2


def test_server_pool_and_student_kd_loss(teacher, batch):
    from budgie2.kd.teacher import to_torch
    from budgie2.kd.teacher_server import TeacherPool, TeacherServer, prefetch
    from test_model import tiny_config

    server = TeacherServer(teacher.numpy, ("127.0.0.1", 0), b"gpu-test", name=teacher.name)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    torch.manual_seed(0)
    cfg = tiny_config(vocab_size=VOCAB_SIZE, adaptive_cutoffs=(20480, 49152, 98304), pad_token_id=PAD_ID,
                      bos_token_id=DOC_START_ID, eos_token_id=DOC_START_ID)
    student = Budgie2ForCausalLM(cfg).to("cuda:0").train()
    student.model.embed.set_vocab_order(np.load(TOKENIZER / "vocab_order.npy"))
    opt = torch.optim.Adam(student.parameters(), lr=3e-3)
    ids = torch.as_tensor(batch, device="cuda:0")
    labels = ids.masked_fill(ids == PAD_ID, -100)
    losses = []
    with TeacherPool([server.address], b"gpu-test", depth=2) as pool:
        for step, (b, kd) in enumerate(prefetch(pool, [{"input_ids": batch}] * 30, fraction=1.0)):
            assert (kd["teacher"] == 0).all()
            kd = to_torch(kd, "cuda:0")
            out = student(ids, labels=labels, kd_targets=kd, kd_alpha=1.0)
            opt.zero_grad()
            out.loss.backward()
            opt.step()
            losses.append((student.kd_loss.item(), student.kd_kl.item(), student.lm_loss.item()))
        stats = pool.stats()
    server.close()
    print(f"\npool: {stats}")
    print("student (tiny, KD only, alpha 1) kd_ce / kd_kl / nll: step 0 "
          + " / ".join(f"{x:.3f}" for x in losses[0]) + ", step 29 " + " / ".join(f"{x:.3f}" for x in losses[-1]))
    assert losses[-1][0] < 0.7 * losses[0][0] and losses[-1][2] < losses[0][2]
    assert VOCAB_SIZE == cfg.vocab_size and cfg.bos_token_id == DOC_START_ID


def test_offline_cache_matches_the_live_teacher(teacher, batch, tmp_path):
    """kd/cache.py with the real teacher: windows written through a server + pool and read back by content give the
    live result cut to the cache's k (for the same request shapes: bit-identical ids / log-probabilities / validity), and the cached targets are
    aligned (their argmax hits the actual next token as often as the live teacher's)."""
    import time
    from budgie2.kd import cache as kc
    from budgie2.kd.teacher_server import TeacherPool, TeacherServer

    class Rows:                              # the StagePool interface: one block per row, one window per block
        block = batch.shape[1]
        def __len__(self):
            return len(batch)
        def seq_len_at(self, g):
            return self.block
        def window(self, g, sub, L):
            return batch[g].astype(np.uint32), None, 0

    server = TeacherServer(teacher.numpy, ("127.0.0.1", 0), b"gpu-test", name=teacher.name)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with TeacherPool([server.address], b"gpu-test", depth=2) as pool:
        writer = kc.CacheWriter(tmp_path / "cache", k=32)
        t = time.perf_counter()
        written = kc.fill(writer, Rows(), pool, blocks_per_shard=1, rows_per_request=1)
        seconds = time.perf_counter() - t
        # the same request shapes as the writer's (a GPU forward of 2 rows is not bit-identical to 2 forwards of 1)
        rows = [kc.cut_k(pool.result(pool.submit(batch[r:r + 1])), 32) for r in range(len(batch))]
        live = {key: np.concatenate([x[key] for x in rows]) for key in rows[0]}
    server.close()
    reader = kc.CacheReader(tmp_path / "cache")
    with kc.CachedTeacher(reader) as client:
        got = client.result(client.submit(batch))
    assert (got["source"] == kc.SOURCE_CACHE).all() and len(written) == len(batch)
    for key in ("ids", "logp", "valid"):
        np.testing.assert_array_equal(got[key], live[key])
    v = live["valid"]
    np.testing.assert_array_equal(got["logp_rest"][v], live["logp_rest"][v])
    hit = lambda r: (r["ids"][:, :-1, 0] == batch[:, 1:])[v[:, :-1]].mean()
    size = reader.stats()["bytes"] / reader.stats()["tokens"]
    print(f"\ncache: {reader.stats()['tokens']} tokens, {size:.0f} B/token, argmax = next token {hit(got):.1%} "
          f"(live {hit(live):.1%}), write {reader.stats()['tokens'] / seconds:,.0f} tokens/s incl. warm-up")
    assert hit(got) == hit(live) > 0.4 and size == 164
