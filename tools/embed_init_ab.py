"""A/B check of embed_init on CPU: a one-block Budgie 2 at the real width (1280) trained from random embeddings vs
from Qwen embeddings, same seed, data and learning rate (docs/embedding-init.md has the numbers).

    python tools/embed_init_ab.py prepare --out DIR      # DIR/train.npy, DIR/val.npy from Budgie 1's corpus (read-only)
    python tools/embed_init_ab.py run --data DIR --arm random --steps 300 > random.json
    python tools/embed_init_ab.py run --data DIR --arm qwen --qwen Qwen/Qwen3.5-2B --steps 300 > qwen.json
    python tools/embed_init_ab.py init-loss --data DIR   # step-0 loss and logit scale, full default config

`prepare` samples documents from five English categories of /home/hugo/dolma_data/budgie_mix (fineweb_edu,
finephrase, web_hq, wiki, books), decodes them with Budgie 1's tokenizer and re-encodes them with Budgie 2's, each
document as `<|endoftext|> text` (tools/vocab_order.py's sampling and special-token rewriting).

The loss in `run` is the model's own adaptive-softmax loss, computed with each tail cluster scored only for the tokens
in it (as the fused path does; head.AdaptiveSoftmaxHead._fused_parts) instead of for every token, which is the same
value and ~3x faster on CPU; it is checked against model(..., labels=...).loss at step 0.
"""

import argparse
import importlib.util
import json
import multiprocessing as mp
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
if "budgie2" not in sys.modules:                       # the repository root as the package, as tests/conftest.py does
    spec = importlib.util.spec_from_file_location("budgie2", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    sys.modules["budgie2"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sys.modules["budgie2"])
from budgie2 import Budgie2Config, Budgie2ForCausalLM  # noqa: E402
from budgie2.embed_init import init_adaptive_from_qwen, load_qwen_embeddings  # noqa: E402

CATEGORIES = {"fineweb_edu": 0.35, "finephrase": 0.25, "web_hq": 0.15, "wiki": 0.10, "books": 0.15}
BUDGIE1_TOKENIZER = "/home/hugo/hsa-transformers/tokenizer/tokenizer.json"


def _vocab_order_module():
    spec = importlib.util.spec_from_file_location("vocab_order", ROOT / "tools" / "vocab_order.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _encode(task):
    cat, path, spans = task
    from tokenizers import Tokenizer
    vo = _vocab_order_module()
    old, new = Tokenizer.from_file(BUDGIE1_TOKENIZER), Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))
    arr = np.memmap(path, dtype=np.uint16, mode="r")
    texts = [vo.to_budgie2_text(old.decode(arr[a:b].tolist(), skip_special_tokens=False)) for a, b in spans]
    out = []
    for enc in new.encode_batch(texts, add_special_tokens=False):
        out.append(Budgie2Config().bos_token_id)
        out.extend(enc.ids)
    return out


def prepare(args):
    vo = _vocab_order_module()
    manifest = json.loads(pathlib.Path(vo.MANIFEST).read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    for name, total, seed in (("train", args.train_tokens, 1), ("val", args.val_tokens, 2)):
        rng, tasks = np.random.default_rng(seed), []
        for cat, share in CATEGORIES.items():
            tasks += vo.sample_spans(cat, manifest["categories"][cat], total * share, 2048, rng, 100_000)
        with mp.Pool(args.workers) as pool:
            ids = np.array([t for part in pool.map(_encode, tasks) for t in part], dtype=np.int32)
        np.save(args.out / f"{name}.npy", ids)
        print(f"{name}: {len(ids):,} Budgie 2 tokens", flush=True)


def small_config():
    """One block of (KDA, SWA) at the real width, a one-hidden-layer FFN of 1024, no Engram."""
    return Budgie2Config(block_pattern=("KDA", "SWA"), num_blocks=1, intermediate_size=(1024,), ffn_hidden_layers=1,
                         engram_orders=(), kda_state_dtype="float32", max_position_embeddings=4096)


def build(cfg, arm, qwen, seed):
    torch.manual_seed(seed)
    model = Budgie2ForCausalLM(cfg)
    model.model.embed.set_vocab_order(np.load(ROOT / "tokenizer" / "vocab_order.npy"))
    info = None
    if arm == "qwen":
        info = init_adaptive_from_qwen(model, load_qwen_embeddings(qwen), cache_dir=None)
    return model, info


def fast_loss(model, ids):
    """Mean next-token NLL of the model's adaptive softmax, each tail cluster scored only for its own tokens."""
    hidden = model.model(input_ids=ids).last_hidden_state
    head, table = model.head, model.model.embed.adaptive
    h = hidden[:, :-1].reshape(-1, hidden.shape[-1])
    rank = table.rank_of[ids[:, 1:].reshape(-1)]
    total = h.new_zeros((), dtype=torch.float32)
    for rows, x, w, t in head._fused_parts(h, rank >= 0, rank, table):
        total = total + F.cross_entropy(head._cap(x @ w.t()), t, reduction="sum")
    return total / rank.numel()


def batches(stream, seq, batch, rng):
    starts = rng.integers(0, len(stream) - seq, batch)
    return torch.from_numpy(np.stack([stream[s:s + seq] for s in starts]).astype(np.int64))


@torch.no_grad()
def evaluate(model, val):
    model.eval()
    losses = [fast_loss(model, v).item() for v in val]
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def logit_stats(model, ids):
    """Statistics of the first-cluster logits (before the soft cap) and the loss, for one batch."""
    hidden = model.model(input_ids=ids).last_hidden_state
    table = model.model.embed.adaptive
    h = hidden[:, :-1].reshape(-1, hidden.shape[-1])
    head = h @ table.tok[0].weight.t()
    p = torch.softmax(model.head._cap(head), -1)
    return {"loss": fast_loss(model, ids).item(), "logit_std": head.std().item(), "logit_absmax": head.abs().max().item(),
            "top1_prob_mean_in_cluster0": p.max(-1).values.mean().item(),
            "hidden_rms": h.pow(2).mean().sqrt().item(),
            "embedding_rms_cluster0": table.tok[0].weight.pow(2).mean().sqrt().item()}


def run(args):
    torch.set_num_threads(args.threads)
    train, val_stream = np.load(args.data / "train.npy"), np.load(args.data / "val.npy")
    vrng = np.random.default_rng(123)
    val = [batches(val_stream, args.seq, args.batch, vrng) for _ in range(args.val_batches)]
    model, info = build(small_config(), args.arm, args.qwen, args.seed)
    model.train()
    with torch.no_grad():
        ref, mine = model(val[0], labels=val[0]).loss.item(), fast_loss(model, val[0]).item()
    assert abs(ref - mine) < 1e-3 * max(1.0, abs(ref)), (ref, mine)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    rng = np.random.default_rng(args.seed)
    log = {"arm": args.arm, "qwen": args.qwen if args.arm == "qwen" else None, "lr": args.lr, "seq": args.seq,
           "batch": args.batch, "init": logit_stats(model, val[0]), "init_info": info, "eval": {}, "train": {}}
    eval_at = {0, *range(args.eval_every, args.steps + 1, args.eval_every)}
    t0, recent = time.time(), []
    for step in range(args.steps + 1):
        if step in eval_at:
            log["eval"][step] = evaluate(model, val)
            print(f"[{args.arm}] step {step} val {log['eval'][step]:.4f} ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
        if step == args.steps:
            break
        loss = fast_loss(model, batches(train, args.seq, args.batch, rng))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        recent.append(loss.item())
        if (step + 1) % args.eval_every == 0:
            log["train"][step + 1] = float(np.mean(recent))
            recent = []
    log["seconds"] = time.time() - t0
    print(json.dumps(log, indent=1))


def init_loss(args):
    """Step-0 loss and logit scale of the full default config, random vs Qwen-initialized embeddings."""
    torch.set_num_threads(args.threads)
    val_stream = np.load(args.data / "val.npy")
    ids = batches(val_stream, args.seq, args.batch, np.random.default_rng(123))
    out = {}
    for arm in ("random", "qwen"):
        model, _ = build(Budgie2Config(), arm, args.qwen, args.seed)
        out[arm] = logit_stats(model.eval(), ids)
        print(arm, out[arm], file=sys.stderr, flush=True)
        del model
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--train-tokens", type=float, default=3.2e6)
    p.add_argument("--val-tokens", type=float, default=1.5e5)
    p.add_argument("--workers", type=int, default=32)
    for name in ("run", "init-loss"):
        p = sub.add_parser(name)
        p.add_argument("--data", type=pathlib.Path, required=True)
        p.add_argument("--qwen", default="Qwen/Qwen3.5-2B")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--threads", type=int, default=24)
        p.add_argument("--seq", type=int, default=256)
        p.add_argument("--batch", type=int, default=8 if name == "run" else 4)
        if name == "run":
            p.add_argument("--arm", choices=("random", "qwen"), required=True)
            p.add_argument("--steps", type=int, default=300)
            p.add_argument("--lr", type=float, default=5e-4)
            p.add_argument("--warmup", type=int, default=20)
            p.add_argument("--eval-every", type=int, default=25)
            p.add_argument("--val-batches", type=int, default=8)
    args = ap.parse_args()
    {"prepare": prepare, "run": run, "init-loss": init_loss}[args.cmd](args)


if __name__ == "__main__":
    main()
