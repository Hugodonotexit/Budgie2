"""Depth growth: a stage starts with fewer blocks and appends blocks at the steps of its growth table (Stage.growth).

Every block has the same layout (config.block_pattern), so a model of n blocks is the full model's first n blocks and
growth appends blocks at the top. What depends on the depth:

  * KV sharing (config.kv_share): blocks 2, 4, ... read the MQA / CSA K/V of the block before them. A model of n blocks
    keeps the full model's entries whose reader exists, which is exactly the default sharing for n blocks; an odd n
    ends with an owner block that nobody reads, which is valid.
  * Engram injections (config.engram_layers, default 0 / 20 / 60): an injection sits in front of the same layer at
    every depth and exists once the model is deep enough for it (4 blocks: 0 and 20; 7 and 10 blocks: 0, 20 and 60).
    Injection points never move, so growth leaves the existing ones computing what they did.
  * KDA half-lives (kda.kda_half_lives): the grid is laid out for the full model's KDA layers at every depth
    (config.kda_half_life_layers), so a layer keeps its half-lives when blocks are added.

A new block starts as a copy of a trained block (`stack`, after the "stacking" growth of Gong et al. 2019 and Du et
al. 2024). With k new blocks, block b copies block b - d, d the smallest even number >= k that the old stack can
supply: the top k blocks, shifted down by one when k is odd, so that an owner block (even index) copies an owner and a
reader copies a reader (a reader has no K/V projections to give an owner). 4 -> 7 copies blocks 0, 1, 2; 7 -> 10
copies blocks 3, 4, 5. `stack_zero` makes the same copies and then zeroes their output projections (every mixer's
o_proj and the FFN's last layer), so the grown model computes exactly what the old one did and the new blocks start
contributing through their gradients. A new Engram injection (not a copy of anything) starts with its value
projection at zero in both modes, for the same reason. The vocabulary order (the rank_of buffer), the adaptive
embedding, the head and every existing parameter are carried over unchanged.

The grown model is a new Budgie2ForCausalLM built from the config for the new depth (initialised from `seed`, so every
rank builds the same one), with the old weights loaded into it; the trainer then moves it to the GPU and rebuilds the
optimizer (old parameters keep their state, new ones start fresh).
"""

import re

import torch

from ..configuration_budgie2 import Budgie2Config
from ..modeling_budgie2 import Budgie2ForCausalLM

GROWTH_INITS = ("stack", "stack_zero")


def model_kwargs(base, blocks):
    """Budgie2Config keyword arguments of the `blocks`-block version of the full model given by `base` (Budgie2Config
    fields; num_blocks there, default 10, is the full depth). See the module docstring for what changes."""
    full = Budgie2Config(**base)
    if not 1 <= blocks <= full.num_blocks:
        raise ValueError(f"cannot build {blocks} blocks of a {full.num_blocks}-block model")
    n_layers = blocks * len(full.block_pattern)
    kw = dict(base, num_blocks=blocks, kda_half_life_layers=full.kda_half_life_layers or len(full.kda_layers()))
    if full.has_engram:
        kw["engram_layers"] = [i for i in full.engram_layers if i < n_layers]
    kw["kv_share"] = {r: o for r, o in full.kv_share.items() if r < n_layers}
    w = full.intermediate_size
    if isinstance(w, list) and w and isinstance(w[0], list):        # per-block or per-layer FFN shapes
        kw["intermediate_size"] = w[:blocks] if len(w) == full.num_blocks else w[:n_layers]
    return kw


def source_block(b, n_old, n_new):
    """The old block that new block b copies (module docstring)."""
    k = n_new - n_old
    d = k + k % 2
    while d > n_old:
        d -= 2
    return b - d if d > 0 else n_old - 1


def output_names(model, layers):
    """Names of the output projections of decoder layers `layers`: each mixer's o_proj and its FFN's last Linear."""
    out = []
    for i in layers:
        layer = model.model.layers[i]
        out.append(f"model.layers.{i}.mixer.o_proj.weight")
        out.append(f"model.layers.{i}.ffn.layers.{len(layer.ffn.layers) - 1}.weight")
    return out


@torch.no_grad()
def grow(model, blocks, base, init="stack", seed=0):
    """A new model of `blocks` blocks (CPU, fp32) holding `model`'s weights plus new blocks initialised by `init`
    (module docstring). Returns (new model, {new block: source block}, names of parameters that started fresh)."""
    if init not in GROWTH_INITS:
        raise ValueError(f"growth_init must be one of {GROWTH_INITS}, not {init!r}")
    n_old, per = model.config.num_blocks, len(model.config.block_pattern)
    if blocks <= n_old:
        raise ValueError(f"growth from {n_old} to {blocks} blocks")
    old = {k: v.detach().to("cpu", torch.float32 if v.is_floating_point() else v.dtype)
           for k, v in model.state_dict().items()}
    torch.manual_seed(seed)
    new = Budgie2ForCausalLM(Budgie2Config(**model_kwargs(base, blocks)))
    sd = new.state_dict()
    missing = [k for k in old if k not in sd or sd[k].shape != old[k].shape]
    if missing:
        raise RuntimeError(f"the grown model lacks or reshapes old weights: {missing[:5]}")
    for k, v in old.items():
        sd[k].copy_(v)
    sources, fresh = {}, []
    layer_rx = re.compile(r"^model\.layers\.(\d+)\.(.*)$")
    for b in range(n_old, blocks):
        src = sources[b] = source_block(b, n_old, blocks)
        shift = (b - src) * per
        for k in sd:
            m = layer_rx.match(k)
            if not m or not b * per <= int(m.group(1)) < (b + 1) * per:
                continue
            src_key = f"model.layers.{int(m.group(1)) - shift}.{m.group(2)}"
            if src_key in old and old[src_key].shape == sd[k].shape:
                sd[k].copy_(old[src_key])
            else:
                fresh.append(k)
    if init == "stack_zero":
        for name in output_names(new, range(n_old * per, blocks * per)):
            sd[name].zero_()
    for k in sd:                                             # new Engram injections start silent
        m = re.match(r"^model\.engram\.(\d+)\.v_proj\.weight$", k)
        if m and k not in old:
            sd[k].zero_()
            fresh.extend(n for n in sd if n.startswith(f"model.engram.{m.group(1)}."))
    return new, sources, fresh


def new_block_regex(config, first_new_block):
    """Regex of the parameters of blocks first_new_block .. num_blocks - 1 (what trains during a growth freeze), plus
    the Engram injections in front of their layers."""
    per = len(config.block_pattern)
    first = first_new_block * per
    layers = "|".join(str(i) for i in range(first, config.num_hidden_layers))
    inj = [str(j) for j, i in enumerate(config.engram_layers) if i >= first] if config.has_engram else []
    alts = [rf"layers\.(?:{layers})\."] + ([rf"engram\.(?:{'|'.join(inj)})\."] if inj else [])
    return rf"^model\.(?:{'|'.join(alts)})"
