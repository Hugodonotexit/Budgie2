"""Choosing what to recompute in backward, and the micro-batch size, for a (depth, sequence length).

Gradient checkpointing trades arithmetic for memory per layer: a checkpointed layer keeps only its input in the forward
and runs its forward again in backward. The layer kinds differ a lot in what they save and what recomputing costs.
Constants below were fitted to the trainer's own peaks on the V100s (integration measurements 2026-12-06, 3 ranks, real
model, fp16, Triton CSA / HCA kernels on; tools/bench_speed_extras.py saved measured more for CSA / HCA before the
kernels existed):

    kind   saved for backward (KiB / token)   recompute (forward, relative)   recompute cost per KiB saved (relative)
    KDA    170                                1.0                            0.006
    SWA    57                                 0.6                            0.011
    SWD    52                                 0.6                            0.012
    MQA    54                                 0.7                            0.013
    CSA    172                                4.2                            0.024
    HCA    86                                 2.4                            0.028

so the cheapest memory is KDA (half of all layers: 170 KiB / token), then the local attentions, and the compressed kinds
are the dearest. `plan()` takes the memory budget of a GPU and, for every micro-batch size that divides the rows, finds
the cheapest prefix of that order whose estimated peak fits; of all fitting (micro-batch, set) pairs it returns the one
with the least modelled time per token. Measured on 4 blocks x 1,024 tokens (16 rows per GPU): micro-batch 16 recomputing
everything and micro-batch 4 recomputing KDA / SWA / SWD / MQA both ran at 8.5k tokens/s; micro-batch 2 recomputing only
KDA 4.3-5.8k; micro-batch 1 recomputing nothing 4.3k (graphed: 7.7k): the micro-batch size matters far more than the
recompute set, because a step is launch-bound below ~4 rows of 1,024 tokens. The model:
peak = static + tokens x (layers x residual + saved by the layers not recomputed + the largest single recomputed layer's
saved bytes as the working set + TOKEN_KIB) + head / loss transient.
"""

import dataclasses

KIB = 1024.0
GIB = 2.0 ** 30

# KiB per token saved for backward by one layer of the kind, and forward microseconds per token.
SAVED_KIB = {"KDA": 170.0, "SWA": 57.0, "SWD": 52.0, "MQA": 54.0, "CSA": 172.0, "HCA": 86.0}
FORWARD_US = {"KDA": 1.0, "SWA": 0.6, "SWD": 0.6, "MQA": 0.7, "CSA": 4.2, "HCA": 2.4}
RESIDUAL_KIB = 5.5               # the fp32 residual of one layer kept by a checkpointed layer (1280 x 4 B = 5.0, fitted 5.5)
TRANSIENT_GIB = 0.8              # the head / loss and allocator slack on top of the model
TOKEN_KIB = 80.0                 # per token of the micro-batch on top of the layers: embedding, head / KD loss chunks, the
                                 # targets (stage-1 run on the 3 V100s, 2026-12-07, KD on: 4 blocks x 1,024 at 16 rows peaked at
                                 # 12.6-12.7 GiB against the 11.4 estimated without this term, and 7 blocks x 2,048 at 6 rows,
                                 # which the estimate put at 14.5 of the 14.7 budget, ran out of memory in its first forward)
                                 # That fit was made with distillation on and the old KD loss, whose transient moved by up to ~1 GiB from
                                 # batch to batch (one 512-row chunk with every top-k token in the 87k-row last cluster: +0.95 GiB, a
                                 # typical one +0.2). The KD loss now has chunks of 512 first-cluster rows and 128 tail rows (head.py):
                                 # at most +0.24 GiB, and a whole 4 blocks x 16 x 1,024 micro-batch peaks at 10.85 GiB with and without
                                 # KD (tools/bench_kd_step.py), so KD needs no term of its own here (a flat +0.5 GiB would put the 10 x
                                 # 4,096 plan, estimated 14.2 of 14.7 GiB, over the budget).
# Cost model for the time per token: a layer's forward + backward costs BASE_US per token (4 blocks x 1,024 tokens, 16
# rows, recompute all: 5.1 s per 16,384 tokens), each recomputed layer adds its FORWARD_US, and every micro-batch pays
# LAUNCH_MS per layer in launches (one row without recompute: 0.7 s per micro-step against 1.4 s for four rows: ~0.47 s
# of launches for 40 layers, but micro-batches of 4 and 16 rows ran equally fast, so the middle of the two readings).
BASE_US = 5.6
LAUNCH_MS = 6.0
RECOMPUTE_LAUNCH = 0.5           # a recomputed layer launches about half again as many kernels
ORDER = ("KDA", "SWA", "SWD", "MQA", "CSA", "HCA")       # cheapest memory first


@dataclasses.dataclass
class Plan:
    micro_rows: int                  # rows per micro-batch (a divisor of the rows)
    kinds: tuple                     # layer kinds recomputed in backward
    peak_gib: float                  # estimated peak
    us_per_token: float              # modelled time

    def describe(self):
        return (f"micro-batch {self.micro_rows} row(s), recompute {list(self.kinds) or 'nothing'}, "
                f"estimated peak {self.peak_gib:.1f} GiB, modelled {self.us_per_token:.0f} us / token")


def estimate_peak(layer_kinds, kinds, tokens, static_bytes):
    """Estimated peak allocated bytes: static (weights + gradients + optimizer state) + activations of one micro-batch of
    `tokens` with the layers of `kinds` recomputed."""
    per = 0.0
    kept = [k for k in layer_kinds if k not in kinds]
    re = [k for k in layer_kinds if k in kinds]
    per += sum(SAVED_KIB[k] for k in kept)
    per += len(re) * RESIDUAL_KIB
    per += max((SAVED_KIB[k] for k in re), default=0.0)         # one recomputed layer's activations at a time
    per += TOKEN_KIB
    return static_bytes + tokens * per * KIB + TRANSIENT_GIB * GIB


def modelled_us_per_token(layer_kinds, kinds, tokens):
    n = len(layer_kinds)
    arithmetic = BASE_US * n + sum(FORWARD_US[k] for k in layer_kinds if k in kinds)
    launches = LAUNCH_MS * 1e3 * n * (1 + RECOMPUTE_LAUNCH * sum(k in kinds for k in layer_kinds) / n) / tokens
    return arithmetic + launches


def plan(layer_kinds, rows, seq_len, static_bytes, budget_bytes, max_micro_rows=None, forced=None):
    """The best (micro-batch rows, recompute set) that fits `budget_bytes` for `rows` rows per rank of `seq_len` tokens.
    layer_kinds: the block pattern repeated for every layer ("KDA", "SWD", ...). static_bytes: weights + gradients +
    optimizer state on this GPU. forced: a tuple of kinds to recompute (no search over sets). Raises MemoryError when
    even recomputing everything at one row does not fit."""
    divisors = [d for d in range(1, rows + 1) if rows % d == 0 and (max_micro_rows is None or d <= max_micro_rows)]
    sets = [tuple(forced)] if forced is not None else [(), *(tuple(ORDER[:i]) for i in range(1, len(ORDER) + 1))]
    best = None
    for d in divisors:
        tokens = d * seq_len
        for kinds in sets:
            peak = estimate_peak(layer_kinds, kinds, tokens, static_bytes)
            if peak > budget_bytes:
                continue
            p = Plan(d, kinds, peak / GIB, modelled_us_per_token(layer_kinds, kinds, tokens))
            if best is None or p.us_per_token < best.us_per_token - 1e-9:
                best = p
            break                       # a larger set of this micro-batch only costs more
    if best is None:
        raise MemoryError(f"{seq_len}-token rows: even one row with every layer recomputed is estimated over the "
                          f"{budget_bytes / GIB:.1f} GiB budget (static {static_bytes / GIB:.1f} GiB)")
    return best
