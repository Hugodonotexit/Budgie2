"""Choosing what to recompute in backward, and the micro-batch size, for a (depth, sequence length).

Gradient checkpointing trades arithmetic for memory per layer: a checkpointed layer keeps only its input in the forward
and runs its forward again in backward. The layer kinds differ a lot in what they save and what recomputing costs
(measured on a V100, one block at 4,096 tokens, tools/bench_speed_extras.py saved):

    kind   saved for backward (KiB / token)   forward (us / token)   recompute cost per KiB saved (us)
    KDA    180                                2.4                    0.013
    SWA    98                                 1.4                    0.014
    SWD    90                                 1.4                    0.016
    MQA    93                                 1.7                    0.018
    CSA    297                                9.9                    0.033
    HCA    148                                5.7                    0.039

so the cheapest memory is KDA (half of all layers: 180 KiB / token for 2.4 us), then the local attentions, and the
compressed kinds are the dearest. `plan()` takes the memory budget of a GPU and, for every micro-batch size that divides
the rows, finds the cheapest prefix of that order whose estimated peak fits; of all fitting (micro-batch, set) pairs it
returns the one with the least modelled time per token, which is the largest micro-batch with the cheapest set unless
a set's cost outweighs the launch overhead it saves. The model is the one the trainer's measurements fit
(docs/training.md): peak = static + tokens x (layers x residual + saved by the layers not recomputed + the largest
single layer's saved bytes as the working set of the recompute) + head / loss transient.
"""

import dataclasses

KIB = 1024.0
GIB = 2.0 ** 30

# KiB per token saved for backward by one layer of the kind, and forward microseconds per token.
SAVED_KIB = {"KDA": 180.0, "SWA": 98.0, "SWD": 90.0, "MQA": 93.0, "CSA": 297.0, "HCA": 148.0}
FORWARD_US = {"KDA": 2.4, "SWA": 1.4, "SWD": 1.4, "MQA": 1.7, "CSA": 9.9, "HCA": 5.7}
RESIDUAL_KIB = 5.1               # the fp32 residual of one layer kept by a checkpointed layer (1280 x 4 B, measured: 5.1)
TRANSIENT_GIB = 0.8              # the head / loss and allocator slack on top of the model (measured: 7x2048 +0.8, 10x4096 +0.9)
# Cost model for the time per token: a layer's forward + backward costs BASE_US per token, each recomputed layer adds its
# FORWARD_US, and every micro-batch pays LAUNCH_MS per layer in launches (the V100 is launch-bound at one 1,024-token row:
# measured 505 ms for 40 layers, 0.28 ms / token of arithmetic, so ~0.2 s of launches = 5 ms per layer).
BASE_US = 7.0
LAUNCH_MS = 5.0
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
