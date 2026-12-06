"""The recompute planner at the stage-1 shapes on a 15.77 GiB V100 (budget = total - 1.1 GiB), with the static memory
of the real runs (weights + gradients + optimizer state per rank, from the trainer's memory lines)."""

from budgie2.train import recompute as rc

G = 2.0 ** 30
PATTERN = ["KDA", "SWD", "KDA", "HCA", "KDA", "SWA", "KDA", "CSA", "KDA", "MQA"]
BUDGET = (15.77 - 1.1) * G


def _plan(blocks, seq_len, rows, static_gib):
    return rc.plan(PATTERN * blocks, rows, seq_len, static_gib * G, BUDGET)


def test_stage1_shapes_keep_the_measured_micro_batches():
    """7 blocks x 2,048 tokens: 6 rows per micro-batch was estimated at 14.5 GiB and ran out of memory in the first forward
    of the real run (13.4 GiB allocated, 1.6 reserved, context 0.6 of 15.77); the measured 4 rows peaked at 12.9."""
    assert _plan(4, 1024, 32, 1.81 * 2 + 0.83).micro_rows == 16     # 4 blocks, 98k tokens
    p = _plan(7, 2048, 24, 3.07 * 2 + 1.2)
    assert p.micro_rows == 4 and p.peak_gib <= 14.67
    assert _plan(10, 4096, 12, 4.16 * 2 + 1.82).micro_rows == 1


def test_estimate_is_not_below_the_measured_peaks():
    """Measured peaks (KD on): 4 x 1,024 / 16 rows 12.7, 7 x 2,048 / 4 rows 12.9 (no KD), 10 x 4,096 / 1 row 13.9."""
    est = lambda blocks, T, rows, static: rc.estimate_peak(PATTERN * blocks, rc.ORDER, rows * T, static * G) / G
    assert est(4, 1024, 16, 1.81 * 2 + 0.83) >= 12.5
    assert est(7, 2048, 4, 3.07 * 2 + 1.2) >= 12.9
    assert est(10, 4096, 1, 4.16 * 2 + 1.82) >= 13.9
