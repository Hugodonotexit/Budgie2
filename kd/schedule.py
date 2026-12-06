"""When to distill: the weight alpha of the distillation loss, ramped from 1 down to 0, and the stop rule that ends
distillation for good once the student predicts held-out text as well as the teacher (docs/distillation.md).

    schedule = KDSchedule(ramp_tokens=20e9, teacher_ce=2.31)    # teacher_ce: `teacher_server.py ce` on the eval set
    alpha = schedule.alpha(tokens_seen)                         # per step: loss = (1 - alpha) * NLL + alpha * KD
    schedule.update(student_eval_ce, tokens_seen)               # after each held-out evaluation
    checkpoint["kd_schedule"] = schedule.state_dict()

The student and teacher CE must be measured on the same held-out positions over Budgie's vocabulary (the teacher's
through the mapped distribution, as target_logp), otherwise the comparison is between tokenizations.
"""

import math


class KDSchedule:
    """alpha(tokens) = 1 - tokens / ramp_tokens (clamped to [0, 1]): pure distillation at the start, plain next-token
    training after ramp_tokens. The stop rule ends distillation earlier: once the student's held-out CE has been at
    or below the teacher's (plus `margin` nats) at `patience` evaluations in a row, alpha is 0 from then on, also after
    a restart (state_dict). min_tokens: no stop before this many tokens (early evaluations are noisy).

    teacher_ce may be None (unknown): then only the ramp applies."""

    def __init__(self, ramp_tokens, teacher_ce=None, margin=0.0, patience=2, min_tokens=0):
        if ramp_tokens <= 0:
            raise ValueError("ramp_tokens must be positive")
        self.ramp_tokens, self.teacher_ce, self.margin = float(ramp_tokens), teacher_ce, float(margin)
        self.patience, self.min_tokens = int(patience), float(min_tokens)
        self.stopped_at = None             # tokens seen when the stop rule fired
        self.streak = 0                    # evaluations in a row at or below the teacher

    def alpha(self, tokens_seen):
        if self.stopped_at is not None:
            return 0.0
        return min(1.0, max(0.0, 1.0 - tokens_seen / self.ramp_tokens))

    def update(self, student_ce, tokens_seen):
        """Records a held-out evaluation; returns True when distillation is (now or already) over."""
        if self.stopped_at is not None:
            return True
        if self.teacher_ce is None or not math.isfinite(student_ce) or tokens_seen < self.min_tokens:
            return False
        self.streak = self.streak + 1 if student_ce <= self.teacher_ce + self.margin else 0
        if self.streak >= self.patience:
            self.stopped_at = float(tokens_seen)
        return self.stopped_at is not None

    def state_dict(self):
        return {"stopped_at": self.stopped_at, "streak": self.streak, "teacher_ce": self.teacher_ce}

    def load_state_dict(self, state):
        self.stopped_at, self.streak = state["stopped_at"], state["streak"]
        if self.teacher_ce is None:
            self.teacher_ce = state.get("teacher_ce")
