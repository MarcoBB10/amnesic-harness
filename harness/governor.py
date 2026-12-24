"""Budget governor and escalation checkpoints.

Time is the hard budget: phase shares follow the public plan-and-verify
pattern (plan early, leave a verification reserve, always wrap up before the
deadline). Escalation (extra compute) is governed by measured checkpoints,
not intuition:

- S0: first usable solution exists (deliverables written).
- S1: deterministic validation passed, plus at most one directed repair.
- S2: one extra improvement cycle beyond S1.

Death rule for routine escalation past S1: if the extra cycle costs more
than 25 % over the S1 cost and buys less than 0.01 of measured check-score,
it is not repeated. Reliability of closing is score: the governor reserves a
wrap-up margin so the harness always sends its final frame before the
evaluator's deadline.
"""

from __future__ import annotations

import time


class Governor:
    def __init__(self, total_sec: float | None, started: float | None = None):
        self.total = float(total_sec) if total_sec else 6 * 3600.0
        self.started = started if started is not None else time.monotonic()
        # Wrap up this long before the deadline: max(120 s, 3 % of budget).
        self.margin = max(120.0, 0.03 * self.total)
        self._checkpoint_cost: dict[str, int] = {}
        self._checkpoint_score: dict[str, float] = {}

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def remaining(self) -> float:
        return self.total - self.elapsed()

    def usable(self) -> float:
        """Seconds left before wrap-up must begin."""
        return self.remaining() - self.margin

    def past(self, share: float) -> bool:
        return self.elapsed() >= share * self.total

    # Phase gates (shares of the total budget).
    def plan_deadline_passed(self) -> bool:
        return self.past(0.10)

    def verify_reserve_reached(self) -> bool:
        return self.remaining() <= 0.25 * self.total

    def final_reserve_reached(self) -> bool:
        return self.remaining() <= 0.125 * self.total

    def must_wrap_up(self) -> bool:
        return self.usable() <= 0

    # -- checkpoints ---------------------------------------------------------

    def record_checkpoint(self, name: str, total_tokens: int, check_score: float) -> None:
        self._checkpoint_cost[name] = int(total_tokens)
        self._checkpoint_score[name] = float(check_score)

    def escalation_worth_it(self) -> bool:
        """Death rule comparing S2 against S1, once both are recorded."""
        if "S1" not in self._checkpoint_cost or "S2" not in self._checkpoint_cost:
            return True  # nothing measured yet; allow the first escalation
        base = max(1, self._checkpoint_cost["S1"])
        extra_cost = (self._checkpoint_cost["S2"] - base) / base
        gain = self._checkpoint_score.get("S2", 0.0) - self._checkpoint_score.get("S1", 0.0)
        if extra_cost > 0.25 and gain < 0.01:
            return False
        return True
