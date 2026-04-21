"""Turn model probabilities into Approve / Reject / Manual-Review decisions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

APPROVE = "AUTO_APPROVE"
REJECT = "AUTO_REJECT"
MANUAL = "MANUAL_REVIEW"


@dataclass(frozen=True)
class DecisionThresholds:
    approve_below: float = 0.20   # P(gibberish) < 0.20 -> approve
    reject_above: float = 0.80    # P(gibberish) > 0.80 -> reject
    # anything between -> manual review

    def decide(self, proba_gibberish: float) -> str:
        if proba_gibberish <= self.approve_below:
            return APPROVE
        if proba_gibberish >= self.reject_above:
            return REJECT
        return MANUAL


def decide_batch(proba_gibberish: np.ndarray, thresholds: DecisionThresholds) -> np.ndarray:
    out = np.full(proba_gibberish.shape[0], MANUAL, dtype=object)
    out[proba_gibberish <= thresholds.approve_below] = APPROVE
    out[proba_gibberish >= thresholds.reject_above] = REJECT
    return out
