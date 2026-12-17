
from __future__ import annotations

import numpy as np

COST_MISSED_FAILURE = 20
COST_FALSE_ALARM = 2
COST_HUMAN_REVIEW = 4

DECISION_THRESHOLD = (
    COST_FALSE_ALARM
    / (COST_MISSED_FAILURE + COST_FALSE_ALARM)
)


def make_decision(
    p_fail: float,
    is_ood: bool = False,
) -> int:
    """
    Return:
        1  = ALERT
        0  = NO ALERT
       -1  = REVIEW
    """

    if not 0 <= p_fail <= 1:
        raise ValueError(
            "Failure probability must be between 0 and 1."
        )

    if is_ood:
        return -1

    alert_cost = COST_FALSE_ALARM * (1 - p_fail)
    no_alert_cost = COST_MISSED_FAILURE * p_fail

    # Avoid floating-point errors when costs are effectively equal.
    if (
        alert_cost < no_alert_cost
        and not np.isclose(alert_cost, no_alert_cost)
    ):
        return 1

    return 0


def make_decisions(
    probabilities,
    ood_flags,
) -> list[int]:
    """
    Generate decisions for multiple jobs.

    OOD jobs are sent for human review.
    Other jobs use the cost-aware decision rule.
    """

    probabilities = np.asarray(probabilities).reshape(-1)
    ood_flags = np.asarray(ood_flags).reshape(-1)

    if len(probabilities) != len(ood_flags):
        raise ValueError(
            "Probabilities and OOD flags must have equal lengths."
        )

    return [
        make_decision(float(probability), bool(is_ood))
        for probability, is_ood in zip(
            probabilities,
            ood_flags,
        )
    ]


def calculate_expected_cost(
    p_fail: float,
    decision: int,
) -> float:
    """
    Calculate expected cost for a selected decision.
    """

    if not 0 <= p_fail <= 1:
        raise ValueError(
            "Failure probability must be between 0 and 1."
        )

    if decision == 1:
        return COST_FALSE_ALARM * (1 - p_fail)

    if decision == 0:
        return COST_MISSED_FAILURE * p_fail

    if decision == -1:
        return COST_HUMAN_REVIEW

    raise ValueError("Decision must be 1, 0, or -1.")
