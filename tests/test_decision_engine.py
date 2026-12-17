
import pytest

from src.transferguard.decision_engine import (
    DECISION_THRESHOLD,
    calculate_expected_cost,
    make_decision,
    make_decisions,
)


def test_low_probability_returns_no_alert():
    assert make_decision(0.05) == 0


def test_high_probability_returns_alert():
    assert make_decision(0.30) == 1


def test_ood_input_returns_review():
    assert make_decision(0.80, is_ood=True) == -1


def test_threshold_boundary_returns_no_alert():
    assert make_decision(DECISION_THRESHOLD) == 0


def test_invalid_probability_raises_error():
    with pytest.raises(ValueError):
        make_decision(1.5)


def test_batch_decisions():
    probabilities = [0.05, 0.30, 0.80]
    ood_flags = [False, False, True]

    decisions = make_decisions(
        probabilities,
        ood_flags,
    )

    assert decisions == [0, 1, -1]


def test_batch_length_mismatch():
    with pytest.raises(ValueError):
        make_decisions(
            [0.05, 0.30],
            [False],
        )


def test_expected_alert_cost():
    assert calculate_expected_cost(0.30, 1) == pytest.approx(1.4)


def test_expected_no_alert_cost():
    assert calculate_expected_cost(0.05, 0) == pytest.approx(1.0)


def test_expected_review_cost():
    assert calculate_expected_cost(0.80, -1) == 4
