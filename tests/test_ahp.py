"""Tests for the deterministic AHP weighting core (optimisation/ahp.py)."""

import numpy as np
import pytest

from optimisation import ahp


def test_single_criterion_gets_full_weight():
    weights, cr = ahp.ahp_weights(["cost"], [])
    assert weights == {"cost": 1.0}
    assert cr == 0.0


def test_perfectly_consistent_matrix_recovers_weights_with_zero_cr():
    # A built from a true weight vector (a_ij = w_i / w_j) is perfectly consistent.
    true = np.array([0.6, 0.3, 0.1])
    matrix = np.outer(true, 1.0 / true)

    weights, cr = ahp.priority_weights(matrix)

    assert np.allclose(weights, true, atol=1e-9)
    assert cr == pytest.approx(0.0, abs=1e-9)


def test_reciprocity_is_enforced_from_pairwise_judgments():
    criteria = ["cost", "pressure"]
    comparisons = [{"a": "cost", "b": "pressure", "intensity": 3}]

    matrix = ahp.build_matrix(criteria, comparisons)

    assert matrix[0, 1] == 3.0
    assert matrix[1, 0] == pytest.approx(1 / 3)
    # n == 2 is always consistent
    weights, cr = ahp.priority_weights(matrix)
    assert cr == 0.0
    assert weights[0] > weights[1]  # cost weighted higher


def test_consistent_three_criteria_weights_ordering_and_low_cr():
    criteria = ["cost", "pressure", "velocity"]
    comparisons = [
        {"a": "cost", "b": "pressure", "intensity": 3},
        {"a": "pressure", "b": "velocity", "intensity": 3},
        {"a": "cost", "b": "velocity", "intensity": 9},  # 3*3 -> consistent
    ]

    weights, cr = ahp.ahp_weights(criteria, comparisons)

    assert weights["cost"] > weights["pressure"] > weights["velocity"]
    assert sum(weights.values()) == pytest.approx(1.0)
    assert ahp.is_consistent(cr)


def test_inconsistent_judgments_flagged():
    criteria = ["cost", "pressure", "velocity"]
    comparisons = [
        {"a": "cost", "b": "pressure", "intensity": 5},
        {"a": "pressure", "b": "velocity", "intensity": 5},
        {"a": "velocity", "b": "cost", "intensity": 5},  # cyclic -> very inconsistent
    ]

    _weights, cr = ahp.ahp_weights(criteria, comparisons)

    assert not ahp.is_consistent(cr)


def test_unknown_criterion_raises():
    with pytest.raises(ahp.AHPError):
        ahp.build_matrix(["cost", "pressure"], [{"a": "cost", "b": "energy", "intensity": 2}])


def test_non_positive_intensity_raises():
    with pytest.raises(ahp.AHPError):
        ahp.build_matrix(["cost", "pressure"], [{"a": "cost", "b": "pressure", "intensity": 0}])
