"""Analytic Hierarchy Process (AHP) — deterministic preference weighting.

The Decision Agent ranks Pareto solutions with TOPSIS; AHP supplies the
*criteria weights* TOPSIS needs, derived from the user's pairwise preference
judgments (Saaty 1-9 scale) rather than guessed. This module is pure,
reproducible numerics — the LLM only *elicits* the pairwise judgments; the
eigenvector, consistency check, and weights are computed here.

Pipeline:
  pairwise judgments (a more important than b by `intensity`)
    -> reciprocal comparison matrix A  (a_ij = intensity, a_ji = 1/intensity)
    -> priority vector w               (geometric-mean / normalized eigenvector)
    -> consistency ratio CR            (CR <= 0.10 is acceptable)

CR > 0.10 means the judgments contradict each other (e.g. cost > pressure,
pressure > velocity, but velocity > cost); the caller should re-elicit.
"""

from __future__ import annotations

import numpy as np

# Saaty's Random Consistency Index by matrix order n.
RANDOM_INDEX = {
    1: 0.0,
    2: 0.0,
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
    10: 1.49,
}

CONSISTENCY_THRESHOLD = 0.10


class AHPError(ValueError):
    """Raised when the pairwise judgments cannot form a valid AHP matrix."""


def build_matrix(criteria: list[str], comparisons: list[dict]) -> np.ndarray:
    """Build the reciprocal pairwise-comparison matrix over `criteria`.

    Each comparison is {"a": name, "b": name, "intensity": float}, read as "a is
    `intensity` times as important as b". The reciprocal entry is filled
    automatically; unspecified pairs default to 1 (equal importance).
    """

    n = len(criteria)
    if n == 0:
        raise AHPError("AHP needs at least one criterion")

    index = {name: i for i, name in enumerate(criteria)}
    matrix = np.ones((n, n), dtype=float)

    for comp in comparisons:
        a, b, intensity = comp.get("a"), comp.get("b"), comp.get("intensity")
        if a not in index or b not in index:
            raise AHPError(f"comparison references unknown criterion: {a!r} vs {b!r}")
        if a == b:
            continue
        if intensity is None or float(intensity) <= 0:
            raise AHPError(f"comparison intensity must be positive, got {intensity!r}")
        i, j = index[a], index[b]
        matrix[i, j] = float(intensity)
        matrix[j, i] = 1.0 / float(intensity)

    return matrix


def priority_weights(matrix: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (weights, consistency_ratio) for a reciprocal comparison matrix.

    Weights use the geometric-mean (logarithmic least squares) approximation of
    the principal eigenvector; the consistency ratio uses lambda_max = mean of
    (A w)_i / w_i. CR is 0 for n <= 2 (always consistent).
    """

    n = matrix.shape[0]
    geometric_mean = np.prod(matrix, axis=1) ** (1.0 / n)
    weights = geometric_mean / geometric_mean.sum()

    if n <= 2:
        return weights, 0.0

    weighted_sum = matrix @ weights
    lambda_max = float(np.mean(weighted_sum / weights))
    consistency_index = (lambda_max - n) / (n - 1)
    random_index = RANDOM_INDEX.get(n, 1.49)
    consistency_ratio = consistency_index / random_index if random_index > 0 else 0.0

    return weights, consistency_ratio


def ahp_weights(criteria: list[str], comparisons: list[dict]) -> tuple[dict[str, float], float]:
    """Convenience wrapper: criteria + pairwise judgments -> ({criterion: weight}, CR)."""

    if len(criteria) == 1:
        return {criteria[0]: 1.0}, 0.0

    matrix = build_matrix(criteria, comparisons)
    weights, consistency_ratio = priority_weights(matrix)
    return {name: float(w) for name, w in zip(criteria, weights)}, consistency_ratio


def is_consistent(consistency_ratio: float) -> bool:
    return consistency_ratio <= CONSISTENCY_THRESHOLD
