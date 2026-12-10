"""Future-scenario generation for the Validation Agent.

A scenario is a perturbed copy of the selected design's pipe diameters. Each pipe
is shrunk by an INDEPENDENT negative perturbation drawn from a HALF-NORMAL
distribution (fractional decrease >= 0), modelling future diameter loss from
aging / tuberculation / manufacturing under-tolerance. The distribution is
calibrated so that a `drop` fractional decrease sits at the `percentile` quantile
(e.g. a 10% decrease is the 95th percentile): most pipes lose a little, a few lose
close to 10%, and larger losses are rare.

Everything here is deterministic given the seed, so a design's robustness score is
reproducible.
"""

from statistics import NormalDist

import numpy as np

from config import N_VALIDATION_SCENARIOS, VALIDATION_DIAMETER_DROP, VALIDATION_DROP_PERCENTILE


def _halfnormal_sigma(drop: float, percentile: float) -> float:
    """Scale sigma of the underlying normal so the half-normal's `percentile`
    quantile equals `drop`. The half-normal p-quantile is sigma * Phi^-1((1+p)/2),
    so sigma = drop / Phi^-1((1+p)/2)."""

    z = NormalDist().inv_cdf((1.0 + percentile) / 2.0)  # e.g. p=0.95 -> Phi^-1(0.975) ~ 1.95996
    return drop / z


def generate_diameter_scenarios(
    base_diameters: dict[str, float],
    n: int | None = None,
    seed: int | None = None,
    drop: float = VALIDATION_DIAMETER_DROP,
    percentile: float = VALIDATION_DROP_PERCENTILE,
) -> list[dict[str, float]]:
    """`n` scenario diameter dicts. Each pipe's diameter is multiplied by
    (1 - delta), delta ~ HalfNormal calibrated so a `drop` decrease is the
    `percentile` quantile. Perturbations are per-pipe independent and clamped to
    [0, 0.99) so diameters stay strictly positive.

    Only the pipes present in `base_diameters` are perturbed (the design's
    decision variables); any pipe frozen/excluded from optimisation is not here and
    therefore keeps its .inp diameter when the scenario is simulated.
    """

    n = N_VALIDATION_SCENARIOS if n is None else n
    sigma = _halfnormal_sigma(drop, percentile)
    rng = np.random.default_rng(seed)
    pipes = list(base_diameters)

    scenarios: list[dict[str, float]] = []
    for _ in range(n):
        deltas = np.clip(np.abs(rng.normal(0.0, sigma, size=len(pipes))), 0.0, 0.99)
        scenarios.append({p: base_diameters[p] * (1.0 - float(d)) for p, d in zip(pipes, deltas)})
    return scenarios
