"""Tests for the optimisation scorer's front-size handling.

Hypervolume grows with the NUMBER of points on a front as well as their quality,
and the two fronts being compared are not the same size by construction: the agent
is capped at MAX_PARETO_SOLUTIONS (optimisation_agent calls cap_front before
returning), while a reference run keeps everything it finds - 200 solutions in the
Hanoi fixtures. Scored uncapped, the agent is charged for a limit the system imposes
on it: a reference front scored against itself after capping came out at 0.9797
rather than 1.0, which pushed o1_hanoi_multi's 0.9408 below the 0.95 threshold when
like-for-like it was ~0.96.

These tests pin the correction and, just as importantly, the limit of it - matching
the reference to the agent's ACTUAL count would flatter a degenerate front.
"""

import numpy as np

from config import MAX_PARETO_SOLUTIONS
from experiments.scoring import HV_CONVERGED, score_optimisation
from schemas.solution import ParetoFront, Solution


def _front(points: list[tuple[float, float]]) -> ParetoFront:
    """A two-objective front from (cost, pressure_deficit) pairs."""

    return ParetoFront(
        solutions=[
            Solution(
                decision_variables={"1": 304.8},
                objectives={"cost": cost, "pressure_deficit": deficit},
                constraint_violations=[],
                feasible=True,
            )
            for cost, deficit in points
        ],
        algorithm_used="NSGA-II",
        params_used={},
    )


def _trade_off_curve(n: int) -> list[tuple[float, float]]:
    """`n` points along a convex cost-versus-deficit trade-off, both minimised."""

    costs = np.linspace(6.0e6, 11.0e6, n)
    return [(float(c), float(-30.0 + 1.0e7 / c)) for c in costs]


def test_a_dense_reference_does_not_penalise_an_equally_good_agent_front():
    """The regression this file exists for: same curve, different point counts.

    The agent's 50 points lie on the reference's own curve, so the ratio must be
    1.0 - it was ~0.98 when the 200-point reference was scored uncapped.
    """

    reference = _front(_trade_off_curve(200))
    agent = _front(_trade_off_curve(MAX_PARETO_SOLUTIONS))

    result = score_optimisation(agent, reference)

    assert result["hv_ratio"] == 1.0
    assert result["converged"] is True
    assert result["n_reference"] == 200           # what the reference actually holds
    assert result["n_reference_scored"] == MAX_PARETO_SOLUTIONS  # what it was scored on


def test_a_genuinely_worse_front_still_scores_below_the_threshold():
    """Size-matching must not flatter a worse front - only remove the size penalty.

    This agent explores just the cheap third of the trade-off, so it covers far less
    objective space however many points it has.
    """

    reference = _front(_trade_off_curve(200))
    partial = [p for p in _trade_off_curve(MAX_PARETO_SOLUTIONS) if p[0] < 7.7e6]
    agent = _front(partial)

    result = score_optimisation(agent, reference)

    assert result["hv_ratio"] < HV_CONVERGED
    assert result["converged"] is False


def test_a_degenerate_agent_front_is_not_flattered():
    """Why the reference is capped to MAX_PARETO_SOLUTIONS and NOT to the agent's own
    count: matching the agent would compare one design against one design and score
    ~1.0, hiding a total search failure. Balerma produced exactly such a front."""

    reference = _front(_trade_off_curve(200))
    agent = _front(_trade_off_curve(200)[:1])  # a single design

    result = score_optimisation(agent, reference)

    assert result["n_agent"] == 1
    assert result["hv_ratio"] < HV_CONVERGED
    assert result["converged"] is False


def test_single_objective_runs_are_scored_on_cost_not_hypervolume():
    """A one-objective front has no hypervolume; the scorer compares best feasible
    cost instead, and front size is irrelevant there."""

    def cost_front(costs):
        return ParetoFront(
            solutions=[
                Solution(decision_variables={"1": 304.8}, objectives={"cost": c},
                         constraint_violations=[], feasible=True)
                for c in costs
            ],
            algorithm_used="GA",
            params_used={},
        )

    result = score_optimisation(cost_front([6.1e6]), cost_front([6.0e6]))

    assert "hv_ratio" not in result
    assert result["cost_ratio_vs_reference"] == round(6.1e6 / 6.0e6, 4)
