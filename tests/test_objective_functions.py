"""Tests for the per-objective scorers and the single-simulation guarantee.

Each objective is a pure function over a precomputed ObjectiveContext, so most
tests build a fake SimulationResult directly (no EPyT). The key regression test
asserts that `evaluate` runs the simulation exactly ONCE regardless of how many
objectives are requested.
"""

from unittest.mock import patch

from networks import NETWORKS
from optimisation import objectives
from optimisation.objectives import (
    OBJECTIVE_PENALTY,
    ObjectiveContext,
    _constraint_margin,
    _cost_per_metre,
    cost_objective,
    evaluate,
    pressure_objective,
    velocity_objective,
)
from schemas.constraint import ConstraintObject, HardConstraint, SoftConstraint
from simulator.epyt_runner import SimulationResult


def _sim() -> SimulationResult:
    return SimulationResult(
        junction_ids=["J1", "J2"],
        pipe_ids=["P1"],
        pressures={"J1": 25.0, "J2": 40.0},
        heads={"J1": 50.0, "J2": 65.0},
        velocities={"P1": 1.5},
        flows={"P1": 10.0},
    )


def _ctx(sim=None) -> ObjectiveContext:
    return ObjectiveContext(
        sim=sim if sim is not None else _sim(),
        decision_variables={"P1": 304.8},
        pipe_lengths={"P1": 100.0},
    )


def _soft(parameter: str, target: float) -> SoftConstraint:
    return SoftConstraint(parameter=parameter, target=target, unit="x", node_or_pipe=None)


def test_cost_objective_sums_catalog_cost():
    # cost/m from the cost model (PIPE_COST_COEFF * d^PIPE_COST_EXP) x 100 m
    assert cost_objective(_ctx()) == _cost_per_metre(304.8) * 100.0


def test_pressure_objective_is_mean_deficit_while_any_node_is_short():
    # pressures J1=25, J2=40; goal 30 -> mean deficit = (5 + 0) / 2 nodes = 2.5
    assert pressure_objective(_ctx(), _soft("pressure", 30.0)) == 2.5
    # goal 35 -> (10 + 0) / 2 = 5.0
    assert pressure_objective(_ctx(), _soft("pressure", 35.0)) == 5.0


def test_pressure_objective_rewards_surplus_once_goal_is_met():
    # goal 25: no deficit -> objective = -(mean surplus) = -((0 + 15) / 2) = -7.5
    assert pressure_objective(_ctx(), _soft("pressure", 25.0)) == -7.5
    # lower goal -> more surplus -> more negative (better): -((2 + 17) / 2) = -9.5
    # (both stay under the surplus cap so the reward gradient is visible)
    assert pressure_objective(_ctx(), _soft("pressure", 23.0)) == -9.5


def test_pressure_objective_saturates_outside_the_acceptable_band():
    """Region-of-interest bound: the objective flattens beyond the caps, so severe
    shortfalls are treated alike and over-design headroom earns no extra reward.
    Caps are patched to fixed values so the test is independent of config tuning."""

    with patch.object(objectives, "MAX_PRESSURE_DEFICIT", 3.0), patch.object(objectives, "MAX_PRESSURE_SURPLUS", 2.0):
        # goal 60: mean deficit (35 + 20) / 2 = 27.5 -> clipped to the deficit cap
        assert pressure_objective(_ctx(), _soft("pressure", 60.0)) == 3.0
        # goal 10: mean surplus (15 + 30) / 2 = 22.5 -> clipped to the (negative) surplus cap
        assert pressure_objective(_ctx(), _soft("pressure", 10.0)) == -2.0


def test_velocity_objective_is_excess_above_target():
    # max velocity 1.5; target 1.0 -> excess 0.5
    assert velocity_objective(_ctx(), _soft("velocity", 1.0)) == 0.5
    assert velocity_objective(_ctx(), _soft("velocity", 2.0)) == 0.0


def test_pressure_hard_constraint_margin_is_mean_deficit():
    # goal 30: J1 short by 5, J2 fine -> mean deficit (5 + 0) / 2 = 2.5 (>0 -> infeasible)
    hard = HardConstraint(parameter="pressure", operator=">=", value=30.0, unit="m", node_or_pipe=None)
    margin, message = _constraint_margin(hard, _sim())
    assert margin == 2.5
    assert "deficit" in message

    # goal 20: every node meets it -> margin 0 (feasible), no message
    hard_ok = HardConstraint(parameter="pressure", operator=">=", value=20.0, unit="m", node_or_pipe=None)
    margin_ok, message_ok = _constraint_margin(hard_ok, _sim())
    assert margin_ok == 0.0
    assert message_ok is None


def test_simulation_based_objectives_return_penalty_when_solver_failed():
    ctx = ObjectiveContext(sim=None, decision_variables={"P1": 304.8}, pipe_lengths={"P1": 100.0})
    assert pressure_objective(ctx, _soft("pressure", 30.0)) == OBJECTIVE_PENALTY
    assert velocity_objective(ctx, _soft("velocity", 1.0)) == OBJECTIVE_PENALTY
    # cost still works without a simulation
    assert cost_objective(ctx) == _cost_per_metre(304.8) * 100.0


def test_evaluate_runs_simulation_once_for_many_objectives():
    """The whole point of ObjectiveContext: N objectives, ONE simulation."""

    constraints = ConstraintObject(
        hard=[HardConstraint(parameter="pressure", operator=">=", value=20.0, unit="m", node_or_pipe=None)],
        soft=[
            SoftConstraint(parameter="cost", target=0.0, unit="EUR", node_or_pipe=None),
            SoftConstraint(parameter="pressure", target=30.0, unit="m", node_or_pipe=None),
            SoftConstraint(parameter="velocity", target=1.0, unit="m/s", node_or_pipe=None),
        ],
        network_file=NETWORKS["hanoi"],
        raw_nl_input="...",
    )

    with patch.object(objectives, "run_simulation", return_value=_sim()) as mock_sim:
        objs, margins, violations, sim = evaluate(
            {"P1": 304.8}, constraints, {"P1": 100.0}, ["pressure", "velocity"]
        )

    assert mock_sim.call_count == 1  # <-- one simulation for three objectives + one constraint
    # pressure is reported under its display name (a deficit score, not a reading).
    assert set(objs) == {"cost", "pressure_deficit", "velocity"}
    assert objs["cost"] == _cost_per_metre(304.8) * 100.0
    assert objs["pressure_deficit"] == 2.5  # mean per-node deficit: (5 + 0) / 2 nodes
    assert objs["velocity"] == 0.5
    assert len(margins) == 1  # one hard constraint
