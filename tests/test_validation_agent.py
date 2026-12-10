"""Phase 1: smoke tests for the Validation Agent stub.

Phase 4 will replace these with EPyT-backed scenario testing.
"""

from agents import decision_agent, validation_agent
from agents.optimisation_agent import OptimisationAgent
from networks import NETWORKS
from schemas.constraint import ConstraintObject, HardConstraint, SoftConstraint
from schemas.solution import RobustSolution
from simulator.epyt_runner import SimulationResult


def test_run_returns_robust_solution():
    constraints = ConstraintObject(
        hard=[HardConstraint(parameter="pressure", operator=">=", value=20.0, unit="m", node_or_pipe=None)],
        soft=[SoftConstraint(parameter="cost", target=0.0, unit="USD", node_or_pipe=None)],
        network_file=NETWORKS["hanoi"],
        raw_nl_input="Keep pressure above 20m at all nodes, minimize cost",
    )

    agent = OptimisationAgent(pop_size=4, gen_chunk=1, max_iterations=1, max_total_gens=1)
    front = agent.run(constraints)

    selected = decision_agent.run(front, constraints)
    robust = validation_agent.run(selected, constraints)

    assert isinstance(robust, RobustSolution)
    assert 0.0 <= robust.robustness_score <= 1.0
    assert robust.scenarios_passed <= robust.scenarios_total


def test_pressure_floor_ignores_nodes_the_optimiser_excluded():
    """Validation must score the SAME node set the optimiser judged feasibility on.

    Nodes listed in networks.EXCLUDED_NODES cannot be served by pipe sizing at any
    diameter, so checking them against the floor fails every scenario of every
    design - which pinned Net3 robustness at 0.00 for all designs while the
    optimiser simultaneously reported them feasible. The regression this guards.
    """

    from agents.validation_agent import _scenario_passes

    hard = [HardConstraint(parameter="pressure", operator=">=", value=20.0, unit="m", node_or_pipe=None)]
    sim = SimulationResult(
        junction_ids=["served", "unservable"],
        pipe_ids=["1"],
        pressures={"served": 25.0, "unservable": 1.1},   # the excluded node is far below any floor
        heads={"served": 25.0, "unservable": 1.1},
        velocities={"1": 1.0},
        flows={"1": 10.0},
    )

    # Floor of 15 m: the served node clears it, the unservable one never can.
    assert _scenario_passes(hard, sim, 15.0, frozenset({"unservable"})) is True
    assert _scenario_passes(hard, sim, 15.0, frozenset()) is False
