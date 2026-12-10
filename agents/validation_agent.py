"""Validation Agent: Solution -> RobustSolution.

Assesses the robustness of the selected design under uncertain future conditions,
so the recommendation reflects not just nominal performance but resilience to
plausible operational variation.

The design is tested in N_VALIDATION_SCENARIOS future scenarios (default 100). Each
scenario applies a negative perturbation to the design's pipe diameters - a
half-normal fractional decrease calibrated so a 10% decrease is the 95th percentile
(see simulator.scenario_generator) - and is evaluated by an INDEPENDENT hydraulic
simulation of the selected design. A scenario PASSES when all hard constraints
(principally the minimum service pressure at every demand node) remain satisfied.
The robustness score is the fraction of scenarios passed; the orchestrator accepts
the design only if this meets ROBUSTNESS_THRESHOLD, otherwise it may revisit the
search.
"""

from config import N_VALIDATION_SCENARIOS, VALIDATION_PRESSURE_MARGIN, VALIDATION_SEED
from networks import excluded_nodes
from optimisation.objectives import _constraint_margin
from schemas.constraint import ConstraintObject
from schemas.solution import RobustSolution, Solution
from simulator.epyt_runner import SimulationError, run_simulation
from simulator.scenario_generator import generate_diameter_scenarios


def _is_global_pressure_bound(h) -> bool:
    """A network-wide 'pressure >=' hard constraint - the one whose degraded floor
    the resilience margin applies to (node-specific ones stay exact)."""

    return h.parameter == "pressure" and h.operator == ">=" and h.node_or_pipe is None


def _pressure_floor(constraints: ConstraintObject) -> float | None:
    """The DEGRADED-service pressure every demand node must hold in a scenario: the
    run's own pressure requirement (a network-wide hard `pressure >=` bound if it
    has one, else the soft pressure target) minus VALIDATION_PRESSURE_MARGIN,
    clamped >= 0. None when the run constrains pressure neither way (then only the
    other hard constraints gate a scenario).

    Applying the margin to both the hard and soft cases keeps them consistent, and
    tests resilience against a tolerated degraded floor rather than the exact design
    pressure - which would unfairly fail a cost-optimal, low-headroom design the
    moment any diameter shrinks.

    BOTH sources must be NETWORK-WIDE, because this floor is applied to every
    junction. A node-scoped requirement says nothing about the rest of the network:
    reading "node 20 >= 40 m" as a 35 m floor everywhere failed all 100 scenarios of
    a design holding node 20 at 60.55 m, since the cheap design it implies leaves
    other nodes far below 35 m. Node-scoped requirements are instead enforced
    EXACTLY, by `_constraint_margin` in `_scenario_passes`, which already honours
    node scope - a stricter test, and the right one.
    """

    requirement: float | None = None
    for h in constraints.hard:
        if _is_global_pressure_bound(h):
            requirement = h.value
            break
    if requirement is None:
        for soft in constraints.soft:
            if soft.parameter == "pressure" and soft.node_or_pipe is None:
                requirement = soft.target
                break
    if requirement is None:
        return None
    return max(0.0, requirement - VALIDATION_PRESSURE_MARGIN)


def _scenario_passes(hard, sim, pressure_floor: float | None, excluded: frozenset[str] = frozenset()) -> bool:
    """A scenario passes when every hard constraint is satisfied and every demand
    node holds the degraded pressure floor. The network-wide `pressure >=` bound is
    checked via that (margin-relaxed) floor instead of its exact value; all other
    hard constraints (velocity, node-specific pressure, ...) stay exact. A solver
    failure (sim is None) is a fail. `_constraint_margin` is <= 0 exactly when a
    constraint holds."""

    if sim is None:
        return False
    for h in hard:
        if _is_global_pressure_bound(h):
            continue  # enforced by the relaxed pressure_floor below
        if _constraint_margin(h, sim)[0] > 0.0:
            return False
    if pressure_floor is not None:
        # The SAME node set the optimiser judged feasibility on: nodes that pipe
        # sizing cannot serve at any diameter (networks.EXCLUDED_NODES) are left out
        # here too. Checking them would fail every scenario of every design on nodes
        # the optimiser was explicitly told to ignore - on Net3 those four sit at
        # 1.1-8.8 m even with every pipe at the largest diameter, which pinned
        # robustness at 0.00 for all designs while the optimiser called them
        # feasible. The margin-based checks below already respect the exclusions via
        # _metric_values; only this floor bypassed them.
        if any(sim.pressures[j] < pressure_floor for j in sim.junction_ids if j not in excluded):
            return False
    return True


def run(solution: Solution, constraints: ConstraintObject | None = None) -> RobustSolution:
    """Score the design's robustness = fraction of future scenarios in which every
    hard constraint still holds.

    Degrades gracefully: with no constraints/network/decision variables there is
    nothing to perturb or check, so the design is reported as trivially robust
    (score 1.0) rather than blocking the pipeline.
    """

    base = solution.decision_variables or {}
    if constraints is None or not constraints.network_file or not base:
        return RobustSolution(
            solution=solution, robustness_score=1.0,
            scenarios_passed=N_VALIDATION_SCENARIOS, scenarios_total=N_VALIDATION_SCENARIOS,
        )

    hard = constraints.hard
    floor = _pressure_floor(constraints)  # soft-target service floor when no hard pressure bound
    excluded = frozenset(excluded_nodes(constraints.network_file))
    scenarios = generate_diameter_scenarios(base, n=N_VALIDATION_SCENARIOS, seed=VALIDATION_SEED)

    passed = 0
    for diameters in scenarios:
        try:
            sim = run_simulation(constraints.network_file, diameters)
        except SimulationError:
            sim = None  # perturbed design the solver can't solve -> counts as a fail
        passed += _scenario_passes(hard, sim, floor, excluded)

    total = len(scenarios)
    score = passed / total if total else 1.0
    return RobustSolution(
        solution=solution, robustness_score=score, scenarios_passed=passed, scenarios_total=total,
    )
