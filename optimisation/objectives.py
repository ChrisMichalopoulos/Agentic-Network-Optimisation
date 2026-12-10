"""Objective functions for the pipe-diameter sizing problem.

Decision variables are a diameter (mm) per pipe, chosen from
PIPE_DIAMETERS_MM, and each pipe's cost comes from the PIPE_COST_COEFF/EXP cost
model. For a given candidate the EPyT hydraulic simulation is run
**exactly once** (`evaluate`), producing a single SimulationResult that is shared
by every objective scorer and every hard-constraint check via `ObjectiveContext`.

Each objective is its own small, named function (see OBJECTIVE_FUNCTIONS) that
*reads* the precomputed state - it must never call the simulator itself, so the
number of simulations is independent of the number of objectives. To add or
change an objective, edit/add one function and register it; nothing else moves.

Note: only hydraulic parameters (pressure, velocity) are evaluable from the
single steady-state simulation. Water-quality parameters (e.g. chlorine, water
age) would require a water-quality/extended-period simulation and are not
modelled here.
"""

from dataclasses import dataclass

from config import MAX_PRESSURE_DEFICIT, MAX_PRESSURE_SURPLUS
from networks import excluded_nodes
from schemas.constraint import ConstraintObject, HardConstraint, SoftConstraint
from simulator.epyt_runner import SimulationError, SimulationResult, run_simulation

# Available commercial pipe diameters (mm) - the classic Hanoi/Fujiwara set.
PIPE_DIAMETERS_MM: list[float] = [304.8, 406.4, 508.0, 609.6, 762.0, 1016.0]

# Pipe cost model: cost per metre (USD) = PIPE_COST_COEFF * diameter_mm ** PIPE_COST_EXP.
# Calibrated to the Hanoi/Fujiwara (1990) benchmark cost table (reproduces it to <0.2%).
# A different network with its own cost curve just needs its own coefficients here.
PIPE_COST_COEFF: float = 0.0086
PIPE_COST_EXP: float = 1.5

# Sentinel returned for an objective that cannot be evaluated for this candidate
# (solver failure, or a quantity that needs a simulation we don't run yet). Large
# so NSGA-II is pushed away from it.
OBJECTIVE_PENALTY = 1e6

_OPERATORS = {
    ">=": lambda v, target: v >= target,
    "<=": lambda v, target: v <= target,
    "==": lambda v, target: v == target,
    "!=": lambda v, target: v != target,
}


def diameter_options() -> list[float]:
    return list(PIPE_DIAMETERS_MM)


def _cost_per_metre(diameter_mm: float) -> float:
    """Cost per metre (USD) for a pipe of the given diameter, from the cost model
    cost = PIPE_COST_COEFF * diameter_mm ** PIPE_COST_EXP."""

    return PIPE_COST_COEFF * diameter_mm ** PIPE_COST_EXP


def pipe_cost(decision_variables: dict[str, float], pipe_lengths: dict[str, float]) -> float:
    """Total network pipe cost for the given diameters (USD)."""

    return sum(_cost_per_metre(d) * pipe_lengths[pipe_id] for pipe_id, d in decision_variables.items())


def _metric_values(parameter: str, sim: SimulationResult, node_or_pipe: str | None) -> dict[str, float]:
    """Return {id: value} for the given parameter.

    If node_or_pipe is None, returns values across all relevant network
    elements (junctions for node-based parameters, pipes for pipe-based
    parameters); otherwise returns just that single ID's value.
    """

    if parameter in ("pressure", "head"):
        all_values = sim.pressures if parameter == "pressure" else sim.heads
        ids = sim.junction_ids
    elif parameter in ("velocity", "flow"):
        all_values = sim.velocities if parameter == "velocity" else sim.flows
        ids = sim.pipe_ids
    else:
        raise ValueError(f"Parameter '{parameter}' cannot be evaluated from a hydraulic simulation")

    if node_or_pipe is None and parameter in ("pressure", "head"):
        # Network-wide view: drop nodes that pipe sizing cannot serve at all (see
        # networks.EXCLUDED_NODES). A node named explicitly falls through to the
        # branch below and is always honoured.
        skip = set(excluded_nodes(sim.network_file)) if sim.network_file else set()
        if skip:
            ids = [i for i in ids if i not in skip]

    if node_or_pipe is not None:
        if node_or_pipe not in all_values:
            raise ValueError(f"Unknown node/pipe ID '{node_or_pipe}' for parameter '{parameter}'")
        return {node_or_pipe: all_values[node_or_pipe]}

    return {i: all_values[i] for i in ids}


# --- Per-objective scorers ------------------------------------------------
#
# Every scorer has the signature fn(ctx, soft) -> float and reads only the
# precomputed ObjectiveContext (never the simulator). `soft` is the
# SoftConstraint that introduced this objective (carrying its target); it is
# None for objectives that don't need one (cost). All objectives are
# minimize-form (lower is better).


@dataclass
class ObjectiveContext:
    """The shared, precomputed state every objective scorer reads from.

    Built once per candidate in `evaluate`. `sim` is None when the EPANET solver
    failed for this candidate, in which case simulation-based objectives return
    OBJECTIVE_PENALTY.
    """

    sim: SimulationResult | None
    decision_variables: dict[str, float]
    pipe_lengths: dict[str, float]


def cost_objective(ctx: ObjectiveContext, soft: SoftConstraint | None = None) -> float:
    """Total network pipe cost (does not depend on the simulation)."""

    return pipe_cost(ctx.decision_variables, ctx.pipe_lengths)


def pressure_objective(ctx: ObjectiveContext, soft: SoftConstraint) -> float:
    """Pressure as a soft objective over the demand nodes (minimize-form).

    While any node is below the goal, the objective is the MEAN per-node pressure
    deficit (average shortfall in metres) — driving every node up to the goal.
    Once the deficit is zero (all nodes meet the goal), the objective becomes the
    NEGATIVE mean surplus, so extra headroom keeps improving it (a resilience-like
    reward) until cost trades it off. Lower is better throughout.

    The objective SATURATES outside an acceptable band around the target: the
    deficit is capped at MAX_PRESSURE_DEFICIT and the surplus reward at
    MAX_PRESSURE_SURPLUS (both per-node mean, in metres). This is a soft
    region-of-interest bound - designs far below the target are all treated as
    "unacceptable" and headroom beyond the cap is not rewarded - so NSGA-II
    concentrates its population near the target rather than on decision-irrelevant
    extremes (severe shortfall or pointless over-design). The cap is generous on
    the deficit side so most of the feasibility gradient is preserved.

    The mean (rather than the sum) is used so the objective has a comparable
    scale across networks with very different node counts (e.g. Hanoi ~30 vs
    Balerma ~450 demand nodes).
    """

    if ctx.sim is None:
        return OBJECTIVE_PENALTY
    try:
        values = _metric_values("pressure", ctx.sim, soft.node_or_pipe)
    except ValueError:
        return OBJECTIVE_PENALTY

    goal = soft.target
    n_nodes = len(values) or 1
    deficit = sum(max(goal - p, 0.0) for p in values.values()) / n_nodes
    if deficit > 0:
        return min(deficit, MAX_PRESSURE_DEFICIT)
    surplus = sum(max(p - goal, 0.0) for p in values.values()) / n_nodes
    return -min(surplus, MAX_PRESSURE_SURPLUS)


def velocity_objective(ctx: ObjectiveContext, soft: SoftConstraint) -> float:
    """Velocity is to be minimized: penalize the worst-pipe excess above target."""

    if ctx.sim is None:
        return OBJECTIVE_PENALTY
    try:
        values = _metric_values("velocity", ctx.sim, soft.node_or_pipe)
    except ValueError:
        return OBJECTIVE_PENALTY
    return max(0.0, max(values.values()) - soft.target)


# Registry: objective name -> scorer. `evaluate` dispatches on it, so adding an
# objective is a one-line change here plus its function above. Keyed by the soft
# constraint's PARAMETER name.
OBJECTIVE_FUNCTIONS = {
    "cost": cost_objective,
    "pressure": pressure_objective,
    "velocity": velocity_objective,
}

# Some objectives are reported under a clearer name than the raw parameter, so the
# value reads as a SCORE rather than a physical reading. The pressure objective is
# a deficit penalty (positive = nodes below the goal; negative = surplus headroom),
# not a pressure measurement - reporting it as "pressure" made downstream agents
# misread a negative value as a sub-atmospheric (vacuum) pressure. The scorer
# registry and hard-constraint checks still use the raw parameter name.
OBJECTIVE_DISPLAY_NAMES = {"pressure": "pressure_deficit"}


def objective_name(parameter: str) -> str:
    """The key an objective is reported under (see OBJECTIVE_DISPLAY_NAMES)."""

    return OBJECTIVE_DISPLAY_NAMES.get(parameter, parameter)


def feasibility_bound(hard: HardConstraint, sim: SimulationResult | None) -> float | None:
    """The bound at which THIS simulated design would exactly satisfy `hard`.

    Relaxation needs this, and it is NOT derivable from `_constraint_margin`: for a
    network-wide `pressure >=` bound that margin is the MEAN per-node deficit (a
    good search gradient, since it scales with how much of the network is
    under-pressured), which is far smaller than the shortfall at the worst node.
    Feasibility, though, is decided by the worst node alone - so relaxing by the
    mean leaves the design just as infeasible as before.

    Returns the worst-case value across the relevant elements, or None when it
    cannot be determined (no simulation, unknown parameter, or an operator for
    which "loosen to here" is undefined).
    """

    if sim is None:
        return None
    try:
        values = _metric_values(hard.parameter, sim, hard.node_or_pipe)
    except ValueError:
        return None
    if not values:
        return None
    if hard.operator == ">=":
        return min(values.values())
    if hard.operator == "<=":
        return max(values.values())
    return None


def _constraint_margin(hard: HardConstraint, sim: SimulationResult | None) -> tuple[float, str | None]:
    """Compute a feasibility margin for a hard constraint (<=0 means satisfied).

    Returns (margin, violation_message_or_None).
    """

    if sim is None:
        return 1e6, f"{hard.parameter} {hard.operator} {hard.value}{hard.unit}: not evaluated (solver failure)"

    try:
        values = _metric_values(hard.parameter, sim, hard.node_or_pipe)
    except ValueError as exc:
        return 1e6, str(exc)

    if hard.parameter == "pressure" and hard.operator == ">=":
        # Feasibility measure = MEAN per-node pressure deficit over the demand
        # nodes (0 when every node meets the goal), so the violation scales with
        # how much of the network is under-pressured, not just the worst node,
        # and stays comparable across networks of different sizes.
        deficient = {nid: hard.value - v for nid, v in values.items() if v < hard.value}
        mean_deficit = sum(deficient.values()) / (len(values) or 1)
        if mean_deficit > 0:
            worst_id = min(values, key=values.get)
            message = (
                f"mean pressure deficit {mean_deficit:.3f}{hard.unit}/node across {len(deficient)} node(s); "
                f"worst {worst_id} = {values[worst_id]:.3f}{hard.unit} < {hard.value}{hard.unit}"
            )
            return mean_deficit, message
        return 0.0, None

    if hard.operator == ">=":
        worst_id, worst_val = min(values.items(), key=lambda kv: kv[1])
        margin = hard.value - worst_val
    elif hard.operator == "<=":
        worst_id, worst_val = max(values.items(), key=lambda kv: kv[1])
        margin = worst_val - hard.value
    else:
        # ==, != : use the value furthest from satisfying the constraint
        check = _OPERATORS[hard.operator]
        worst_id, worst_val = max(values.items(), key=lambda kv: abs(kv[1] - hard.value))
        margin = 0.0 if check(worst_val, hard.value) else abs(worst_val - hard.value)

    if margin > 0:
        message = (
            f"{hard.parameter} at {worst_id} = {worst_val:.3f}{hard.unit} "
            f"violates {hard.operator} {hard.value}{hard.unit}"
        )
        return margin, message

    return margin, None


def evaluate(
    decision_variables: dict[str, float],
    constraints: ConstraintObject,
    pipe_lengths: dict[str, float],
    soft_objective_names: list[str],
) -> tuple[dict[str, float], list[float], list[str], SimulationResult | None]:
    """Score one candidate: run the simulation ONCE, then dispatch every
    objective and hard-constraint check over that single shared result.

    Returns (objectives, constraint_margins, violations, sim_result).
    constraint_margins has one entry per constraints.hard, in order, with
    margin <= 0 meaning the constraint is satisfied. sim_result is None if the
    EPANET solver failed.
    """

    # The one and only simulation for this candidate.
    try:
        sim = run_simulation(constraints.network_file, decision_variables)
    except SimulationError:
        sim = None

    ctx = ObjectiveContext(sim=sim, decision_variables=decision_variables, pipe_lengths=pipe_lengths)

    # The SoftConstraint that introduced each objective (first one wins), so the
    # scorer can read its target.
    soft_by_param: dict[str, SoftConstraint] = {}
    for soft in constraints.soft:
        if soft.parameter != "cost":
            soft_by_param.setdefault(soft.parameter, soft)

    objectives: dict[str, float] = {"cost": cost_objective(ctx)}
    for parameter in soft_objective_names:
        scorer = OBJECTIVE_FUNCTIONS.get(parameter)
        value = scorer(ctx, soft_by_param.get(parameter)) if scorer is not None else OBJECTIVE_PENALTY
        objectives[objective_name(parameter)] = value

    margins: list[float] = []
    violations: list[str] = []
    for hard in constraints.hard:
        margin, message = _constraint_margin(hard, sim)
        margins.append(margin)
        if message:
            violations.append(message)

    if sim is None:
        violations.append("EPANET solver failed for this candidate")

    return objectives, margins, violations, sim
