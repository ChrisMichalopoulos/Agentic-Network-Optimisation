"""Agentic orchestrator built on LangGraph.

The Main Agent's control flow used to be a hardcoded `for`/`if` loop. Here the
same agents/tools become graph nodes, and the two conditional edges that used
to be plain Python `if`s -

    if not pareto_front.solutions:        relax_constraints(); re-optimise
    if robustness_score < THRESHOLD:      adjust_params(); re-optimise

- are replaced by a single LLM **router node** (see `agents/router.py`) that
inspects the run state and decides `relax` / `adjust` / `accept`.

Graph shape:

    translate -> optimise -> (has solutions?) -> select -> validate -> router
                                   |  no                                  |
                                   +----------------> router <------------+
                                                        |
                                       relax / adjust / accept(END)
    relax  -> optimise
    adjust -> optimise

`MAX_ITERATIONS` is the hard bound: once that many optimise passes have run,
the router is forced to `accept` regardless of the LLM, so the graph always
terminates. Every router decision is written to the AuditTrail.

The services the nodes need (the stateful OptimisationAgent, the AuditLogger,
the on_reasoning callback) are carried in the graph state so the Main Agent can
inject them - and so tests can patch the underlying agents exactly as before.
"""

from typing import Callable, Optional, TypedDict

from langgraph.graph import END, StateGraph

from agents import decision_agent, explainability_agent, preference_agent, router, translation_agent, validation_agent
from agents.optimisation_agent import OptimisationAgent
from config import MAX_ITERATIONS, ROBUSTNESS_THRESHOLD
from networks import excluded_pipes
from optimisation.algorithms import ensure_soft_pressure_target, soft_objective_names
from optimisation.objectives import PIPE_DIAMETERS_MM, evaluate, feasibility_bound
from schemas.constraint import ConstraintObject
from schemas.solution import ParetoFront, RobustSolution, Solution
from simulator.epyt_runner import SimulationError, get_pipe_ids, get_pipe_lengths, run_simulation
from utils import retry, usage
from utils.logger import AuditLogger


class OrchestratorState(TypedDict, total=False):
    # Problem / running data
    nl_input: str
    network_file: str
    constraints: ConstraintObject
    pareto_front: Optional[ParetoFront]
    selected: Optional[Solution]
    robust: Optional[RobustSolution]
    iteration: int
    route: str
    explanation: str
    # Injected services
    optimisation_agent: OptimisationAgent
    audit: AuditLogger
    on_reasoning: Callable[[str], None]
    ask_user: Callable[[str], str]
    on_front: Callable[[ParetoFront], None]
    on_explanation: Callable[[str], None]
    map_dir: Optional[str]


def _translate_node(state: OrchestratorState) -> dict:
    constraints = translation_agent.run(
        state["nl_input"],
        network_file=state["network_file"],
        ask_user=state.get("ask_user"),
        on_reasoning=state["on_reasoning"],
    )
    # Deterministic framing step, NOT left to the prompt: the Translation Agent is
    # already told to submit a soft pressure objective and does not reliably do it,
    # and without one the run is single-objective - one design, no options, no
    # headroom. The audited constraints include whatever is added, so the framing is
    # visible rather than silent.
    constraints = ensure_soft_pressure_target(constraints)
    state["audit"].constraint_object = constraints.model_dump()
    return {"constraints": constraints}


def _optimise_node(state: OrchestratorState) -> dict:
    front = state["optimisation_agent"].run(
        state["constraints"], on_reasoning=state["on_reasoning"], on_front=state.get("on_front")
    )
    return {
        "pareto_front": front,
        "iteration": state.get("iteration", 0) + 1,
        "selected": None,
        "robust": None,
    }


def _preferences_node(state: OrchestratorState) -> dict:
    """Optionally elicit the user's criteria preferences from the achievable front.

    The pairwise elicitation is now opt-in: the user may answer preference
    questions (for an AHP-weighted recommendation) or skip straight to picking a
    design. Either way the constraints end up carrying a PreferenceModel (a real
    one, or an equal-weight 'skipped' marker) so this step is not repeated on later
    graph iterations."""

    constraints = state["constraints"]
    if constraints.preferences is None:
        ask_user = state.get("ask_user")
        if preference_agent.should_elicit(ask_user):
            constraints.preferences = preference_agent.run(
                state["pareto_front"], ask_user=ask_user, on_reasoning=state["on_reasoning"]
            )
        if constraints.preferences is None:  # declined, non-interactive, or exhausted budget
            constraints.preferences = preference_agent.skipped_model(state["pareto_front"])
    return {"constraints": constraints}


def _select_node(state: OrchestratorState) -> dict:
    """The user picks the final design from the explained options (TOPSIS
    recommendation pre-selected); non-interactive runs auto-accept it. The choice
    vs recommendation is recorded on the audit trail."""

    selected, meta = decision_agent.choose(
        state["pareto_front"], state["constraints"], ask_user=state.get("ask_user"), on_reasoning=state["on_reasoning"]
    )
    state["audit"].set_selection(meta)
    return {"selected": selected}


def _validate_node(state: OrchestratorState) -> dict:
    robust = validation_agent.run(state["selected"], state["constraints"])
    return {"robust": robust}


def _explain_options_node(state: OrchestratorState) -> dict:
    """Explain how the candidate options differ (design, hydraulics, trade-offs)
    to inform selection. Runs once, before preferences are elicited; recorded on
    the AuditTrail and surfaced via on_explanation."""

    front = state.get("pareto_front")
    constraints = state["constraints"]
    if not front or not front.solutions or constraints.preferences is not None:
        return {}

    text = explainability_agent.run(
        front, constraints, on_reasoning=state["on_reasoning"], map_dir=state.get("map_dir")
    )
    state["audit"].set_explanation(text)
    on_explanation = state.get("on_explanation")
    if on_explanation and text:
        on_explanation(text)
    return {"explanation": text}


def _state_summary(state: OrchestratorState) -> dict:
    front = state.get("pareto_front")
    robust = state.get("robust")
    solutions = front.solutions if front else []
    violations: list[str] = []
    if robust is not None:
        violations = robust.solution.constraint_violations
    elif solutions:
        violations = solutions[0].constraint_violations

    return {
        "n_solutions": len(solutions),
        "n_feasible": sum(1 for s in solutions if s.feasible),
        "robustness_score": robust.robustness_score if robust else None,
        "robustness_threshold": ROBUSTNESS_THRESHOLD,
        "iteration": state.get("iteration", 0),
        "max_iterations": MAX_ITERATIONS,
        "violations": violations[:10],
        # Running LLM spend at this decision point. Differencing it across
        # consecutive router decisions gives the cost of each iteration, without
        # threading an iteration counter through every agent's call site.
        "cumulative_tokens": usage.summary()["total"]["total_tokens"],
    }


def _trace_row(summary: dict) -> dict:
    """The per-iteration numbers shared by both orchestrator modes."""

    return {
        "robustness_score": summary.get("robustness_score"),
        "n_solutions": summary.get("n_solutions"),
        "n_feasible": summary.get("n_feasible"),
        "cumulative_tokens": summary.get("cumulative_tokens"),
    }


def _termination_details(summary: dict) -> dict:
    """The numbers that make a termination reason interpretable in the audit."""

    robustness = summary.get("robustness_score")
    return {
        "iterations": summary.get("iteration", 0),
        "max_iterations": summary.get("max_iterations", MAX_ITERATIONS),
        "robustness_score": robustness,
        "meets_robustness_threshold": (
            None if robustness is None else robustness >= summary.get("robustness_threshold", ROBUSTNESS_THRESHOLD)
        ),
        "n_feasible": summary.get("n_feasible"),
    }


def _router_node(state: OrchestratorState) -> dict:
    summary = _state_summary(state)
    audit = state["audit"]

    if state.get("iteration", 0) >= MAX_ITERATIONS:
        audit.log_router_decision(
            iteration=state.get("iteration", 0),
            route="accept",
            rationale="iteration budget exhausted; accepting best solution found so far",
            reasoning="",
            state_summary=summary,
        )
        audit.set_termination("budget_exhausted", **_termination_details(summary))
        # forced=True: the budget ran out, the router was never consulted. Marked so
        # an evaluation doesn't score this as a routing DECISION the model made.
        audit.log_iteration(state.get("iteration", 0), route="accept", forced=True, **_trace_row(summary))
        return {"route": "accept"}

    decision = router.decide_route(summary, on_reasoning=state["on_reasoning"])
    audit.log_router_decision(
        iteration=state.get("iteration", 0),
        route=decision["route"],
        rationale=decision["rationale"],
        reasoning=decision["reasoning"],
        state_summary=summary,
    )
    if decision["route"] == "accept":
        audit.set_termination("accepted_on_merit", **_termination_details(summary))
    audit.log_iteration(state.get("iteration", 0), route=decision["route"], **_trace_row(summary))
    return {"route": decision["route"]}


def _binding_solution(state: OrchestratorState) -> Optional[Solution]:
    """The solution whose violations drove the relaxation: the validated one if
    present, otherwise the first member of the current front."""

    robust = state.get("robust")
    if robust is not None:
        return robust.solution
    front = state.get("pareto_front")
    if front and front.solutions:
        return front.solutions[0]
    return None


def _ceiling_bounds(constraints: ConstraintObject) -> list[float | None] | None:
    """What the NETWORK can achieve at best: each hard constraint's value under the
    all-largest-diameter design.

    Widening every pipe both raises pressures and lowers velocities, so this design
    is the compliance corner - no sizing can beat it on a `pressure >=` or
    `velocity <=` bound. That makes it the physical limit a relaxation has to clear,
    and it costs ONE simulation.

    Necessary because the front cannot be trusted to contain it: on a badly
    infeasible problem the returned front collapsed to 3 designs whose best worst-node
    pressure was 9.72 m, against the 49.62 m this network actually delivers - which
    sized the relaxation off a near-worthless design and gutted the requirement.

    Excluded pipes are left at their .inp diameter, exactly as the optimiser treats
    them (run_simulation only overrides the pipes it is handed).
    """

    try:
        all_pipes = get_pipe_ids(constraints.network_file)
        frozen = set(excluded_pipes(constraints.network_file))
        widest = max(PIPE_DIAMETERS_MM)
        sim = run_simulation(constraints.network_file, {p: widest for p in all_pipes if p not in frozen})
    except (SimulationError, ValueError):
        return None
    return [feasibility_bound(hard, sim) for hard in constraints.hard]


def _best_feasibility_bounds(state: OrchestratorState) -> list[float | None] | None:
    """For each hard constraint, the best value achievable - the better of what the
    network can physically do (`_ceiling_bounds`) and what any design on the current
    front achieves.

    The ceiling covers `>=`/`<=` bounds, where widening pipes is monotonically
    helpful; the front scan covers anything where it is not, so the two together
    degrade gracefully for constraint types the corner argument does not fit.
    """

    constraints = state["constraints"]
    best: list[float | None] = _ceiling_bounds(constraints) or [None] * len(constraints.hard)

    front = state.get("pareto_front")
    if not front or not front.solutions:
        return best

    try:
        pipe_lengths = get_pipe_lengths(constraints.network_file)
    except SimulationError:
        return best
    objective_names = soft_objective_names(constraints)

    for solution in front.solutions:
        try:
            _obj, _margins, _viol, sim = evaluate(
                solution.decision_variables, constraints, pipe_lengths, objective_names
            )
        except SimulationError:
            continue
        for i, hard in enumerate(constraints.hard):
            bound = feasibility_bound(hard, sim)
            if bound is None:
                continue
            if best[i] is None:
                best[i] = bound
            elif hard.operator == ">=":
                best[i] = max(best[i], bound)
            elif hard.operator == "<=":
                best[i] = min(best[i], bound)
    return best


def _relax_node(state: OrchestratorState) -> dict:
    constraints = state["constraints"]
    solution = _binding_solution(state)

    violations: list[str] = solution.constraint_violations if solution else []
    margins: list[float] | None = None
    feasible_bounds: list[float | None] | None = None
    if solution is not None:
        try:
            _obj, margins, _viol, sim = evaluate(
                solution.decision_variables,
                constraints,
                get_pipe_lengths(constraints.network_file),
                soft_objective_names(constraints),
            )
        except SimulationError:
            margins = None

    # Sized from the BEST design on the front, not the selected one - see
    # _best_feasibility_bounds. The margin alone cannot size the step either: for a
    # network-wide `pressure >=` bound it is a mean per-node deficit, not the
    # worst-node shortfall that decides feasibility.
    feasible_bounds = _best_feasibility_bounds(state)

    relaxed, events = retry.reasoned_relaxation(
        constraints,
        violations=violations,
        margins=margins,
        feasible_bounds=feasible_bounds,
        on_reasoning=state["on_reasoning"],
    )

    for event in events:
        if event.get("old_value") is None:
            continue  # deterministic-fallback marker; nothing numeric to record
        state["audit"].log_relaxation(
            iteration=state.get("iteration", 0),
            constraint_id=event["constraint_id"],
            old_value=event["old_value"],
            new_value=event["new_value"],
            rationale=event["rationale"],
        )

    # The trail recorded the constraints at TRANSLATION time; after a relaxation
    # that is no longer what the run is solving. Refresh it, or the audit reports a
    # bound the run never finished under - fatal for a system whose claim is
    # auditability. The original text stays on `raw_nl_input`, and every step is
    # itemised in `relaxations`.
    state["audit"].constraint_object = relaxed.model_dump()
    return {"constraints": relaxed}


def _adjust_node(state: OrchestratorState) -> dict:
    state["optimisation_agent"].adjust_params()
    return {}


def _after_optimise(state: OrchestratorState) -> str:
    front = state.get("pareto_front")
    return "explain_options" if front and front.solutions else "router"


def _after_router(state: OrchestratorState) -> str:
    return state["route"]


def build_orchestrator_graph():
    """Compile and return the agentic orchestrator graph."""

    builder = StateGraph(OrchestratorState)
    builder.add_node("translate", _translate_node)
    builder.add_node("optimise", _optimise_node)
    builder.add_node("preferences", _preferences_node)
    builder.add_node("select", _select_node)
    builder.add_node("validate", _validate_node)
    builder.add_node("router", _router_node)
    builder.add_node("relax", _relax_node)
    builder.add_node("adjust", _adjust_node)
    builder.add_node("explain_options", _explain_options_node)

    builder.set_entry_point("translate")
    builder.add_edge("translate", "optimise")
    builder.add_conditional_edges(
        "optimise", _after_optimise, {"explain_options": "explain_options", "router": "router"}
    )
    builder.add_edge("explain_options", "preferences")
    builder.add_edge("preferences", "select")
    builder.add_edge("select", "validate")
    builder.add_edge("validate", "router")
    builder.add_conditional_edges("router", _after_router, {"relax": "relax", "adjust": "adjust", "accept": END})
    builder.add_edge("relax", "optimise")
    builder.add_edge("adjust", "optimise")

    return builder.compile()


# Compiled once at import; the graph itself is stateless between invocations.
ORCHESTRATOR_GRAPH = build_orchestrator_graph()

# Each optimise retry traverses ~5 nodes; give the run room within the
# MAX_ITERATIONS bound enforced by the router.
RECURSION_LIMIT = MAX_ITERATIONS * 8 + 10
