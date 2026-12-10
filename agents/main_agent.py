"""Main Agent: orchestrator, routing, and iteration control.

Pipeline:
  Translation Agent -> [Optimisation Agent -> Decision Agent -> Validation Agent] (retry loop)

Two orchestration modes (config.ORCHESTRATOR_MODE, overridable per call):
  - "agentic": routing is an LLM-driven LangGraph (agents/graph.py). An LLM
    router node decides relax / adjust / accept based on the run state.
  - "fixed":   the original deterministic for/if retry loop, kept for the
    ablation study (run both and compare).

Retry triggers (both modes):
  - No feasible solutions in the Pareto front -> relax constraints, re-optimize
  - Robustness score below threshold -> adjust optimisation params, re-optimize

Both modes return the same (RobustSolution, AuditTrail) contract, bounded by
MAX_ITERATIONS, and record their decisions in the AuditTrail.
"""

import argparse
import uuid
from typing import Callable

from agents import decision_agent, explainability_agent, preference_agent, translation_agent, validation_agent
from agents.optimisation_agent import OptimisationAgent
from config import MAX_ITERATIONS, NETWORK_FILE, ORCHESTRATOR_MODE, ROBUSTNESS_THRESHOLD
from networks import resolve_network
from optimisation.algorithms import ensure_soft_pressure_target
from schemas.audit import AuditTrail
from schemas.solution import ParetoFront, RobustSolution
from utils import usage
from utils.logger import AuditLogger
from utils.retry import relax_constraints


def run(
    nl_input: str,
    network_file: str = NETWORK_FILE,
    mode: str | None = None,
    on_reasoning: Callable[[str], None] = print,
    ask_user: Callable[[str], str] | None = None,
    on_front: Callable[[ParetoFront], None] | None = None,
    on_explanation: Callable[[str], None] | None = None,
    map_dir: str | None = None,
    audit_path: str | None = None,
) -> tuple[RobustSolution, AuditTrail]:
    """Run the full pipeline and return the robust recommendation + audit trail.

    `mode` defaults to config.ORCHESTRATOR_MODE ("agentic" | "fixed"). `ask_user`
    is the hook the Translation and Preference agents use to talk to the user.
    `on_front`, if given, is called with each Pareto front the Optimisation Agent
    produces (used to render the terminal Pareto plot). `on_explanation`, if given,
    receives the Explainability Agent's option comparison at the selection stage.
    `map_dir`, if given, is the directory the Explainability Agent renders its
    per-option network maps into (enabling the vision-model narration). `audit_path`,
    if given, is where the audit trail is written - defensively, in a finally, so an
    interrupted or failed run still leaves a (partial) trail on disk.
    """

    usage.reset()  # start a fresh LLM-usage tally for this run
    mode = mode or ORCHESTRATOR_MODE
    if mode == "fixed":
        return _run_fixed(nl_input, network_file, on_reasoning, ask_user, on_front, on_explanation, map_dir, audit_path)
    return _run_agentic(nl_input, network_file, on_reasoning, ask_user, on_front, on_explanation, map_dir, audit_path)


def _run_agentic(
    nl_input: str,
    network_file: str,
    on_reasoning: Callable[[str], None],
    ask_user: Callable[[str], str] | None,
    on_front: Callable[[ParetoFront], None] | None = None,
    on_explanation: Callable[[str], None] | None = None,
    map_dir: str | None = None,
    audit_path: str | None = None,
) -> tuple[RobustSolution, AuditTrail]:
    # Imported lazily so the fixed mode (and its tests) don't require langgraph.
    from agents.graph import ORCHESTRATOR_GRAPH, RECURSION_LIMIT

    audit = AuditLogger(session_id=str(uuid.uuid4()), nl_input=nl_input, constraint_object={})
    optimisation_agent = OptimisationAgent()
    final_state: dict = {}

    initial_state = {
        "nl_input": nl_input,
        "network_file": network_file,
        "iteration": 0,
        "optimisation_agent": optimisation_agent,
        "audit": audit,
        "on_reasoning": on_reasoning,
        "ask_user": ask_user,
        "on_front": on_front,
        "on_explanation": on_explanation,
        "map_dir": map_dir,
    }

    try:
        final_state = ORCHESTRATOR_GRAPH.invoke(initial_state, {"recursion_limit": RECURSION_LIMIT})

        robust = final_state.get("robust")
        if robust is None:
            raise RuntimeError("No solution was produced within MAX_ITERATIONS")

        return robust, audit.finalize(
            final_algorithm=optimisation_agent.algorithm,
            final_params=optimisation_agent.params,
            total_iterations=final_state.get("iteration", 1),
            orchestrator_mode="agentic",
        )
    finally:
        if audit_path:
            audit.save(
                audit_path,
                final_algorithm=getattr(optimisation_agent, "algorithm", "") or "",
                final_params=getattr(optimisation_agent, "params", {}) or {},
                total_iterations=final_state.get("iteration", 0),
                orchestrator_mode="agentic",
            )


def _run_fixed(
    nl_input: str,
    network_file: str,
    on_reasoning: Callable[[str], None] = print,
    ask_user: Callable[[str], str] | None = None,
    on_front: Callable[[ParetoFront], None] | None = None,
    on_explanation: Callable[[str], None] | None = None,
    map_dir: str | None = None,
    audit_path: str | None = None,
) -> tuple[RobustSolution, AuditTrail]:
    # Audit created before translation so an early failure still leaves a trail.
    audit = AuditLogger(session_id=str(uuid.uuid4()), nl_input=nl_input, constraint_object={})
    optimisation_agent = OptimisationAgent()
    robust: RobustSolution | None = None
    iteration = 0

    try:
        constraints = translation_agent.run(
            nl_input, network_file=network_file, ask_user=ask_user, on_reasoning=on_reasoning
        )
        constraints = ensure_soft_pressure_target(constraints)  # see the agentic note
        audit.constraint_object = constraints.model_dump()

        for iteration in range(MAX_ITERATIONS):
            pareto_front = optimisation_agent.run(constraints, on_reasoning=on_reasoning, on_front=on_front)

            if not pareto_front.solutions:
                audit.log_retry(
                    reason="no_feasible_solution",
                    iteration=iteration,
                    algo_params=optimisation_agent.params,
                    violation_summary="Pareto front is empty",
                )
                constraints = relax_constraints(constraints)
                audit.constraint_object = constraints.model_dump()  # keep the trail current
                continue

            # Explain how the options differ, then (optionally) elicit preferences,
            # before the user picks the final design - all grounded in the same front.
            if constraints.preferences is None:
                explanation = explainability_agent.run(
                    pareto_front, constraints, on_reasoning=on_reasoning, map_dir=map_dir
                )
                audit.set_explanation(explanation)
                if on_explanation and explanation:
                    on_explanation(explanation)
                if preference_agent.should_elicit(ask_user):
                    constraints.preferences = preference_agent.run(
                        pareto_front, ask_user=ask_user, on_reasoning=on_reasoning
                    )
                if constraints.preferences is None:
                    constraints.preferences = preference_agent.skipped_model(pareto_front)

            selected, selection_meta = decision_agent.choose(
                pareto_front, constraints, ask_user=ask_user, on_reasoning=on_reasoning
            )
            audit.set_selection(selection_meta)
            robust = validation_agent.run(selected, constraints)

            # Same per-iteration row the agentic router node records, so iteration
            # counts and per-iteration spend are directly comparable across modes.
            accepted = robust.robustness_score >= ROBUSTNESS_THRESHOLD
            audit.log_iteration(
                iteration + 1,
                route="accept" if accepted else "adjust",
                robustness_score=robust.robustness_score,
                n_solutions=len(pareto_front.solutions),
                n_feasible=sum(1 for s in pareto_front.solutions if s.feasible),
                cumulative_tokens=usage.summary()["total"]["total_tokens"],
            )

            if accepted:
                audit.set_termination(
                    "accepted_on_merit",
                    iterations=iteration + 1,
                    max_iterations=MAX_ITERATIONS,
                    robustness_score=robust.robustness_score,
                    meets_robustness_threshold=True,
                    n_feasible=sum(1 for s in pareto_front.solutions if s.feasible),
                )
                break

            violations = robust.solution.constraint_violations
            audit.log_retry(
                reason="robustness_below_threshold",
                iteration=iteration,
                algo_params=optimisation_agent.params,
                violation_summary="; ".join(violations) if violations else "robustness below threshold",
            )
            optimisation_agent.adjust_params()

        if robust is None:
            raise RuntimeError("No solution was produced within MAX_ITERATIONS")

        if audit.termination["reason"] == "incomplete":  # loop ran out of iterations
            audit.set_termination(
                "budget_exhausted",
                iterations=iteration + 1,
                max_iterations=MAX_ITERATIONS,
                robustness_score=robust.robustness_score,
                meets_robustness_threshold=robust.robustness_score >= ROBUSTNESS_THRESHOLD,
            )

        return robust, audit.finalize(
            final_algorithm=optimisation_agent.algorithm,
            final_params=optimisation_agent.params,
            total_iterations=iteration + 1,
            orchestrator_mode="fixed",
        )
    finally:
        if audit_path:
            audit.save(
                audit_path,
                final_algorithm=getattr(optimisation_agent, "algorithm", "") or "",
                final_params=getattr(optimisation_agent, "params", {}) or {},
                total_iterations=iteration + 1,
                orchestrator_mode="fixed",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the hydraulic network optimization pipeline.")
    parser.add_argument("--input", required=True, help="Natural language constraint description")
    parser.add_argument(
        "--network",
        default=NETWORK_FILE,
        help="Network name from networks.NETWORKS (e.g. 'net1', 'hanoi') or a direct path to an .inp file",
    )
    parser.add_argument(
        "--mode",
        choices=["agentic", "fixed"],
        default=None,
        help="Orchestrator mode (defaults to config.ORCHESTRATOR_MODE)",
    )
    args = parser.parse_args()

    robust, audit_trail = run(args.input, network_file=resolve_network(args.network), mode=args.mode)

    print(robust.model_dump_json(indent=2))
    print(audit_trail.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
