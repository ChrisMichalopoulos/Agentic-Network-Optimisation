"""End-to-end smoke tests: confirm the pipeline runs and returns objects
matching the Pydantic schemas, using a tiny NSGA-II run on Hanoi.

Both orchestrator modes are covered:
  - "fixed":   the deterministic for/if retry loop.
  - "agentic": the LangGraph orchestrator with the LLM router node.

The Translation Agent and the LLM router are mocked so the tests stay offline
and deterministic; the Optimisation Agent is configured with a generation
budget of 1 so it terminates after a single chunk without any LLM decision.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agents import main_agent
from agents.optimisation_agent import OptimisationAgent
from networks import NETWORKS
from schemas.audit import AuditTrail
from schemas.constraint import ConstraintObject, HardConstraint, SoftConstraint
from schemas.solution import RobustSolution

NL_INPUT = "Keep pressure above 20m at all nodes, minimize cost"


def _fake_constraints(nl_input: str, network_file: str = NETWORKS["hanoi"], **kwargs) -> ConstraintObject:
    return ConstraintObject(
        hard=[HardConstraint(parameter="pressure", operator=">=", value=20.0, unit="m", node_or_pipe=None)],
        soft=[SoftConstraint(parameter="cost", target=0.0, unit="USD", node_or_pipe=None)],
        network_file=network_file,
        raw_nl_input=nl_input,
    )


def _small_optimisation_agent() -> OptimisationAgent:
    return OptimisationAgent(pop_size=4, gen_chunk=1, max_iterations=1, max_total_gens=1)


def _accept_route(summary, on_reasoning=None):
    return {"route": "accept", "rationale": "robust enough", "reasoning": ""}


def _run_pipeline(nl_input: str, mode: str, route_fn=_accept_route, **kwargs):
    with (
        patch("agents.translation_agent.run", side_effect=_fake_constraints),
        patch("agents.main_agent.OptimisationAgent", side_effect=_small_optimisation_agent),
        patch("agents.router.decide_route", side_effect=route_fn),
        patch("agents.explainability_agent.run", side_effect=lambda *a, **k: "explanation (mocked)"),
    ):
        return main_agent.run(nl_input, mode=mode, on_reasoning=lambda *_: None, **kwargs)


@pytest.mark.parametrize("mode", ["fixed", "agentic"])
def test_pipeline_runs_end_to_end(mode):
    robust, audit_trail = _run_pipeline(NL_INPUT, mode=mode, network_file=NETWORKS["hanoi"])

    assert isinstance(robust, RobustSolution)
    assert isinstance(audit_trail, AuditTrail)
    assert audit_trail.orchestrator_mode == mode


@pytest.mark.parametrize("mode", ["fixed", "agentic"])
def test_pipeline_returns_feasible_robust_solution(mode):
    robust, _ = _run_pipeline(NL_INPUT, mode=mode)

    assert robust.robustness_score >= 0.0
    assert robust.scenarios_total > 0


@pytest.mark.parametrize("mode", ["fixed", "agentic"])
def test_iterations_trace_and_termination_are_recorded(mode):
    """Both modes record the same per-iteration trace and a structured reason for
    stopping, so `total_iterations` is interpretable (and comparable across the
    agentic/fixed ablation) rather than a bare number."""

    _, audit_trail = _run_pipeline(NL_INPUT, mode=mode)

    assert audit_trail.termination["reason"] in {"accepted_on_merit", "budget_exhausted"}
    assert len(audit_trail.iterations_trace) == audit_trail.total_iterations
    row = audit_trail.iterations_trace[-1]
    assert row["route"] == "accept"
    assert row["cumulative_tokens"] is not None  # per-iteration spend is derivable


def test_budget_exhaustion_is_distinguished_from_acceptance():
    """A router that never accepts must terminate as `budget_exhausted`, NOT as an
    acceptance - otherwise a censored iteration count reads as a converged one."""

    def _never_accept(summary, on_reasoning=None):
        return {"route": "adjust", "rationale": "keep going", "reasoning": ""}

    _, audit_trail = _run_pipeline(NL_INPUT, mode="agentic", route_fn=_never_accept)

    assert audit_trail.termination["reason"] == "budget_exhausted"
    assert audit_trail.total_iterations == audit_trail.termination["max_iterations"]
    assert [row["route"] for row in audit_trail.iterations_trace][:-1] == ["adjust"] * (
        audit_trail.total_iterations - 1
    )


@pytest.mark.parametrize("mode", ["fixed", "agentic"])
def test_interactive_user_selection_is_recorded(mode):
    """With an ask_user hook, the user declines the optional preference questions
    and directly picks an option; the choice is recorded on the audit trail."""

    replies = iter(["no", "1"])  # 1) skip preference questions, 2) pick the first option

    def ask_user(_prompt: str) -> str:
        return next(replies)

    _, audit_trail = _run_pipeline(NL_INPUT, mode=mode, ask_user=ask_user)

    assert audit_trail.selection["source"] == "user"
    assert audit_trail.selection["chosen_labels"]  # a labelled option was chosen
    assert "followed_recommendation" in audit_trail.selection


@pytest.mark.parametrize("mode", ["fixed", "agentic"])
def test_non_interactive_selection_is_auto(mode):
    """Without an ask_user hook the selection auto-accepts the TOPSIS recommendation."""

    _, audit_trail = _run_pipeline(NL_INPUT, mode=mode)
    assert audit_trail.selection["source"] == "auto"
    assert audit_trail.selection["followed_recommendation"] is True


@pytest.mark.parametrize("mode", ["fixed", "agentic"])
def test_audit_trail_records_session_metadata(mode):
    _, audit_trail = _run_pipeline(NL_INPUT, mode=mode)

    assert audit_trail.nl_input == NL_INPUT
    assert audit_trail.total_iterations >= 1
    assert audit_trail.final_algorithm


def test_agentic_router_decision_is_logged():
    _, audit_trail = _run_pipeline(NL_INPUT, mode="agentic")

    assert len(audit_trail.router_decisions) == 1
    assert audit_trail.router_decisions[0].route == "accept"
    assert audit_trail.router_decisions[0].rationale


def test_agentic_router_drives_adjust_then_accept():
    """A low-robustness solution should make the router retry (adjust) before
    accepting, with both decisions recorded in the AuditTrail."""

    routes = iter(
        [
            {"route": "adjust", "rationale": "not robust enough; widen search", "reasoning": ""},
            {"route": "accept", "rationale": "good enough now", "reasoning": ""},
        ]
    )

    def _route_fn(summary, on_reasoning=None):
        return next(routes)

    def _low_robustness(selected, constraints=None):
        return RobustSolution(solution=selected, robustness_score=0.0, scenarios_passed=0, scenarios_total=50)

    with patch("agents.validation_agent.run", side_effect=_low_robustness):
        _, audit_trail = _run_pipeline(NL_INPUT, mode="agentic", route_fn=_route_fn)

    assert [d.route for d in audit_trail.router_decisions] == ["adjust", "accept"]
    assert audit_trail.total_iterations == 2


def _relax_tool_message(constraint_id="0", new_value=18.0, rationale="loosen the binding pressure bound"):
    tool_call = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(
            name="relax_constraint",
            arguments=json.dumps({"constraint_id": constraint_id, "new_value": new_value, "rationale": rationale}),
        ),
    )
    return SimpleNamespace(reasoning_content="", content="", tool_calls=[tool_call])


def test_agentic_relax_path_logs_relaxation():
    """When the router chooses relax, the targeted relaxation (value + rationale)
    is recorded in the AuditTrail and the constraints are loosened."""

    routes = iter(
        [
            {"route": "relax", "rationale": "infeasible; loosen pressure", "reasoning": ""},
            {"route": "accept", "rationale": "feasible now", "reasoning": ""},
        ]
    )

    def _route_fn(summary, on_reasoning=None):
        return next(routes)

    with patch("utils.retry._call_llm", return_value=_relax_tool_message()):
        _, audit_trail = _run_pipeline(NL_INPUT, mode="agentic", route_fn=_route_fn)

    assert len(audit_trail.relaxations) == 1
    assert audit_trail.relaxations[0].new_value == 18.0
    assert audit_trail.relaxations[0].rationale
    assert "pressure" in audit_trail.relaxations[0].constraint_id


# --- problem framing: a pressure bound must also give a pressure OBJECTIVE -----

def _hard_bound_only(nl_input: str, network_file: str = NETWORKS["hanoi"], **kwargs) -> ConstraintObject:
    """Translation returning a hard pressure bound and NO soft target - the shape
    that made a real app run produce a single design, one map, and nothing for the
    decision-support agents to work with."""

    return ConstraintObject(
        hard=[HardConstraint(parameter="pressure", operator=">=", value=20.0, unit="m", node_or_pipe=None)],
        soft=[],
        network_file=network_file,
        raw_nl_input=nl_input,
    )


@pytest.mark.parametrize("mode", ["fixed", "agentic"])
def test_a_bare_pressure_bound_gains_a_pressure_objective(mode):
    """Both orchestrators frame the problem deterministically after translation, so a
    bound-only request still becomes bi-objective and yields a trade-off front."""

    with (
        patch("agents.translation_agent.run", side_effect=_hard_bound_only),
        patch("agents.main_agent.OptimisationAgent", side_effect=_small_optimisation_agent),
        patch("agents.router.decide_route", side_effect=_accept_route),
        patch("agents.explainability_agent.run", side_effect=lambda *a, **k: "explanation (mocked)"),
    ):
        _, audit_trail = main_agent.run(NL_INPUT, mode=mode, on_reasoning=lambda *_: None)

    soft = audit_trail.constraint_object["soft"]
    assert [s["parameter"] for s in soft] == ["pressure"]
    assert soft[0]["target"] == 20.0          # mirrors the bound, not offset above it
    assert audit_trail.constraint_object["hard"][0]["value"] == 20.0   # the bound is untouched
