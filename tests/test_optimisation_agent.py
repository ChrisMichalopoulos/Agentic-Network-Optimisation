"""Tests for the EPyT/pymoo-backed Optimisation Agent's ReAct loop.

The per-iteration LLM call (_call_llm) is mocked to return a fake assistant
message that carries a `tool_calls` entry (continue_optimisation /
restart_optimisation / terminate), so the underlying NSGA-II + EPyT runs stay
fast and offline. Params are kept tiny (pop_size=4, gen_chunk=1, small
generation budgets). on_reasoning is set to a no-op to keep test output quiet.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.termination import get_termination

from agents.optimisation_agent import OptimisationAgent
from config import (
    OPTIMISATION_HV_PLATEAU_TOL,
    OPTIMISATION_MAX_INFEASIBLE_RESTARTS,
    OPTIMISATION_MAX_TOTAL_GENERATIONS,
    OPTIMISATION_PLATEAU_BATCHES,
    POP_SIZE_BOUNDS,
)
from networks import NETWORKS
from schemas.solution import Solution
from optimisation.algorithms import PipeSizingProblem, build_algorithm, run_generations, seeded_sampling
from schemas.constraint import ConstraintObject, HardConstraint, SoftConstraint
from schemas.solution import ParetoFront

_NO_REASONING = lambda *_args, **_kwargs: None  # noqa: E731


def _hanoi_constraints() -> ConstraintObject:
    return ConstraintObject(
        hard=[HardConstraint(parameter="pressure", operator=">=", value=20.0, unit="m", node_or_pipe=None)],
        soft=[SoftConstraint(parameter="cost", target=0.0, unit="USD", node_or_pipe=None)],
        network_file=NETWORKS["hanoi"],
        raw_nl_input="Keep pressure above 20m at all nodes, minimize cost",
    )


def _tool_message(tool_name: str, args: dict | None = None, reasoning: str = "some reasoning", content: str = ""):
    """Build a fake assistant message with a single tool call, mimicking the
    shape the OpenAI SDK returns for deepseek-reasoner tool calls."""

    tool_call = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name=tool_name, arguments=json.dumps(args or {})),
    )
    return SimpleNamespace(reasoning_content=reasoning, content=content, tool_calls=[tool_call])


def _no_tool_message(reasoning: str = "some reasoning", content: str = "I am unsure"):
    return SimpleNamespace(reasoning_content=reasoning, content=content, tool_calls=None)


def _hanoi_two_objective_constraints() -> ConstraintObject:
    """Cost + a soft pressure objective -> two objectives -> NSGA-II."""
    return ConstraintObject(
        hard=[HardConstraint(parameter="pressure", operator=">=", value=20.0, unit="m", node_or_pipe=None)],
        soft=[
            SoftConstraint(parameter="cost", target=0.0, unit="USD", node_or_pipe=None),
            SoftConstraint(parameter="pressure", target=30.0, unit="m", node_or_pipe=None),
        ],
        network_file=NETWORKS["hanoi"],
        raw_nl_input="minimize cost and push pressure toward 30m",
    )


def _stepped(constraints: ConstraintObject, pop_size: int, n_gen: int):
    problem = PipeSizingProblem(constraints)
    algo, _ = build_algorithm(problem.n_obj, pop_size, seeded_sampling(problem, pop_size))
    algo.setup(problem, termination=get_termination("n_gen", n_gen), seed=1, verbose=False)
    return run_generations(algo, problem, n_gen, description="test", hv_nadir=None)


def test_run_generations_reports_hypervolume_for_multi_objective():
    """Multi-objective batches carry the hypervolume + non-dominated count (the
    real convergence signal, since the seeded corners pin the per-objective
    extremes)."""

    history, hv_nadir = _stepped(_hanoi_two_objective_constraints(), pop_size=20, n_gen=6)

    assert hv_nadir is not None
    assert all("hypervolume" in entry and "n_nondominated" in entry for entry in history)
    # hypervolume is non-decreasing-ish and ends above where it started as the
    # front fills in between the pinned corners.
    hvs = [entry["hypervolume"] for entry in history]
    assert hvs[-1] >= hvs[0]


def test_run_generations_omits_hypervolume_for_single_objective():
    """Single-objective (GA) runs have no hypervolume; convergence is the best
    value plateau, so no hypervolume/nadir is produced."""

    history, hv_nadir = _stepped(_hanoi_constraints(), pop_size=20, n_gen=4)

    assert hv_nadir is None
    assert all("hypervolume" not in entry for entry in history)
    assert all("cost" in entry for entry in history)


def test_build_algorithm_selects_by_objective_count():
    algo1, name1 = build_algorithm(n_obj=1, pop_size=10)
    assert isinstance(algo1, GA) and name1 == "GA"

    algo2, name2 = build_algorithm(n_obj=2, pop_size=10)
    assert isinstance(algo2, NSGA2) and name2 == "NSGA-II"


def test_run_uses_ga_for_single_objective():
    agent = OptimisationAgent(pop_size=4, gen_chunk=1, max_iterations=3, max_total_gens=3)
    with patch("agents.optimisation_agent._call_llm", return_value=_tool_message("terminate")):
        agent.run(_hanoi_constraints(), on_reasoning=_NO_REASONING)  # cost-only -> single objective
    assert agent.algorithm == "GA"


def test_run_uses_nsga2_for_multiple_objectives():
    agent = OptimisationAgent(pop_size=4, gen_chunk=1, max_iterations=3, max_total_gens=3)
    with patch("agents.optimisation_agent._call_llm", return_value=_tool_message("terminate")):
        agent.run(_hanoi_two_objective_constraints(), on_reasoning=_NO_REASONING)
    assert agent.algorithm == "NSGA-II"


def test_run_terminates_immediately_returns_pareto_front():
    constraints = _hanoi_constraints()
    agent = OptimisationAgent(pop_size=4, gen_chunk=1, max_iterations=3, max_total_gens=3)

    with patch("agents.optimisation_agent._call_llm", return_value=_tool_message("terminate")):
        front = agent.run(constraints, on_reasoning=_NO_REASONING)

    assert isinstance(front, ParetoFront)
    assert front.solutions
    for solution in front.solutions:
        assert "cost" in solution.objectives
        assert solution.decision_variables  # one diameter per pipe

    assert [entry["action"] for entry in agent.react_log] == ["terminate"]
    assert agent.react_log[0]["reasoning"] == "some reasoning"
    assert agent.react_log[0]["tool_call"] == {"name": "terminate", "args": {}}


def test_run_continues_then_terminates():
    constraints = _hanoi_constraints()
    agent = OptimisationAgent(pop_size=4, gen_chunk=1, max_iterations=3, max_total_gens=3)

    responses = [
        _tool_message("continue_optimisation", {"n_generations": 1}),
        _tool_message("terminate"),
    ]
    with patch("agents.optimisation_agent._call_llm", side_effect=responses):
        front = agent.run(constraints, on_reasoning=_NO_REASONING)

    assert front.solutions
    assert [entry["action"] for entry in agent.react_log] == ["continue", "terminate"]
    assert agent.react_log[0]["tool_call"] == {"name": "continue_optimisation", "args": {"n_generations": 1}}


def test_run_restarts_with_new_pop_size():
    constraints = _hanoi_constraints()
    agent = OptimisationAgent(pop_size=4, gen_chunk=1, max_iterations=3, max_total_gens=3)

    responses = [
        _tool_message("restart_optimisation", {"pop_size": 6}),
        _tool_message("terminate"),
    ]
    with patch("agents.optimisation_agent._call_llm", side_effect=responses):
        front = agent.run(constraints, on_reasoning=_NO_REASONING)

    assert front.solutions
    assert [entry["action"] for entry in agent.react_log] == ["restart", "terminate"]
    assert front.params_used["pop_size"] == 6


def test_run_continues_on_missing_tool_call():
    """A missing tool call means the reasoning was truncated (max_tokens), NOT an
    intent to stop - the model signals stop via the terminate tool. So the agent
    CONTINUES rather than silently terminating after one batch (the old behaviour,
    which prematurely ended large-network runs). The loop stays bounded, so it still
    stops once the generation budget is exhausted."""

    constraints = _hanoi_constraints()
    agent = OptimisationAgent(pop_size=4, gen_chunk=1, max_iterations=3, max_total_gens=3)

    with patch("agents.optimisation_agent._call_llm", return_value=_no_tool_message()):
        front = agent.run(constraints, on_reasoning=_NO_REASONING)

    assert front.solutions
    actions = [entry["action"] for entry in agent.react_log]
    assert actions[0] == "continue"          # did not stop after the initial batch
    assert actions[-1] == "terminate"        # eventually stops on budget exhaustion
    assert agent.react_log[0]["tool_call"] is None


def test_run_terminates_on_invalid_restart_pop_size():
    """A restart with a non-positive / unchanged pop_size falls back to terminate."""

    constraints = _hanoi_constraints()
    agent = OptimisationAgent(pop_size=4, gen_chunk=1, max_iterations=3, max_total_gens=3)

    with patch("agents.optimisation_agent._call_llm", return_value=_tool_message("restart_optimisation", {"pop_size": 4})):
        front = agent.run(constraints, on_reasoning=_NO_REASONING)

    assert front.solutions
    assert agent.react_log[0]["action"] == "terminate"


def test_run_stops_when_generation_budget_exhausted_without_llm_call():
    constraints = _hanoi_constraints()
    agent = OptimisationAgent(pop_size=4, gen_chunk=1, max_iterations=5, max_total_gens=1)

    with patch("agents.optimisation_agent._call_llm", side_effect=AssertionError("LLM should not be called")):
        front = agent.run(constraints, on_reasoning=_NO_REASONING)

    assert front.solutions
    assert len(agent.react_log) == 1
    assert agent.react_log[0]["action"] == "terminate"
    assert agent.react_log[0]["reasoning"] == ""


class _StubProblem:
    """Minimal stand-in for PipeSizingProblem for parameter-sizing tests."""

    n_var = 34
    objective_order = ["cost", "pressure"]


def test_no_args_agent_auto_sizes_from_problem():
    agent = OptimisationAgent()
    assert agent._auto_size is True

    agent._resolve_parameters(_StubProblem())

    # 34 pipes, 2 objectives -> 4*34 + 10 = 146; applied once, then frozen.
    assert agent.pop_size == 146
    assert agent._auto_size is False


def test_explicit_params_opt_out_of_auto_sizing():
    agent = OptimisationAgent(pop_size=4, gen_chunk=1, max_iterations=3, max_total_gens=3)
    assert agent._auto_size is False

    agent._resolve_parameters(_StubProblem())  # no-op when not auto-sizing

    assert agent.pop_size == 4
    assert agent.max_total_gens == 3


# --- terminate guard: plateau must be CONFIRMED across consecutive batches ----
#
# These pin the behaviour described in the config note. The guard previously also
# required a fraction of the generation budget to be spent, which forced ~70
# generations past convergence on Hanoi; it is now evidence-based only.

def _sized_agent():
    """An agent that looks problem-sized, so the guard applies (it deliberately
    leaves the tests' explicit-param runs alone)."""

    agent = OptimisationAgent()
    agent._sized_from_problem = True
    agent.max_total_gens = 400
    agent.gen_chunk = 20
    return agent


_DELIBERATE_TERMINATE = {
    "action": "terminate", "n_generations": None, "pop_size": None,
    "thought": "converged", "reasoning": "", "tool_call": "terminate",
}

_FLAT = [{"cost": 6.20e6}, {"cost": 6.1995e6}]          # within tolerance
_IMPROVING = [{"cost": 7.0e6}, {"cost": 6.3e6}]         # 10% gain


def test_terminate_vetoed_until_the_plateau_is_confirmed():
    """One flat batch is not enough: a GA can stall and then improve."""

    agent = _sized_agent()
    agent._update_plateau(_FLAT, "cost")

    assert agent._plateau_streak == 1 < OPTIMISATION_PLATEAU_BATCHES
    assert agent._guard_terminate(dict(_DELIBERATE_TERMINATE), 100)["action"] == "continue"


def test_terminate_honoured_once_enough_flat_batches_accumulate():
    agent = _sized_agent()
    for _ in range(OPTIMISATION_PLATEAU_BATCHES):
        agent._update_plateau(_FLAT, "cost")

    assert agent._guard_terminate(dict(_DELIBERATE_TERMINATE), 100)["action"] == "terminate"


def test_an_improving_batch_resets_the_plateau_streak():
    """The streak must be CONSECUTIVE - progress invalidates earlier flat batches."""

    agent = _sized_agent()
    for _ in range(OPTIMISATION_PLATEAU_BATCHES):
        agent._update_plateau(_FLAT, "cost")
    agent._update_plateau(_IMPROVING, "cost")

    assert agent._plateau_streak == 0
    assert agent._guard_terminate(dict(_DELIBERATE_TERMINATE), 100)["action"] == "continue"


def test_unmeasurable_batch_leaves_the_streak_untouched():
    """A batch too short to compare is no evidence either way - neither a plateau
    nor a reset."""

    agent = _sized_agent()
    agent._update_plateau(_FLAT, "cost")
    agent._update_plateau([{"cost": 6.0e6}], "cost")  # single generation: nothing to diff

    assert agent._plateau_streak == 1


def test_terminate_honoured_regardless_once_the_budget_is_spent():
    """With no generations left there is nothing to continue into."""

    agent = _sized_agent()
    assert agent._plateau_streak == 0
    assert agent._guard_terminate(dict(_DELIBERATE_TERMINATE), 400)["action"] == "terminate"


def test_fallback_terminate_is_never_vetoed():
    """tool_call None marks an error/truncation fallback, not a judgement to stop."""

    agent = _sized_agent()
    fallback = {**_DELIBERATE_TERMINATE, "tool_call": None}

    assert agent._guard_terminate(fallback, 100)["action"] == "terminate"


def test_adjust_params_increases_search_effort_within_the_declared_limits():
    """A retry widens the search, but never past the ceilings config declares.

    Uncapped, repeated retries compounded without bound - 204 -> 306 -> 459 -> 688
    -> 1032 generations on Hanoi - so a run that could not satisfy the robustness
    gate got more expensive every lap. Note a DEFAULT agent already sits at
    OPTIMISATION_MAX_TOTAL_GENERATIONS, so here only the population can grow; the
    effort product is what must increase.
    """

    agent = OptimisationAgent()
    before = agent.pop_size * agent.max_total_gens

    agent.adjust_params()

    assert agent.pop_size * agent.max_total_gens > before
    assert agent.max_total_gens <= OPTIMISATION_MAX_TOTAL_GENERATIONS
    assert agent.pop_size <= POP_SIZE_BOUNDS[1]


def test_adjust_params_stops_compounding_at_the_ceiling():
    """Repeated retries converge on the declared limits instead of growing forever."""

    agent = OptimisationAgent()
    for _ in range(20):  # far more retries than MAX_ITERATIONS would ever allow
        agent.adjust_params()

    assert agent.max_total_gens == OPTIMISATION_MAX_TOTAL_GENERATIONS
    assert agent.pop_size == POP_SIZE_BOUNDS[1]


# --- restart guard: an infeasible front is not evidence of too small a search ---
#
# An over-constrained problem has no feasible solution at ANY population size. The
# rubric used to prescribe restart in exactly that case and exclude terminate from
# it, leaving no exit: observed behaviour was restart after restart with a growing
# population until the generation budget was gone. Terminating hands the front to
# the orchestrator, the only component that can relax a constraint.

_RESTART_REQUEST = {
    "action": "restart", "n_generations": None, "pop_size": 200,
    "thought": "no feasible solutions", "reasoning": "", "tool_call": "restart_optimisation",
}


def _solution(feasible: bool) -> Solution:
    return Solution(
        decision_variables={"1": 304.8}, objectives={"cost": 1.0},
        constraint_violations=[] if feasible else ["pressure >= 55m: missed"],
        feasible=feasible,
    )


def test_restart_on_an_infeasible_front_is_allowed_once():
    """One second chance, in case the population really was degenerate."""

    agent = _sized_agent()
    assert agent._guard_restart(dict(_RESTART_REQUEST), [_solution(False)] * 3)["action"] == "restart"


def test_further_infeasible_restarts_are_turned_into_terminate():
    agent = _sized_agent()
    for _ in range(OPTIMISATION_MAX_INFEASIBLE_RESTARTS):
        agent._guard_restart(dict(_RESTART_REQUEST), [_solution(False)] * 3)

    decision = agent._guard_restart(dict(_RESTART_REQUEST), [_solution(False)] * 3)

    assert decision["action"] == "terminate"
    assert decision["pop_size"] is None
    assert "over-constrained" in decision["thought"]


def test_restart_with_a_feasible_front_is_never_capped():
    """Restarting a front that HAS feasible solutions is a legitimate search
    decision - it is neither counted nor overridden."""

    agent = _sized_agent()
    front = [_solution(True)] + [_solution(False)] * 3
    for _ in range(5):
        assert agent._guard_restart(dict(_RESTART_REQUEST), front)["action"] == "restart"
    assert agent._infeasible_restarts == 0
