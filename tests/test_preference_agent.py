"""Tests for the post-optimisation Preference Agent (AHP elicitation).

The DeepSeek call is mocked; the agent is fed a small Pareto front and asked to
turn pairwise judgments into AHP weights. Single-criterion fronts skip the LLM
entirely; inconsistent judgments are re-elicited.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

from agents import preference_agent
from schemas.solution import ParetoFront, Solution

_NO_REASONING = lambda *_args, **_kwargs: None  # noqa: E731


def _front(objectives_list: list[dict]) -> ParetoFront:
    solutions = [
        Solution(decision_variables={"p1": 304.8}, objectives=o, constraint_violations=[], feasible=True)
        for o in objectives_list
    ]
    return ParetoFront(solutions=solutions, algorithm_used="NSGA-II", params_used={})


def _submit(comparisons, reasoning="some reasoning"):
    tool_call = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name="submit_preferences", arguments=json.dumps({"comparisons": comparisons})),
    )
    return SimpleNamespace(reasoning_content=reasoning, content="", tool_calls=[tool_call])


def test_single_criterion_skips_elicitation():
    front = _front([{"cost": 100.0}, {"cost": 200.0}])

    # Must not call the LLM or ask the user when there's nothing to weigh.
    with patch.object(preference_agent, "_call_llm", side_effect=AssertionError("LLM should not be called")):
        result = preference_agent.run(front, ask_user=lambda m: "x", on_reasoning=_NO_REASONING)

    assert result is not None
    assert result.criteria == ["cost"]
    assert result.weights == {"cost": 1.0}


def test_resolves_ahp_weights_from_comparisons():
    front = _front([{"cost": 100.0, "pressure": 10.0}, {"cost": 200.0, "pressure": 0.0}])

    submit = _submit([{"a": "cost", "b": "pressure", "intensity": 3}])
    with patch.object(preference_agent, "_call_llm", return_value=submit) as mock_llm:
        result = preference_agent.run(front, ask_user=lambda m: "cost matters more", on_reasoning=_NO_REASONING)

    assert mock_llm.call_count == 1
    assert result is not None
    assert result.criteria == ["cost", "pressure"]
    assert result.weights["cost"] > result.weights["pressure"]


def test_re_elicits_on_inconsistent_comparisons():
    front = _front(
        [
            {"cost": 100.0, "pressure": 10.0, "velocity": 0.5},
            {"cost": 200.0, "pressure": 0.0, "velocity": 1.5},
        ]
    )
    inconsistent = _submit(
        [
            {"a": "cost", "b": "pressure", "intensity": 5},
            {"a": "pressure", "b": "velocity", "intensity": 5},
            {"a": "velocity", "b": "cost", "intensity": 5},  # cycle -> CR > 0.1
        ]
    )
    consistent = _submit(
        [
            {"a": "cost", "b": "pressure", "intensity": 3},
            {"a": "pressure", "b": "velocity", "intensity": 3},
            {"a": "cost", "b": "velocity", "intensity": 9},
        ]
    )
    with patch.object(preference_agent, "_call_llm", side_effect=[inconsistent, consistent]) as mock_llm:
        result = preference_agent.run(front, ask_user=lambda m: "balance them", on_reasoning=_NO_REASONING)

    assert mock_llm.call_count == 2  # first rejected, second accepted
    assert result is not None
    assert result.weights["cost"] > result.weights["velocity"]


def test_empty_comparisons_means_equal_weights():
    front = _front([{"cost": 100.0, "pressure": 10.0}, {"cost": 200.0, "pressure": 0.0}])

    with patch.object(preference_agent, "_call_llm", return_value=_submit([])):
        result = preference_agent.run(front, ask_user=lambda m: "no preference", on_reasoning=_NO_REASONING)

    assert result is None  # None -> Decision Agent uses equal weights
