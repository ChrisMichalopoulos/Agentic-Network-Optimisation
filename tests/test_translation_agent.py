"""Tests for the conversational, tool-calling Translation Agent.

The DeepSeek call (translation_agent._call_llm) is mocked to return fake
assistant messages - either a tool call (list_options / submit_constraints) or
plain text (a question/answer to the user) - so these tests run offline.
on_reasoning is a no-op; ask_user is mocked where the agent talks to the user.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agents import translation_agent
from schemas.constraint import ConstraintObject

_NO_REASONING = lambda *_args, **_kwargs: None  # noqa: E731

_HARD = [{"parameter": "pressure", "operator": ">=", "value": 20.0, "unit": "m", "node_or_pipe": None}]
_SOFT = [{"parameter": "cost", "target": 0.0, "unit": "EURO", "node_or_pipe": None}]
_BAD_HARD = [{"parameter": "not_a_real_parameter", "operator": ">=", "value": 1.0, "unit": "m", "node_or_pipe": None}]


def _tool_msg(name: str, args: dict, reasoning: str = "some reasoning"):
    tool_call = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args)),
    )
    return SimpleNamespace(reasoning_content=reasoning, content="", tool_calls=[tool_call])


def _text_msg(content: str, reasoning: str = "some reasoning"):
    return SimpleNamespace(reasoning_content=reasoning, content=content, tool_calls=None)


def _submit_msg(hard=_HARD, soft=_SOFT):
    return _tool_msg("submit_constraints", {"hard": hard, "soft": soft})


def test_run_submits_constraints_directly():
    with patch.object(translation_agent, "_call_llm", return_value=_submit_msg()) as mock_llm:
        result = translation_agent.run(
            "Keep pressure above 20m, minimize energy",
            network_file="benchmarks/hanoi.inp",
            on_reasoning=_NO_REASONING,
        )

    assert mock_llm.call_count == 1
    assert isinstance(result, ConstraintObject)
    assert result.hard[0].parameter == "pressure"
    assert result.soft[0].parameter == "cost"
    assert result.network_file == "benchmarks/hanoi.inp"
    assert result.clarifications == []


def test_run_answers_options_question_then_submits():
    """The user asks what's available -> agent calls list_options -> then submits,
    without ever prompting the user."""

    responses = [
        _tool_msg("list_options", {"category": "parameters"}),
        _submit_msg(),
    ]
    with patch.object(translation_agent, "_call_llm", side_effect=responses) as mock_llm, patch.object(
        translation_agent, "_default_ask_user"
    ) as mock_ask:
        result = translation_agent.run("What can I constrain?", on_reasoning=_NO_REASONING)

    assert mock_llm.call_count == 2
    assert mock_ask.call_count == 0  # list_options is answered without asking the user
    assert isinstance(result, ConstraintObject)
    assert result.hard[0].parameter == "pressure"


def test_list_options_returns_exact_catalog_values():
    params = translation_agent.list_options("parameters")
    names = {p["name"] for p in params["parameters"]}
    assert {"pressure", "velocity", "cost"} <= names

    pipes = translation_agent.list_options("pipe_sizes")
    assert pipes["pipe_sizes"] and "diameter_mm" in pipes["pipe_sizes"][0]

    assert translation_agent.list_options("operators")["operators"] == [">=", "<=", "==", "!="]
    assert "hanoi" in translation_agent.list_options("networks")["networks"]
    assert "error" in translation_agent.list_options("bogus")


def test_run_converses_then_submits_records_clarifications():
    responses = [
        _text_msg("What minimum pressure (in meters) should I guarantee?"),
        _submit_msg(),
    ]
    with patch.object(translation_agent, "_call_llm", side_effect=responses):
        result = translation_agent.run(
            "Keep pressure reasonable, minimize energy",
            ask_user=lambda message: "20 m everywhere",
            on_reasoning=_NO_REASONING,
        )

    assert isinstance(result, ConstraintObject)
    assert result.clarifications == [
        {"question": "What minimum pressure (in meters) should I guarantee?", "answer": "20 m everywhere"}
    ]


def test_run_retries_after_invalid_submit_then_succeeds():
    responses = [
        _submit_msg(hard=_BAD_HARD),  # unknown parameter -> validation error fed back
        _submit_msg(),
    ]
    with patch.object(translation_agent, "_call_llm", side_effect=responses) as mock_llm:
        result = translation_agent.run("Some constraint", on_reasoning=_NO_REASONING)

    assert mock_llm.call_count == 2
    assert result.hard[0].parameter == "pressure"


def test_run_diagnoses_symptom_then_proposes_and_submits():
    """User describes a symptom -> agent calls diagnose_network (grounded), then
    proposes a target the user accepts -> submits. The diagnosis is dispatched to
    the deterministic tool (mocked here)."""

    responses = [
        _tool_msg("diagnose_network", {}),  # agent grounds the complaint
        _text_msg("The north-east branch is lowest (worst node 31 at 12 m). Suggest a 25 m floor there; OK?"),
        _submit_msg(soft=[{"parameter": "pressure", "target": 25.0, "unit": "m", "node_or_pipe": None}]),
    ]
    fake_diag = {"worst_node": {"id": "31", "pressure": 12.0}, "low_pressure_regions": [{"region": "north-east"}]}

    with (
        patch.object(translation_agent, "_call_llm", side_effect=responses),
        patch("simulator.diagnostics.baseline_pressure_diagnosis", return_value=fake_diag) as mock_diag,
    ):
        result = translation_agent.run(
            "Customers in the north complain about weak pressure",
            network_file="benchmarks/hanoi.inp",
            ask_user=lambda message: "yes, go with 25 m",
            on_reasoning=_NO_REASONING,
        )

    assert mock_diag.call_count == 1
    assert isinstance(result, ConstraintObject)
    assert result.soft[0].parameter == "pressure" and result.soft[0].target == 25.0


def test_diagnose_network_unknown_network_is_reported():
    out = translation_agent._run_diagnosis({"network": "does_not_exist"}, "benchmarks/hanoi.inp")
    assert "unknown network" in out


def test_run_raises_if_never_submits():
    from config import MAX_TRANSLATION_TURNS

    with patch.object(translation_agent, "_call_llm", return_value=_text_msg("Tell me more?")) as mock_llm:
        with pytest.raises(ValueError):
            translation_agent.run(
                "vague request", ask_user=lambda message: "still vague", on_reasoning=_NO_REASONING
            )

    assert mock_llm.call_count == MAX_TRANSLATION_TURNS
