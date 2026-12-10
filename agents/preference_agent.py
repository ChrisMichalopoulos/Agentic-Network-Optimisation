"""Preference Agent: elicit the user's criteria preferences AFTER optimisation.

Runs once the Optimisation Agent has produced a Pareto front, just before the
Decision Agent selects. This is *a posteriori* preference articulation: the user
is shown the achievable trade-offs (per-objective ranges across the front) and
then expresses their relative priorities, so the judgments are grounded in what
is actually achievable - not guessed up front.

Mechanism mirrors the Translation Agent: DeepSeek R1, native function tools,
visible reasoning. The model infers Saaty-scale pairwise judgments over the
criteria (the objectives: cost + each soft parameter) from the conversation and
calls `submit_preferences(comparisons)`. `optimisation/ahp.py` turns those into
criteria weights with a consistency ratio; if the judgments are inconsistent
(CR > 0.10) the error is fed back and the model revises. The result is a
PreferenceModel the Decision Agent's TOPSIS uses.

If there is a single criterion (cost only), there is nothing to weigh, so the
user is not bothered. If the budget of turns is exhausted without a consistent
submission, it falls back to equal weights (None) rather than blocking the run.
"""

import json
import time
from typing import Callable

from openai import OpenAI

from config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    LLM_MAX_TOKENS,
    MAX_PREFERENCE_TURNS,
    TRANSLATION_LLM_MODEL,
)
from agents import decision_agent
from optimisation.ahp import AHPError, ahp_weights, is_consistent
from schemas.constraint import PairwiseJudgment, PreferenceModel
from schemas.solution import ParetoFront
from utils import usage

SYSTEM_PROMPT = """
You help a water engineer choose how to weight the optimisation criteria, now
that the optimiser has produced a set of candidate solutions (a Pareto front).
The criteria are the objectives: "cost" plus each soft-constraint parameter.

You are given each criterion's achievable range across the front (its min and
max) AND a few suggested anchor solutions - concrete, decision-relevant points
on the front (e.g. the cheapest feasible one, the cheapest that meets every
target, the best-compliance one, and the balanced "knee"). Use these to have a
short, grounded conversation: point at the real options on offer, not just
abstract ranges, then find out how the user wants to prioritise the criteria.

Read the criteria values as SCORES, not physical readings. A criterion ending in
"_deficit" (e.g. "pressure_deficit") is a shortfall penalty over the demand
nodes: a POSITIVE value means some nodes fall short of the target (worse), and a
NEGATIVE value means every node meets the target with surplus headroom to spare
(better). It is NOT a pressure measurement, so a negative value is good, not a
vacuum. All criteria are minimize-form: lower is better.

From how the user talks about priorities, infer their RELATIVE importance and
call submit_preferences with `comparisons`: pairwise judgments {{a, b, intensity}}
meaning criterion a is `intensity` times as important as b on the Saaty scale
(1 equal, 3 moderate, 5 strong, 7 very strong, 9 extreme; 2/4/6/8 in between).
Provide one comparison for every pair of criteria and keep them consistent (if
cost is 3x pressure and pressure is 2x velocity, cost is about 6x velocity). If
the user genuinely has no preference, submit empty comparisons (equal weights).
If told the judgments are inconsistent, revise them and submit again.

When you are not calling a tool, your plain-text message is shown to the user and
their reply comes back to you.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "submit_preferences",
            "description": "Finalize the user's pairwise importance judgments over the criteria.",
            "parameters": {
                "type": "object",
                "properties": {
                    "comparisons": {
                        "type": "array",
                        "description": "Pairwise Saaty judgments among the criteria. Empty if no preference.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "a": {"type": "string"},
                                "b": {"type": "string"},
                                "intensity": {"type": "number"},
                            },
                            "required": ["a", "b", "intensity"],
                        },
                    }
                },
                "required": ["comparisons"],
            },
        },
    }
]

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    return _client


def _call_llm(messages: list[dict]):
    _t0 = time.perf_counter()
    response = _get_client().chat.completions.create(
        model=TRANSLATION_LLM_MODEL,
        max_tokens=LLM_MAX_TOKENS,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
    )
    usage.record("preference", TRANSLATION_LLM_MODEL, getattr(response, "usage", None), time.perf_counter() - _t0)
    return response.choices[0].message


def _assistant_message(message) -> dict:
    payload: dict = {"role": "assistant", "content": message.content or ""}
    reasoning = getattr(message, "reasoning_content", None)
    if reasoning:
        payload["reasoning_content"] = reasoning
    if message.tool_calls:
        payload["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in message.tool_calls
        ]
    return payload


def _default_ask_user(message: str) -> str:
    return input(f"{message}\n> ")


def _criteria(front: ParetoFront) -> list[str]:
    return list(front.solutions[0].objectives.keys())


_ELICIT_QUESTION = (
    "Would you like to answer a few quick preference questions so the system can "
    "**recommend** an option, or would you rather just pick one yourself? "
    "(yes = answer questions / no = choose directly)"
)


def should_elicit(ask_user: Callable[[str], str] | None) -> bool:
    """Ask whether the user wants the (optional) pairwise preference elicitation.
    Non-interactive callers (ask_user is None) skip it -> equal-weight recommendation."""

    if ask_user is None:
        return False
    reply = ask_user(_ELICIT_QUESTION)
    return (reply or "").strip().lower().startswith("y")


def skipped_model(front: ParetoFront) -> PreferenceModel:
    """A 'handled, no preferences' marker (equal weights). Setting this on the
    constraints stops the preference step from re-asking on later graph iterations,
    while TOPSIS treats the empty weights as equal."""

    return PreferenceModel(criteria=_criteria(front), comparisons=[], weights={}, consistency_ratio=None)


def _objective_ranges(front: ParetoFront, criteria: list[str]) -> dict[str, dict[str, float]]:
    return {
        name: {
            "min": min(s.objectives[name] for s in front.solutions),
            "max": max(s.objectives[name] for s in front.solutions),
        }
        for name in criteria
    }


class _PreferenceError(ValueError):
    """Raised when the judgments can't form consistent AHP weights; fed back to revise."""


def _resolve(criteria: list[str], comparisons: list[dict]) -> PreferenceModel | None:
    if not comparisons:
        return None  # no preference expressed -> equal weights downstream

    try:
        weights, consistency_ratio = ahp_weights(criteria, comparisons)
    except AHPError as exc:
        raise _PreferenceError(str(exc)) from exc

    if not is_consistent(consistency_ratio):
        raise _PreferenceError(
            f"the pairwise comparisons are inconsistent (consistency ratio {consistency_ratio:.2f} > 0.10); "
            f"revise them so they are transitive"
        )

    return PreferenceModel(
        criteria=criteria,
        comparisons=[PairwiseJudgment(**c) for c in comparisons],
        weights=weights,
        consistency_ratio=consistency_ratio,
    )


def run(
    pareto_front: ParetoFront,
    ask_user: Callable[[str], str] | None = None,
    on_reasoning: Callable[[str], None] = print,
) -> PreferenceModel | None:
    """Elicit the user's criteria preferences over the achievable front and
    return an AHP PreferenceModel (or None for equal weights).

    Returns immediately with a trivial model when there is a single criterion.
    Falls back to None (equal weights) if the turn budget is exhausted without a
    consistent submission, rather than blocking the pipeline.
    """

    criteria = _criteria(pareto_front)
    if len(criteria) <= 1:
        weights = {criteria[0]: 1.0} if criteria else {}
        return PreferenceModel(criteria=criteria, weights=weights, consistency_ratio=0.0)

    if ask_user is None:
        ask_user = _default_ask_user

    ranges = _objective_ranges(pareto_front, criteria)
    anchors = [
        {"labels": rec.labels, "objectives": rec.solution.objectives, "why": rec.rationale}
        for rec in decision_agent.suggest(pareto_front)
    ]
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"The optimiser produced {len(pareto_front.solutions)} candidate solutions. "
                f"Criteria and their achievable ranges (minimize-form, lower is better):\n"
                f"{json.dumps(ranges, indent=2)}\n"
                f"Suggested anchor solutions (concrete points on the front):\n"
                f"{json.dumps(anchors, indent=2)}\n"
                "Briefly tell me the trade-offs (referring to these concrete options) and find out "
                "how I want to prioritise these criteria."
            ),
        },
    ]

    for _ in range(MAX_PREFERENCE_TURNS):
        message = _call_llm(messages)

        reasoning = getattr(message, "reasoning_content", None) or ""
        if reasoning:
            on_reasoning(reasoning)

        messages.append(_assistant_message(message))

        if message.tool_calls:
            for tool_call in message.tool_calls:
                if tool_call.function.name != "submit_preferences":
                    messages.append(
                        {"role": "tool", "tool_call_id": tool_call.id, "content": f"Unknown tool '{tool_call.function.name}'."}
                    )
                    continue
                try:
                    args = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                try:
                    return _resolve(criteria, args.get("comparisons", []))
                except _PreferenceError as exc:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": f"{exc}. Call submit_preferences again with revised comparisons.",
                        }
                    )
            continue

        reply = ask_user(message.content or "How would you like to prioritise the criteria?")
        messages.append({"role": "user", "content": reply})

    return None  # budget exhausted -> equal weights
