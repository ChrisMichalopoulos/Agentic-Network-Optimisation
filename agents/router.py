"""LLM router for the agentic orchestrator.

Replaces the Main Agent's hardcoded conditional edges -
`if not pareto_front.solutions: relax` and `if robustness < threshold: adjust`
- with a single LLM decision. Given a summary of the current optimisation
state (feasibility of the Pareto front, the selected solution's robustness
score vs. the threshold, outstanding hard-constraint violations, and the
iteration count), the router calls exactly one tool:

- relax_constraints():           the problem looks over-constrained / infeasible;
                                  loosen the binding constraint and re-optimise.
- adjust_params_and_reoptimise(): a feasible-but-not-robust-enough solution was
                                  found; widen the search and try again.
- accept():                       the current solution is good enough; stop.

Like the Optimisation Agent, this uses DeepSeek R1 native function tools and
surfaces the model's visible reasoning via `on_reasoning`. On any API/parsing
error - or once the iteration budget is exhausted - it falls back to the
deterministic rule the fixed orchestrator used, so routing is never unbounded
or undefined.
"""

import json
import time
from typing import Callable

from openai import OpenAI

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, LLM_MAX_TOKENS, ROUTER_LLM_MODEL
from utils import usage

SYSTEM_PROMPT = """
You are the controller of a water-network optimisation pipeline. Each round, an
NSGA-II optimiser proposes a Pareto front, a deterministic decision step (TOPSIS)
selects one solution, and a validation step scores its robustness across many
future demand/failure scenarios.

You decide what happens next by calling exactly one tool:
- relax_constraints(): choose this when the optimiser found NO feasible solution
  (the problem looks over-constrained); the binding hard constraint will be
  loosened slightly and the optimiser re-run.
- adjust_params_and_reoptimise(): choose this when a feasible solution exists but
  its robustness score is below the required threshold; the optimiser's search
  effort (population / generations) will be widened and re-run.
- accept(): choose this when the selected solution is feasible AND its robustness
  score meets or exceeds the threshold - it becomes the final recommendation.

Explain your assessment in your reasoning before calling a tool. Prefer accept
once the robustness threshold is met; do not relax constraints unnecessarily.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "relax_constraints",
            "description": "No feasible solution was found; loosen the binding hard constraint and re-optimise.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "adjust_params_and_reoptimise",
            "description": "A feasible but insufficiently robust solution was found; widen the search and re-optimise.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "accept",
            "description": "The selected solution is feasible and robust enough; accept it as the final answer.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

_TOOL_TO_ROUTE = {
    "relax_constraints": "relax",
    "adjust_params_and_reoptimise": "adjust",
    "accept": "accept",
}

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    return _client


def deterministic_route(summary: dict) -> str:
    """The fixed orchestrator's rule, reused as the router's safe fallback."""

    if summary.get("n_solutions", 0) == 0:
        return "relax"
    if summary.get("robustness_score") is None:
        return "relax"
    if summary["robustness_score"] >= summary["robustness_threshold"]:
        return "accept"
    return "adjust"


def _call_llm(summary: dict):
    """Ask DeepSeek R1 to pick a routing tool given the state summary."""

    _t0 = time.perf_counter()
    response = _get_client().chat.completions.create(
        model=ROUTER_LLM_MODEL,
        max_tokens=LLM_MAX_TOKENS,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Current optimisation state:\n{json.dumps(summary, indent=2)}"},
        ],
        tools=TOOLS,
        tool_choice="auto",
    )
    usage.record("router", ROUTER_LLM_MODEL, getattr(response, "usage", None), time.perf_counter() - _t0)
    return response.choices[0].message


def decide_route(summary: dict, on_reasoning: Callable[[str], None] = print) -> dict:
    """Return {"route", "rationale", "reasoning"} for the next orchestrator step.

    Falls back to `deterministic_route` on any error or missing/unknown tool
    call, so the orchestrator always gets a valid route.
    """

    fallback = deterministic_route(summary)

    try:
        message = _call_llm(summary)
    except Exception as exc:
        return {"route": fallback, "rationale": f"router LLM failed ({exc}); used deterministic fallback", "reasoning": ""}

    reasoning = getattr(message, "reasoning_content", None) or ""
    if reasoning:
        on_reasoning(reasoning)

    if not message.tool_calls:
        return {"route": fallback, "rationale": "router returned no tool call; used deterministic fallback", "reasoning": reasoning}

    name = message.tool_calls[0].function.name
    route = _TOOL_TO_ROUTE.get(name)
    if route is None:
        return {"route": fallback, "rationale": f"router called unknown tool '{name}'; used deterministic fallback", "reasoning": reasoning}

    rationale = (message.content or "").strip() or f"router chose {route}"
    return {"route": route, "rationale": rationale, "reasoning": reasoning}
