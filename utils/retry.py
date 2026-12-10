"""Constraint relaxation for the Main Agent's retry loop.

Two strategies live here:

- `relax_constraints` - the deterministic heuristic: widen *all* hard bounds by
  a fixed 10% (only hard bounds gate feasibility; soft constraints are
  objectives). Used by the fixed orchestrator and as the safe fallback.

- `reasoned_relaxation` - an LLM-driven, *targeted* relaxation. The model is
  shown the specific failing hard constraints, their margins, and the
  violation messages, and calls a `relax_constraint(constraint_id, new_value,
  rationale)` tool to loosen the single binding constraint by an
  engineer-plausible amount. The rationale is returned for the AuditTrail.

Guardrails (enforced in code, not left to the model):
- A hard constraint is never removed - only its numeric bound is loosened.
- The new bound must move in the loosening direction (lower for ">=", higher
  for "<=") and by no more than config.MAX_RELAX_FRACTION of the original.
- Only ">=" / "<=" constraints are reasoned about; anything else, or any LLM /
  validation failure, falls back to the deterministic heuristic.
"""

import json
import math
import time
from typing import Callable

from openai import OpenAI

from config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    LLM_MAX_TOKENS,
    MAX_RELAX_FRACTION,
    RELAX_HEADROOM,
    RELAX_MARGIN_SAFETY,
    RELAX_STEP_FRACTION,
    RELAXATION_LLM_MODEL,
)
from schemas.constraint import ConstraintObject
from utils import usage

HARD_BOUND_WIDEN = 0.10   # widen hard constraint bounds by 10%


def relax_constraints(constraints: ConstraintObject) -> ConstraintObject:
    """Deterministic relaxation: widen every hard constraint bound by 10% in the
    loosening direction. Hard constraints are never removed. (Soft constraints
    are objectives, not feasibility gates, so they are left untouched.)"""

    relaxed = constraints.model_copy(deep=True)

    for hard in relaxed.hard:
        if hard.operator == ">=":
            hard.value *= (1 - HARD_BOUND_WIDEN)
        elif hard.operator == "<=":
            hard.value *= (1 + HARD_BOUND_WIDEN)

    return relaxed


# --- Reasoned relaxation -------------------------------------------------

SYSTEM_PROMPT = """
You are a water-network engineer. An optimisation run could not satisfy all of
the hard constraints. For each hard constraint you are shown its current bound
and, where it could be measured:
- best_achievable: the worst-case value the best design found actually reaches.
  This is what the network can deliver, so a ">=" bound above it (or a "<=" bound
  below it) cannot be met by any design.
- shortfall: how far best_achievable falls short of the bound. 0 means the
  constraint is already satisfied.
- mean_margin: the MEAN deviation across the network. This is the search
  gradient the optimiser uses, NOT the quantity that decides feasibility, and on
  a large network it can be far smaller than the shortfall. Judge by shortfall.

Your job is to pick WHICH constraint to loosen and to justify that choice. You do
NOT choose the new bound: it is computed deterministically as a fixed proportional
step, widened if necessary so the result clears what the network can actually
deliver with room left to degrade. So do not reason about how many metres to give
up - reason about which constraint is the binding one and why loosening it is the
right engineering response.

Call relax_constraint with:
- constraint_id: the id of the constraint to loosen (from the list shown),
- rationale: a one-sentence engineering justification for loosening THAT
  constraint - what is physically limiting, and why this is the right one to give
  on.

Relax only ONE constraint - the binding one.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "relax_constraint",
            "description": (
                "Nominate the single binding hard constraint to loosen. The new bound is "
                "computed deterministically; you choose WHICH constraint and justify it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "constraint_id": {"type": "string", "description": "id of the constraint to loosen"},
                    "rationale": {"type": "string", "description": "one-sentence engineering justification"},
                },
                "required": ["constraint_id", "rationale"],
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


def _call_llm(user_message: str):
    _t0 = time.perf_counter()
    response = _get_client().chat.completions.create(
        model=RELAXATION_LLM_MODEL,
        max_tokens=LLM_MAX_TOKENS,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        tools=TOOLS,
        tool_choice="auto",
    )
    usage.record("relaxation", RELAXATION_LLM_MODEL, getattr(response, "usage", None), time.perf_counter() - _t0)
    return response.choices[0].message


def _constraint_descriptors(
    constraints: ConstraintObject,
    margins: list[float] | None,
    feasible_bounds: list[float | None] | None = None,
) -> list[dict]:
    """What the model is shown about each hard constraint.

    It is given the BEST ACHIEVABLE value and the shortfall against the bound, not
    the raw constraint margin. For a network-wide `pressure >=` bound that margin is
    a MEAN per-node deficit - a good search gradient, but 30x smaller than the
    worst-node shortfall that actually decides feasibility. Shown both, the model
    spent its reasoning reconciling them and then hedged:

        "The margin field says 0.0014396 but the violation message says
         worst 13 = 49.956m, deficit 0.044 m. Which to trust?"

    It was right to ask: only the second is relevant to relaxation, and it is the
    number the deterministic sizing uses. So the descriptor now reports that one.
    """

    descriptors = []
    for i, hard in enumerate(constraints.hard):
        best = feasible_bounds[i] if feasible_bounds and i < len(feasible_bounds) else None
        shortfall = None
        if best is not None:
            shortfall = round(hard.value - best, 4) if hard.operator == ">=" else round(best - hard.value, 4)
            if shortfall < 0:
                shortfall = 0.0
        descriptors.append(
            {
                "constraint_id": str(i),
                "parameter": hard.parameter,
                "operator": hard.operator,
                "value": hard.value,
                "unit": hard.unit,
                "node_or_pipe": hard.node_or_pipe,
                # The worst-case value the best design achieves, and how far that
                # falls short of the bound. Both in the constraint's own units.
                "best_achievable": None if best is None else round(best, 4),
                "shortfall": shortfall,
                # Kept for reference; this is the MEAN deviation used as the search
                # gradient, not the quantity that decides feasibility.
                "mean_margin": margins[i] if margins and i < len(margins) else None,
            }
        )
    return descriptors


def _sufficient_bound(operator: str, old_value: float, feasible_bound: float | None) -> float | None:
    """The new bound a relaxation should target: a RELAX_STEP_FRACTION step down (up,
    for "<="), floored by what the network can actually deliver plus RELAX_HEADROOM.

    `feasible_bound` is the best achievable worst-case value (see
    objectives.feasibility_bound and graph._best_feasibility_bounds). Two separate
    corrections are applied to it, for two different failure modes:

    * RELAX_MARGIN_SAFETY clears the bound itself. A relaxation that stops short of
      `feasible_bound` cannot restore feasibility at all, because the very design
      that prompted it still violates the new bound. Left free, a model told to
      "loosen no more than necessary" produces a decaying sequence converging just
      above the feasible region and never entering it (observed on Hanoi:
      55 -> 52.23 -> 51.27 -> 50.92 -> 50.76).

    * RELAX_HEADROOM then leaves room to DEGRADE. Clearing the bound by a hair admits
      exactly one design, sitting on the new bound with no slack, which then fails
      validation - so the relaxation restores feasibility and achieves nothing
      (observed: 50 -> 49.95, and 55 -> 49.36 giving robustness 0.00). Validation
      scores against `bound - VALIDATION_PRESSURE_MARGIN`, so placing the bound one
      margin inside the achievable limit is the tightest choice a design can both
      satisfy and survive.

    Returns None when the constraint is already satisfied or no bound is available,
    leaving the model's own value to stand.
    """

    proportional = (
        old_value * (1 - RELAX_STEP_FRACTION) if operator == ">="
        else old_value * (1 + RELAX_STEP_FRACTION)
    )
    if feasible_bound is None:
        return proportional  # no measurement to anchor to; the flat step still applies

    gap = old_value - feasible_bound if operator == ">=" else feasible_bound - old_value
    if gap <= 0:
        return proportional  # already satisfied at the old bound; step anyway

    # The floor: clear what the network can actually deliver, plus room to degrade.
    anchored = (
        old_value - (gap * RELAX_MARGIN_SAFETY + RELAX_HEADROOM) if operator == ">="
        else old_value + (gap * RELAX_MARGIN_SAFETY + RELAX_HEADROOM)
    )
    # Whichever loosens more: 10% normally, the anchored value when 10% falls short.
    return min(proportional, anchored) if operator == ">=" else max(proportional, anchored)


def _clamp_to_limit(operator: str, old_value: float, new_value: float) -> float:
    """Hold the bound inside MAX_RELAX_FRACTION. On a problem too infeasible to fix
    within that budget this caps the step rather than rejecting it, so the run
    makes its best legitimate effort and then fails honestly."""

    if operator == ">=":
        return max(new_value, old_value * (1 - MAX_RELAX_FRACTION))
    if operator == "<=":
        return min(new_value, old_value * (1 + MAX_RELAX_FRACTION))
    return new_value


def _is_valid_relaxation(operator: str, old_value: float, new_value: float) -> bool:
    """A relaxation must loosen the bound and stay within MAX_RELAX_FRACTION."""

    if operator == ">=":
        if not (0 < new_value < old_value):
            return False
        return new_value >= old_value * (1 - MAX_RELAX_FRACTION)
    if operator == "<=":
        if new_value <= old_value:
            return False
        return new_value <= old_value * (1 + MAX_RELAX_FRACTION)
    return False


def _fallback(constraints: ConstraintObject, reason: str) -> tuple[ConstraintObject, list[dict]]:
    return relax_constraints(constraints), [
        {"constraint_id": None, "old_value": None, "new_value": None, "rationale": f"deterministic fallback: {reason}"}
    ]


def reasoned_relaxation(
    constraints: ConstraintObject,
    violations: list[str] | None = None,
    margins: list[float] | None = None,
    feasible_bounds: list[float | None] | None = None,
    on_reasoning: Callable[[str], None] = print,
) -> tuple[ConstraintObject, list[dict]]:
    """Loosen the single binding hard constraint via the LLM `relax_constraint`
    tool. Returns (relaxed_constraints, events) where each event is
    {"constraint_id", "old_value", "new_value", "rationale"}.

    Falls back to the deterministic heuristic (with a recorded rationale) when
    there are no hard constraints, the LLM call fails, or the proposed bound
    fails the loosening / magnitude guardrails. Hard constraints are never
    dropped.
    """

    if not constraints.hard:
        return _fallback(constraints, "no hard constraints to target")

    descriptors = _constraint_descriptors(constraints, margins, feasible_bounds)
    user_message = (
        f"Hard constraints:\n{json.dumps(descriptors, indent=2)}\n\n"
        f"Violation messages:\n{json.dumps(violations or [], indent=2)}"
    )

    try:
        message = _call_llm(user_message)
    except Exception as exc:
        return _fallback(constraints, f"relaxation LLM failed ({exc})")

    reasoning = getattr(message, "reasoning_content", None) or ""
    if reasoning:
        on_reasoning(reasoning)

    if not message.tool_calls:
        return _fallback(constraints, "model returned no tool call")

    try:
        args = json.loads(message.tool_calls[0].function.arguments or "{}")
        constraint_id = str(args["constraint_id"])
        rationale = str(args.get("rationale", "")).strip() or "no rationale given"
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return _fallback(constraints, "could not parse relax_constraint arguments")

    try:
        index = int(constraint_id)
        target = constraints.hard[index]
    except (ValueError, IndexError):
        return _fallback(constraints, f"unknown constraint_id '{constraint_id}'")

    # The model picks WHICH constraint to loosen and justifies it; the new bound is
    # computed here, as a RELAX_STEP_FRACTION step floored by what the network can
    # actually deliver (see _sufficient_bound) and capped by MAX_RELAX_FRACTION.
    #
    # The model is deliberately NOT asked for a value. When it was, it spent its
    # reasoning deriving one that was then discarded, and wrote a rationale
    # describing that discarded number - so the audit recorded a justification
    # contradicting the action ("relaxing to ~49.75 m, giving ~0.21 m slack" for a
    # bound that became 44.96 m). Keeps every number in code, as this project does
    # everywhere else.
    feasible_bound = feasible_bounds[index] if feasible_bounds and index < len(feasible_bounds) else None
    new_value = _clamp_to_limit(
        target.operator, target.value, _sufficient_bound(target.operator, target.value, feasible_bound)
    )
    # Rounded where the bound is DECIDED, so the audit, the report and the
    # re-optimisation all carry the same presentable figure. Raw arithmetic gave
    # 44.95682945251465, which reads as careless in a report and in a paper table.
    # Rounded in the LOOSENING direction so rounding can never tighten the bound
    # back into infeasibility.
    new_value = (
        math.floor(new_value * 100) / 100 if target.operator == ">="
        else math.ceil(new_value * 100) / 100
    )

    if not _is_valid_relaxation(target.operator, target.value, new_value):
        return _fallback(
            constraints,
            f"proposed bound {new_value} for constraint {constraint_id} ({target.operator} {target.value}) "
            f"is not a valid loosening within {MAX_RELAX_FRACTION:.0%}",
        )

    relaxed = constraints.model_copy(deep=True)
    old_value = relaxed.hard[index].value
    relaxed.hard[index].value = new_value

    # Guardrail: never drop a hard constraint.
    assert len(relaxed.hard) == len(constraints.hard)

    detail = f"[{target.value:.4g} -> {new_value:.4g} {target.unit}, a {RELAX_STEP_FRACTION:.0%} step"
    if feasible_bound is not None:
        detail += f"; best achievable {target.parameter} {feasible_bound:.4g} {target.unit}"
    rationale = f"{rationale} {detail}]"

    event = {
        "constraint_id": f"{target.parameter}@{target.node_or_pipe or 'network'}",
        "old_value": old_value,
        "new_value": new_value,
        "rationale": rationale,
    }
    return relaxed, [event]
