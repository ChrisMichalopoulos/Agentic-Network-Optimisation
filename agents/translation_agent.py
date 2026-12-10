"""Translation Agent: a conversational NL -> ConstraintObject front end.

Calls DeepSeek R1 ("deepseek-reasoner"), which exposes its chain-of-thought via
a separate `reasoning_content` field; the reasoning is surfaced via
`on_reasoning` so the translation is auditable/explainable.

This is a real back-and-forth conversation driven by native function tools:

- `list_options(category)` - the user can ask what is available ("what can I
  constrain?", "what pipe sizes?", "which networks?"). This is a DETERMINISTIC
  tool: it returns the exact options from the registries (parameters, pipe
  sizes, networks, operators), so the numbers are never hallucinated.
- `submit_constraints(hard, soft)` - finalize the structured constraints once
  the user has described what they want.

When the agent isn't calling a tool, its plain-text message is a question or an
answer to the user; it is relayed via `ask_user`, whose return value is the
user's next message. The user drives when to finish (the agent submits once the
requirements are clear); `MAX_TRANSLATION_TURNS` is only a runaway-cost safety
net. A `submit` whose constraints fail Pydantic validation is fed back as an
error so the model can correct it. Every user-facing exchange is stored on
`ConstraintObject.clarifications` for audit.
"""

import json
import time
from typing import Callable

from openai import OpenAI
from pydantic import ValidationError

from utils import usage

from config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    LLM_MAX_TOKENS,
    MAX_TRANSLATION_TURNS,
    NETWORK_FILE,
    TRANSLATION_LLM_MODEL,
)
from networks import NETWORKS
from optimisation.parameters import PARAMETER_REGISTRY
from schemas.constraint import ConstraintObject

_PARAMETER_LIST = "\n".join(
    f"- {spec.name} ({spec.unit}, per-{spec.scope}): {spec.description}"
    for spec in PARAMETER_REGISTRY.values()
)

SYSTEM_PROMPT = f"""
You are a friendly water-network optimization assistant. Your job is to help the
user describe what they want and then turn it into structured hard constraints
(must be satisfied) and soft constraints (optimization objectives with weights).

You can hold a normal conversation. The user may ask what options are available
(what parameters they can constrain, what pipe sizes exist, which networks, what
operators) - when they do, call the list_options tool and use its result to
answer. ALWAYS use list_options for exact values; never guess parameter names,
pipe sizes, or network names.

Available parameters (you may also list these via list_options "parameters"):
{_PARAMETER_LIST}

How to behave:
- If the user asks a question, answer it (calling list_options when you need
  exact data), then reply in plain text and wait for their next message.
- If the request is ambiguous or contradictory, ask a short clarifying question
  in plain text.
- When you understand what the user wants, call submit_constraints with the
  hard/soft lists. Use exactly the available parameter names. Hard-constraint
  operators: >=, <=, ==, !=. "node_or_pipe" is the exact ID of a specific
  node/pipe, or null for network-wide constraints (assume null unless the user
  names a specific ID).
- If the user names a network to optimize, set "network" in submit_constraints
  to that exact name (get valid names from list_options "networks"). If they
  never specify one, omit "network" to use the default. If it's unclear which
  network they mean, ask before submitting.

Some users won't give numbers - they describe a PROBLEM or SYMPTOM instead
("the north part has low pressure", "customers complain about weak flow"). When
that happens, act as an advisor:
- Call diagnose_network to see the network's CURRENT pressures. It reports, from a
  real simulation, the lowest-pressure area(s), the worst node and how low it is,
  and how that compares to the rest of the network. NEVER guess which area is
  affected or how bad it is - always ground it in diagnose_network.
- Tell the user plainly what you found: which region is lowest and how low (worst
  node + pressure) versus the rest. If what they described does NOT match the data
  (e.g. that area is actually fine), say so honestly rather than inventing a problem.
- Then PROPOSE one concrete, sensible way to address it - a suggested minimum
  pressure target for the affected area and minimizing cost (achieved by resizing
  the pipes that feed it) - and clearly flag it as a suggestion. Let the user
  confirm or change the target/objective; they make the final decision.
- Once they agree, call submit_constraints to capture it (e.g. a soft "pressure"
  objective at their target; cost is always optimised). Cost need not be listed.
The only action the optimiser can take is pipe resizing; you may mention other
measures (pumps, valves, tanks) as ideas, but frame the run as pipe sizing.

Do not worry about the relative importance of the objectives - that is elicited
later, after the optimiser has produced the candidate solutions. Just capture the
constraints and objectives here.

Do not submit until the user has actually described constraints or objectives (or
agreed to a proposal you made from a diagnosis).
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_options",
            "description": "Return the exact options available to the user for a given category.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["parameters", "pipe_sizes", "networks", "operators"],
                        "description": "Which catalog of options to list.",
                    }
                },
                "required": ["category"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "diagnose_network",
            "description": "Run the network as-is and report where pressure is currently lowest and how "
            "low it is, grounded in a real simulation. Use this when the user describes a PROBLEM or "
            "SYMPTOM (e.g. 'the north has low pressure', 'customers complain about weak flow') instead of "
            "giving explicit numbers, so you can locate and quantify the issue before proposing a fix.",
            "parameters": {
                "type": "object",
                "properties": {
                    "network": {
                        "type": "string",
                        "description": "Network name from list_options 'networks'. Omit to use the current/default network.",
                    },
                    "threshold": {
                        "type": "number",
                        "description": "Optional adequacy pressure in metres. If given, reports how many nodes "
                        "fall below it; if omitted, reports the lowest-pressure areas relative to the rest.",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_constraints",
            "description": "Finalize the structured hard and soft constraints.",
            "parameters": {
                "type": "object",
                "properties": {
                    "hard": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "parameter": {"type": "string"},
                                "operator": {"type": "string", "enum": [">=", "<=", "==", "!="]},
                                "value": {"type": "number"},
                                "unit": {"type": "string"},
                                "node_or_pipe": {"type": ["string", "null"]},
                            },
                            "required": ["parameter", "operator", "value", "unit"],
                        },
                    },
                    "soft": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "parameter": {"type": "string"},
                                "target": {"type": "number"},
                                "unit": {"type": "string"},
                                "node_or_pipe": {"type": ["string", "null"]},
                            },
                            "required": ["parameter", "target", "unit"],
                        },
                    },
                    "network": {
                        "type": "string",
                        "description": "The network to optimize, exactly one of the names from "
                        "list_options 'networks'. Omit to use the default network.",
                    },
                },
                "required": ["hard", "soft"],
            },
        },
    },
]

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    return _client


def list_options(category: str) -> dict:
    """Deterministic catalog lookup for the conversational agent. Pulls exact
    values from the registries so the agent never invents parameter names,
    pipe sizes, or network names."""

    if category == "parameters":
        return {
            "parameters": [
                {
                    "name": spec.name,
                    "unit": spec.unit,
                    "scope": spec.scope,
                    "direction": spec.direction,
                    "description": spec.description,
                }
                for spec in PARAMETER_REGISTRY.values()
            ]
        }

    if category == "pipe_sizes":
        from optimisation.objectives import PIPE_DIAMETERS_MM, _cost_per_metre

        return {
            "pipe_sizes": [
                {"diameter_mm": d, "cost_per_metre_usd": round(_cost_per_metre(d), 2)} for d in PIPE_DIAMETERS_MM
            ]
        }

    if category == "networks":
        from networks import NETWORKS

        return {"networks": sorted(NETWORKS.keys())}

    if category == "operators":
        return {"operators": [">=", "<=", "==", "!="]}

    return {
        "error": f"unknown category '{category}'",
        "available_categories": ["parameters", "pipe_sizes", "networks", "operators"],
    }


def _run_diagnosis(args: dict, network_file: str) -> str:
    """Dispatch the diagnose_network tool: resolve the network, run the baseline
    pressure diagnosis, and return its JSON (or a grounded error the model can
    act on). Imported lazily so translation doesn't pull in EPyT unless used."""

    chosen = args.get("network")
    if chosen and chosen not in NETWORKS:
        return json.dumps(
            {"error": f"unknown network '{chosen}'. Call list_options('networks') and use an exact name."}
        )
    diagnosis_file = NETWORKS[chosen] if chosen else network_file

    from simulator.diagnostics import baseline_pressure_diagnosis

    return json.dumps(baseline_pressure_diagnosis(diagnosis_file, args.get("threshold")), default=str)


def _call_llm(messages: list[dict]):
    """Send the conversation to DeepSeek R1 with the tools attached and return
    the raw assistant message (carrying reasoning_content / content /
    tool_calls)."""

    _t0 = time.perf_counter()
    response = _get_client().chat.completions.create(
        model=TRANSLATION_LLM_MODEL,
        max_tokens=LLM_MAX_TOKENS,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
    )
    usage.record("translation", TRANSLATION_LLM_MODEL, getattr(response, "usage", None), time.perf_counter() - _t0)
    return response.choices[0].message


def _assistant_message(message) -> dict:
    """Serialize an assistant turn for replay; deepseek-reasoner requires
    reasoning_content to be echoed back on any tool-call turn."""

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


def _build_constraints(args: dict, network_file: str, nl_input: str, clarifications: list[dict]) -> ConstraintObject:
    chosen = args.get("network")
    if chosen:
        if chosen not in NETWORKS:
            raise ValueError(
                f"Unknown network '{chosen}'. Call list_options('networks') and use an exact name."
            )
        network_file = NETWORKS[chosen]

    return ConstraintObject(
        hard=args.get("hard", []),
        soft=args.get("soft", []),
        network_file=network_file,
        raw_nl_input=nl_input,
        clarifications=clarifications,
    )


def run(
    nl_input: str,
    network_file: str = NETWORK_FILE,
    ask_user: Callable[[str], str] | None = None,
    on_reasoning: Callable[[str], None] = print,
) -> ConstraintObject:
    """Hold a conversation with the user and return a validated ConstraintObject.

    The user can ask about available options (answered via the deterministic
    list_options tool) and refine their request over several turns; the agent
    submits when the requirements are clear. `ask_user(message)` shows the
    agent's message and returns the user's reply. The loop is bounded by
    MAX_TRANSLATION_TURNS purely as a cost safety net.
    """

    if ask_user is None:
        ask_user = _default_ask_user

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": nl_input},
    ]
    clarifications: list[dict] = []

    for turn in range(MAX_TRANSLATION_TURNS):
        if turn == MAX_TRANSLATION_TURNS - 1:
            messages.append(
                {
                    "role": "user",
                    "content": "Please finalize now: call submit_constraints with your best-effort hard/soft "
                    "constraints. Do not ask any more questions.",
                }
            )

        message = _call_llm(messages)

        reasoning = getattr(message, "reasoning_content", None) or ""
        if reasoning:
            on_reasoning(reasoning)

        messages.append(_assistant_message(message))

        if message.tool_calls:
            for tool_call in message.tool_calls:
                name = tool_call.function.name
                try:
                    args = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}

                if name == "submit_constraints":
                    try:
                        return _build_constraints(args, network_file, nl_input, clarifications)
                    except (ValidationError, ValueError) as exc:
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": f"Those constraints were invalid: {exc}. Call submit_constraints again with corrected values.",
                            }
                        )
                elif name == "list_options":
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": json.dumps(list_options(args.get("category", ""))),
                        }
                    )
                elif name == "diagnose_network":
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": _run_diagnosis(args, network_file),
                        }
                    )
                else:
                    messages.append(
                        {"role": "tool", "tool_call_id": tool_call.id, "content": f"Unknown tool '{name}'."}
                    )
            continue  # let the model react to the tool results

        # No tool call: a plain-text question / answer to the user.
        user_facing = message.content or "Could you tell me more about your requirements?"
        reply = ask_user(user_facing)
        clarifications.append({"question": user_facing, "answer": reply})
        messages.append({"role": "user", "content": reply})

    raise ValueError(f"Translation Agent did not produce constraints within {MAX_TRANSLATION_TURNS} turns")
