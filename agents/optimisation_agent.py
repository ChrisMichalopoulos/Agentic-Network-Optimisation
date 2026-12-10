"""Optimisation Agent: ConstraintObject -> ParetoFront.

Runs NSGA-II on the EPyT-backed pipe-sizing problem in chunks of
generations. After each batch, the agent (DeepSeek R1, "deepseek-reasoner")
observes the convergence history and the current Pareto front and decides the
next action by *calling one of three tools*:

- continue_optimisation(n_generations): run more generations on the current
  evolving population.
- restart_optimisation(pop_size):        discard the population and start a
  fresh NSGA-II run with a different population size.
- terminate():                           stop now; return the current front.

These are real OpenAI-style function tools (the `tools=` API): the model
returns a structured `tool_calls` entry, which the agent dispatches to the
deterministic pymoo/EPyT functions (`run_generations`, `build_nsga2`,
`front_from_algorithm`). The *math* stays deterministic; the *control flow*
(which tool, with what arguments, in what order) is the agent's decision.

This is a bounded ReAct loop (config.OPTIMISATION_REACT_MAX_ITERATIONS
decision points, config.OPTIMISATION_MAX_TOTAL_GENERATIONS total generations
across all chunks/restarts). The full thought/action/observation trace -
including the raw tool call and the model's visible reasoning - is kept on
self.react_log. If the LLM call fails or returns no/invalid tool call, the
agent defaults to "terminate" rather than looping forever.

deepseek-reasoner note: the conversation is kept multi-turn so the model
remembers its earlier decisions. For any assistant turn that contains a tool
call, that turn's `reasoning_content` must be echoed back in the message
history on subsequent turns, or the API rejects the request. `_assistant_message`
preserves it explicitly. `deepseek-reasoner` also does not accept
temperature/top_p, so those are never set.
"""

import json
import time
from typing import Callable

from openai import OpenAI
from pymoo.termination import get_termination

from config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEFAULT_POP_SIZE,
    MAX_PARETO_SOLUTIONS,
    OPTIMISATION_GEN_CHUNK,
    OPTIMISATION_HV_PLATEAU_TOL,
    OPTIMISATION_LLM_MODEL,
    OPTIMISATION_MAX_TOKENS,
    OPTIMISATION_MAX_TOTAL_GENERATIONS,
    OPTIMISATION_MAX_INFEASIBLE_RESTARTS,
    OPTIMISATION_PLATEAU_BATCHES,
    OPTIMISATION_REACT_MAX_ITERATIONS,
    POP_SIZE_BOUNDS,
)
from optimisation.algorithms import (
    PipeSizingProblem,
    build_algorithm,
    front_from_algorithm,
    run_generations,
    seeded_sampling,
)
from optimisation.pareto import cap_front
from optimisation.sizing import recommend_parameters
from schemas.constraint import ConstraintObject
from schemas.solution import ParetoFront, Solution
from utils import usage

SYSTEM_PROMPT = """
You are an optimization expert overseeing an NSGA-II run on a water network
pipe-diameter sizing problem. After each batch of generations, you are shown
the convergence history (the best value of each objective for every
generation in this batch) and a summary of the current Pareto front.

First, assess whether the current results look VALID:
- Are the objective values sane (not the 1e6 sentinel used for failed
  hydraulic simulations)?
- Does the front contain at least one feasible solution (n_feasible > 0)?
- Is the run actually still improving, or has it stalled/plateaued?

How to read the convergence signal (this is important):
- For MULTI-objective runs the two extreme corner solutions (cheapest, and
  best-pressure) are SEEDED into the population, so the per-objective best
  values and the front's min/max ranges are pinned from generation 1 and will
  look flat. Do NOT interpret that as convergence. Judge progress by the
  HYPERVOLUME trend (front quality): keep going while it is still rising
  meaningfully; it has converged once the hypervolume has plateaued (and there
  are feasible solutions). A rising non-dominated count also signals progress.
- For SINGLE-objective runs there is no hypervolume; judge convergence by
  whether the single best objective value is still improving or has plateaued.

IMPORTANT - what is and is not yours to decide:
You control only the SEARCH (how long to run, how big a population). You cannot
change the constraints. If the requested pressure or velocity simply cannot be
achieved on this network, no population size will ever find a feasible solution,
and growing the population only spends the budget. Deciding whether the
constraints themselves should be loosened belongs to the orchestrator that called
you, and the way to hand the problem back is to TERMINATE. Terminating with an
infeasible front is a correct, useful outcome - it reports "this is the best
achievable; the requirement may be out of reach" - not a failure on your part.

Then decide the next action by calling exactly one tool:
- continue_optimisation(n_generations): run another batch on the same evolving
  population. Prefer this if the best objective values are still improving
  meaningfully. Choose n_generations within the remaining budget.
- terminate(): stop now and return the current Pareto front. Prefer this when
  progress has stalled - WHETHER OR NOT the front contains feasible solutions.
  If it has stalled with no feasible solution and you have already restarted
  once, terminate: the problem is likely over-constrained, and only the
  orchestrator can relax it.
- restart_optimisation(pop_size): discard the current population and start a
  fresh run with a different population size. Use this only for a failure of
  the SEARCH - objective values stuck at the 1e6 sentinel, or a population that
  is obviously degenerate - and only when you have not already restarted. An
  absence of feasible solutions on its own is NOT a reason to restart: it may
  simply mean the requirement is unsatisfiable, which a bigger population cannot
  fix. pop_size must be a positive integer different from the current population
  size.

Always explain your validity assessment in your reasoning before calling a
tool. Do not exceed the stated remaining generation budget.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "continue_optimisation",
            "description": "Run another batch of NSGA-II generations on the current evolving population.",
            "parameters": {
                "type": "object",
                "properties": {
                    "n_generations": {
                        "type": "integer",
                        "description": "Number of additional generations to run (within the remaining budget).",
                    }
                },
                "required": ["n_generations"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "restart_optimisation",
            "description": "Discard the current population and start a fresh NSGA-II run with a new population size.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pop_size": {
                        "type": "integer",
                        "description": "New population size; a positive integer different from the current one.",
                    }
                },
                "required": ["pop_size"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "terminate",
            "description": "Stop optimisation now; the current Pareto front is the final answer.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

# Maps tool names to the short action labels recorded in react_log.
_TOOL_TO_ACTION = {
    "continue_optimisation": "continue",
    "restart_optimisation": "restart",
    "terminate": "terminate",
}

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    return _client


def _front_summary(solutions, objective_order: list[str]) -> dict:
    feasible_count = sum(1 for s in solutions if s.feasible)
    ranges = {
        name: {
            "min": min(s.objectives[name] for s in solutions),
            "max": max(s.objectives[name] for s in solutions),
        }
        for name in objective_order
    }
    return {"n_solutions": len(solutions), "n_feasible": feasible_count, "objective_ranges": ranges}


def _call_llm(messages: list[dict]):
    """Send the conversation to DeepSeek R1 with the action tools attached and
    return the raw assistant message (which carries `reasoning_content`,
    `content`, and `tool_calls`)."""

    _t0 = time.perf_counter()
    response = _get_client().chat.completions.create(
        model=OPTIMISATION_LLM_MODEL,
        max_tokens=OPTIMISATION_MAX_TOKENS,
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
    )
    usage.record("optimisation", OPTIMISATION_LLM_MODEL, getattr(response, "usage", None), time.perf_counter() - _t0)
    return response.choices[0].message


def _assistant_message(message) -> dict:
    """Serialize an assistant turn for replay in the message history.

    deepseek-reasoner requires `reasoning_content` to be echoed back on any
    turn that contains a tool call, so it is preserved explicitly here.
    """

    payload: dict = {"role": "assistant", "content": message.content or ""}
    reasoning = getattr(message, "reasoning_content", None)
    # deepseek-reasoner requires reasoning_content echoed back ONLY on tool-call
    # turns; on a content-only turn (e.g. a truncated response with no tool call)
    # it must NOT be replayed, or the next request is rejected.
    if reasoning and message.tool_calls:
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


def _hv_trend(history: list[dict]) -> str:
    """A salient hypervolume-convergence summary for multi-objective batches.

    Empty for single-objective runs (no hypervolume is tracked there). For
    multi-objective runs it spells out that the per-objective extremes are pinned
    by the seeded corner solutions, so the agent grounds its decision in the
    hypervolume trend (front quality) instead of the flat-looking extremes."""

    hvs = [h["hypervolume"] for h in history if "hypervolume" in h]
    if not hvs:
        return ""

    counts = [h.get("n_nondominated") for h in history]
    first, last = hvs[0], hvs[-1]
    rel = (last - first) / abs(first) if first else 0.0
    return (
        "\nFront-quality convergence (MULTI-objective - use THIS to decide):\n"
        f"- Hypervolume per generation (higher = better-filled front): {[round(v, 4) for v in hvs]}\n"
        f"- Hypervolume change over this batch: {rel:+.2%} (from {first:.6g} to {last:.6g})\n"
        f"- Non-dominated solution count per generation: {counts}\n"
        "Note: the per-objective best values are PINNED by the two seeded corner solutions, so "
        "they stay flat from generation 1 - do NOT read that as convergence; judge by the "
        "hypervolume trend and the non-dominated count instead."
    )


def _recent_hv_improvement(history: list[dict]) -> float | None:
    """Relative hypervolume gain across the most recent batch (first -> last
    generation of this iteration). None for single-objective runs, which carry no
    hypervolume - use `_recent_improvement` instead of calling this directly."""

    hvs = [h["hypervolume"] for h in history if "hypervolume" in h]
    if len(hvs) < 2:
        return None
    first, last = hvs[0], hvs[-1]
    return (last - first) / abs(first) if first else 0.0


def _recent_best_improvement(history: list[dict], objective_key: str) -> float | None:
    """Relative gain in the best value of `objective_key` across the most recent
    batch. The single-objective counterpart of the hypervolume trend: objectives are
    minimise-form, so an IMPROVEMENT is a decrease, reported as a positive number on
    the same scale as the hypervolume gain."""

    values = [h[objective_key] for h in history if objective_key in h]
    if len(values) < 2:
        return None
    first, last = values[0], values[-1]
    return (first - last) / abs(first) if first else 0.0


def _recent_improvement(history: list[dict], objective_key: str) -> float | None:
    """How much the search improved over the most recent batch, on one scale for
    both run types: the hypervolume trend when there is one (multi-objective), else
    the best-value trend (single-objective). Returning None here would mean 'no
    evidence either way' - never 'still improving' - so a run that simply has no
    hypervolume is not treated as permanently unconverged."""

    hv = _recent_hv_improvement(history)
    return hv if hv is not None else _recent_best_improvement(history, objective_key)


def _observation(
    constraints: ConstraintObject,
    objective_order: list[str],
    history: list[dict],
    front_summary: dict,
    pop_size: int,
    total_gens: int,
    remaining_budget: int,
) -> str:
    return (
        f"Objectives (in order): {objective_order}\n"
        f"Hard constraints: {[c.model_dump() for c in constraints.hard]}\n"
        f"Current population size: {pop_size}\n"
        f"Generations run so far: {total_gens}\n"
        f"Remaining generation budget: {remaining_budget}\n"
        f"Convergence history for this batch (best value per generation): {history}\n"
        f"Current Pareto front summary: {front_summary}"
        f"{_hv_trend(history)}"
    )


def _terminate_decision(thought: str, reasoning: str = "") -> dict:
    return {"action": "terminate", "n_generations": None, "pop_size": None, "thought": thought, "reasoning": reasoning, "tool_call": None}


def _decide(
    messages: list[dict],
    constraints: ConstraintObject,
    objective_order: list[str],
    history: list[dict],
    front_summary: dict,
    pop_size: int,
    total_gens: int,
    remaining_budget: int,
    on_reasoning: Callable[[str], None],
) -> dict:
    """Append the latest observation to `messages`, ask the model to call a
    tool, and return the chosen action. Mutates `messages` to keep the
    conversation valid (observation -> assistant tool call -> tool result).
    Defaults to "terminate" on any error or missing/invalid tool call.
    """

    messages.append(
        {
            "role": "user",
            "content": _observation(
                constraints, objective_order, history, front_summary, pop_size, total_gens, remaining_budget
            ),
        }
    )

    try:
        message = _call_llm(messages)
    except Exception as exc:
        return _terminate_decision(f"decision failed ({exc}); defaulting to terminate")

    reasoning = getattr(message, "reasoning_content", None) or ""
    if reasoning:
        on_reasoning(reasoning)

    messages.append(_assistant_message(message))

    if not message.tool_calls:
        # No tool call usually means the reasoning was truncated (max_tokens) before
        # the call was emitted - NOT an intent to stop (the model signals stop via the
        # terminate TOOL). Defaulting to terminate here silently ends an expensive run
        # after one batch; default to CONTINUE instead. The loop stays bounded by
        # max_iterations / max_total_gens, so this can't run away.
        n_generations = max(1, min(OPTIMISATION_GEN_CHUNK, remaining_budget))
        return {
            "action": "continue", "n_generations": n_generations, "pop_size": None,
            "thought": "no tool call returned (likely truncated reasoning); continuing rather than terminating",
            "reasoning": reasoning, "tool_call": None,
        }

    tool_call = message.tool_calls[0]
    name = tool_call.function.name
    try:
        args = json.loads(tool_call.function.arguments or "{}")
    except json.JSONDecodeError:
        args = {}

    # The model's tool call must be answered with a tool message before the
    # next assistant turn; the substantive result is the next observation.
    messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": "acknowledged"})

    raw_call = {"name": name, "args": args}
    thought = (message.content or "").strip()

    if name == "terminate":
        return {"action": "terminate", "n_generations": None, "pop_size": None, "thought": thought, "reasoning": reasoning, "tool_call": raw_call}

    if name == "continue_optimisation":
        requested = args.get("n_generations", OPTIMISATION_GEN_CHUNK)
        try:
            requested = int(requested)
        except (TypeError, ValueError):
            requested = OPTIMISATION_GEN_CHUNK
        n_generations = max(1, min(requested, remaining_budget))
        return {"action": "continue", "n_generations": n_generations, "pop_size": None, "thought": thought, "reasoning": reasoning, "tool_call": raw_call}

    if name == "restart_optimisation":
        try:
            new_pop_size = int(args.get("pop_size"))
        except (TypeError, ValueError):
            return _terminate_decision("restart with invalid pop_size; defaulting to terminate", reasoning)
        if new_pop_size <= 0 or new_pop_size == pop_size:
            return _terminate_decision("restart pop_size must be positive and different; defaulting to terminate", reasoning)
        return {"action": "restart", "n_generations": None, "pop_size": new_pop_size, "thought": thought, "reasoning": reasoning, "tool_call": raw_call}

    return _terminate_decision(f"unknown tool '{name}'; defaulting to terminate", reasoning)


def _n_evaluated(algorithm) -> int:
    """Hydraulic evaluations pymoo has run for this algorithm (0 if it doesn't track them)."""

    return int(getattr(getattr(algorithm, "evaluator", None), "n_eval", 0) or 0)


class OptimisationAgent:
    """Stateful so the Main Agent's adjust_params() retry hook has somewhere
    to apply changes between iterations."""

    def __init__(
        self,
        pop_size: int | None = None,
        gen_chunk: int | None = None,
        max_iterations: int = OPTIMISATION_REACT_MAX_ITERATIONS,
        max_total_gens: int | None = None,
    ):
        # When none of the sizing params are given, size them from the problem
        # on first run (config heuristic). Passing any of them opts out, so the
        # tests' tiny explicit values are respected exactly.
        self._auto_size = pop_size is None and gen_chunk is None and max_total_gens is None
        # True once the budget has actually been sized from the problem; the
        # deterministic terminate guard applies only to such real runs (never to the
        # tests' tiny explicit params).
        self._sized_from_problem = False
        # Consecutive batches whose measured improvement was within the plateau
        # tolerance. Gates the terminate guard; reset on a restart, since a fresh
        # population makes earlier plateau evidence irrelevant.
        self._plateau_streak = 0
        # Restarts already spent while the front held NO feasible solution. Gates
        # the restart guard; reset per run.
        self._infeasible_restarts = 0
        self.pop_size = DEFAULT_POP_SIZE if pop_size is None else pop_size
        self.gen_chunk = OPTIMISATION_GEN_CHUNK if gen_chunk is None else gen_chunk
        self.max_total_gens = OPTIMISATION_MAX_TOTAL_GENERATIONS if max_total_gens is None else max_total_gens
        self.max_iterations = max_iterations
        self.algorithm_used = "NSGA-II"
        self.react_log: list[dict] = []

    def _resolve_parameters(self, problem: PipeSizingProblem) -> None:
        """Size pop/generations from the problem the first time we run (only if
        the agent was created without explicit values). Applied once so a later
        adjust_params() is not clobbered on subsequent runs."""

        if not self._auto_size:
            return
        self.pop_size, self.gen_chunk, self.max_total_gens = recommend_parameters(
            problem.n_var, len(problem.objective_order)
        )
        self._auto_size = False
        self._sized_from_problem = True

    def _update_plateau(self, history: list[dict], objective_key: str) -> None:
        """Fold the most recent batch into the plateau streak.

        Called once per iteration regardless of what the agent decides, so by the
        time it asks to stop the evidence is already accumulated. An unmeasurable
        batch (improvement is None - too few generations to compare) leaves the
        streak untouched: that is "no evidence either way", neither a plateau nor
        a reset.
        """

        improvement = _recent_improvement(history, objective_key)
        if improvement is None:
            return
        if improvement > OPTIMISATION_HV_PLATEAU_TOL:
            self._plateau_streak = 0
        else:
            self._plateau_streak += 1

    def _guard_restart(self, decision: dict, solutions: list[Solution]) -> dict:
        """Deterministic backstop on restarting an INFEASIBLE front (problem-sized
        runs only).

        An over-constrained problem has no feasible solution at any population size,
        so an empty feasible set is not evidence that the search was too small.
        Restarting on it therefore cannot help, and each restart discards the
        population and spends more of the generation budget. Observed before this
        guard: restart after restart with a growing population, the whole budget
        consumed on a requirement no design could meet.

        Past OPTIMISATION_MAX_INFEASIBLE_RESTARTS such restarts the decision is
        overridden to terminate, which hands the front back to the orchestrator - the
        only component that can relax a constraint. Restarts taken while the front
        DOES hold feasible solutions are a legitimate search decision and are not
        counted or capped here.
        """

        if decision["action"] != "restart" or not self._sized_from_problem:
            return decision
        if any(s.feasible for s in solutions):
            return decision  # a real search decision, not an infeasibility loop

        self._infeasible_restarts += 1
        if self._infeasible_restarts <= OPTIMISATION_MAX_INFEASIBLE_RESTARTS:
            return decision  # one second chance, in case the population was degenerate

        note = (
            f"restart vetoed: {self._infeasible_restarts - 1} restart(s) already spent with no "
            f"feasible solution, so the problem is likely over-constrained; terminating so the "
            f"orchestrator can reconsider the constraints"
        )
        return {
            **decision,
            "action": "terminate",
            "n_generations": None,
            "pop_size": None,
            "thought": (decision["thought"] + " | " if decision["thought"] else "") + note,
        }

    def _guard_terminate(self, decision: dict, total_gens: int) -> dict:
        """Deterministic backstop on a DELIBERATE early terminate (problem-sized runs
        only). Honour it once the search has plateaued for OPTIMISATION_PLATEAU_BATCHES
        consecutive batches; otherwise override it to a continue (the loop stays
        bounded by max_iterations / max_total_gens).

        One flat batch is weak evidence - a GA can stall and then improve - so a stop
        is believed only when the plateau persists. See the config note for why this
        replaced a minimum-generation floor.

        Fallback terminates (errors / truncated no-tool-call, where tool_call is None)
        and the tests' explicit-param runs are never overridden."""

        if decision["action"] != "terminate" or decision["tool_call"] is None or not self._sized_from_problem:
            return decision
        if total_gens >= self.max_total_gens:
            return decision  # nothing left to run
        if self._plateau_streak >= OPTIMISATION_PLATEAU_BATCHES:
            return decision  # plateau confirmed across enough batches -> honour it

        note = (
            f"terminate vetoed: plateau not confirmed "
            f"({self._plateau_streak}/{OPTIMISATION_PLATEAU_BATCHES} consecutive flat batches); continuing"
        )
        return {
            **decision,
            "action": "continue",
            "n_generations": max(1, min(self.gen_chunk, self.max_total_gens - total_gens)),
            "pop_size": None,
            "thought": (decision["thought"] + " | " if decision["thought"] else "") + note,
        }

    @property
    def algorithm(self) -> str:
        return self.algorithm_used

    @property
    def params(self) -> dict:
        return {
            "pop_size": self.pop_size,
            "gen_chunk": self.gen_chunk,
            "max_iterations": self.max_iterations,
            "max_total_gens": self.max_total_gens,
        }

    def adjust_params(self) -> None:
        """Widen the search before retrying after a robustness failure.

        Both growths are CAPPED by the ceilings the config already declares. They
        were previously uncapped: once the budget is sized from the problem, the
        config limits were bypassed and each retry compounded on the last, so a
        5-iteration run climbed 204 -> 306 -> 459 -> 688 -> 1032 generations (and
        pop 136 -> 280) - about 617,000 simulations for one Hanoi case, which is
        why a run that cannot satisfy the robustness gate got more expensive every
        lap instead of merely failing.
        """

        self.pop_size = min(int(self.pop_size * 1.2), POP_SIZE_BOUNDS[1])
        self.max_total_gens = min(int(self.max_total_gens * 1.5), OPTIMISATION_MAX_TOTAL_GENERATIONS)

    def run(
        self,
        constraints: ConstraintObject,
        on_reasoning: Callable[[str], None] = print,
        on_front: Callable[[ParetoFront], None] | None = None,
    ) -> ParetoFront:
        """`on_front`, if given, is called once with the final ParetoFront (used
        to render the terminal Pareto plot); it never runs in tests."""

        self.react_log = []
        self._plateau_streak = 0
        self._infeasible_restarts = 0
        # Hydraulic evaluations used, summed over every population (restarts
        # included) - the search budget the agent actually spent. Read by the
        # evaluation suite; does not affect the search.
        self.n_evaluations = 0

        problem = PipeSizingProblem(constraints)
        self._resolve_parameters(problem)
        n_obj = len(problem.objective_order)
        pop_size = self.pop_size
        algorithm, self.algorithm_used = build_algorithm(n_obj, pop_size, seeded_sampling(problem, pop_size))
        algorithm.setup(problem, termination=get_termination("n_gen", self.max_total_gens), seed=1, verbose=False)

        messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]

        # Run an initial batch so the agent has something to assess.
        chunk = min(self.gen_chunk, self.max_total_gens)
        hv_nadir = None
        history, hv_nadir = run_generations(
            algorithm, problem, chunk, description=f"Initial batch (pop={pop_size})", hv_nadir=hv_nadir
        )
        total_gens = chunk
        solutions = front_from_algorithm(algorithm, problem, constraints)

        for i in range(self.max_iterations):
            if total_gens >= self.max_total_gens:
                self.react_log.append(
                    {
                        "iteration": i,
                        "pop_size": pop_size,
                        "total_gens": total_gens,
                        "history": history,
                        "reasoning": "",
                        "thought": "generation budget exhausted",
                        "action": "terminate",
                        "tool_call": None,
                    }
                )
                break

            # Fold the batch just completed into the plateau streak BEFORE asking the
            # model, so the evidence is already accumulated when it asks to stop.
            self._update_plateau(history, problem.objective_order[0])

            front_summary = _front_summary(solutions, problem.objective_order)
            decision = _decide(
                messages,
                constraints,
                problem.objective_order,
                history,
                front_summary,
                pop_size,
                total_gens,
                self.max_total_gens - total_gens,
                on_reasoning,
            )
            decision = self._guard_terminate(decision, total_gens)
            decision = self._guard_restart(decision, solutions)
            self.react_log.append(
                {
                    "iteration": i,
                    "pop_size": pop_size,
                    "total_gens": total_gens,
                    "history": history,
                    "reasoning": decision["reasoning"],
                    "thought": decision["thought"],
                    "action": decision["action"],
                    "tool_call": decision["tool_call"],
                }
            )

            if decision["action"] == "terminate":
                break

            if decision["action"] == "restart":
                # Fresh population: earlier plateau evidence no longer applies.
                self._plateau_streak = 0
                self.n_evaluations += _n_evaluated(algorithm)  # the discarded population's spend
                pop_size = decision["pop_size"]
                algorithm, self.algorithm_used = build_algorithm(n_obj, pop_size, seeded_sampling(problem, pop_size))
                algorithm.setup(
                    problem,
                    termination=get_termination("n_gen", self.max_total_gens - total_gens),
                    seed=1,
                    verbose=False,
                )
                chunk = min(self.gen_chunk, self.max_total_gens - total_gens)
            else:  # continue
                chunk = min(decision["n_generations"], self.max_total_gens - total_gens)

            history, hv_nadir = run_generations(
                algorithm, problem, chunk, description=f"Iteration {i + 1} (pop={pop_size})", hv_nadir=hv_nadir
            )
            total_gens += chunk
            solutions = front_from_algorithm(algorithm, problem, constraints)

        self.n_evaluations += _n_evaluated(algorithm)

        front = ParetoFront(
            solutions=solutions,
            algorithm_used=self.algorithm_used,
            params_used={"pop_size": pop_size, "total_generations": total_gens},
        )
        front = cap_front(front, MAX_PARETO_SOLUTIONS, problem.objective_order)

        if on_front is not None:
            on_front(front)

        return front
