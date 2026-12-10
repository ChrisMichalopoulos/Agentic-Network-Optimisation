"""Orchestration study (Tier 1): what the router does, measured cheaply enough to repeat.

The end-to-end suite re-runs NSGA-II on every router `adjust`, so one case costs
hours and every run is a single sample. This harness isolates the variable RQ2 is
actually about - the control loop - by fixing everything around it:

  LIVE      : the LLM router (agentic mode) and reasoned relaxation - the decisions
              under study.
  FIXTURED  : the Optimisation Agent, which serves cached deterministic fronts per
              (constraint state, budget level); see orchestration_fixtures.py.
  STUBBED   : translation (the case file states the constraints directly; accuracy
              is measured by eval_translation) and explainability (measured by
              eval_explainability's model x modality matrix). Neither influences
              routing.
  REAL      : validation (EPyT, ~seconds), TOPSIS selection, and the audit trail.

A run therefore costs seconds and a couple of LLM calls, which makes REPEATS
affordable - and repeats are the point: with an LLM in the control loop, a single
sample per case says nothing about how reliably it routes.

    python -m experiments.run_orchestration --build                  # free, deterministic
    python -m experiments.run_orchestration --modes both --repeats 5 # live router

Results: experiments/eval_out/orchestration_suite.json, with each run's full audit
trail under experiments/eval_out/orchestration/.

Scope, to state plainly in the paper: this measures orchestration UNDER A FIXED
OPTIMISER. It is not an end-to-end system measurement - the live end-to-end runs
remain the reality check.
"""

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import main_agent
from config import ROBUSTNESS_THRESHOLD
from experiments.eval_common import OUT, live_notice
from experiments.orchestration_fixtures import FixtureOptimisationAgent
from networks import resolve_network
from schemas.constraint import ConstraintObject, HardConstraint, SoftConstraint

CASES = Path(__file__).parent / "cases" / "orchestration_cases.json"
MATRIX_CASES = Path(__file__).parent / "cases" / "matrix_cases.json"
RUN_DIR = OUT / "orchestration"


def load_cases(only: list[str] | None = None, include_skipped: bool = False,
               path: Path | None = None) -> list[dict]:
    cases = json.loads((path or CASES).read_text(encoding="utf-8"))
    if only:
        return [c for c in cases if c["id"] in only]
    return [c for c in cases if include_skipped or not c.get("skip")]


def build_constraints(case: dict) -> ConstraintObject:
    """A FRESH ConstraintObject per run - the orchestrator mutates it (attaching
    preferences, relaxing bounds), so sharing one would leak state across repeats."""

    return ConstraintObject(
        hard=[HardConstraint(**h) for h in case.get("hard", [])],
        soft=[SoftConstraint(**s) for s in case.get("soft", [])],
        network_file=resolve_network(case["network"]),
        raw_nl_input=case.get("note", f"orchestration case {case['id']}"),
    )


# --------------------------------------------------------------------------- #
# Ground truth for a routing decision
# --------------------------------------------------------------------------- #
def intended_route(row: dict) -> str | None:
    """The route the documented policy calls for, given one iteration's state.

    This is the specification the router is judged against:
      no feasible solution            -> relax   (the problem is over-constrained)
      feasible, robustness < threshold -> adjust
      feasible, robustness >= threshold -> accept

    NB this is deliberately NOT `router.deterministic_route`, which tests
    `n_solutions == 0` rather than `n_feasible == 0`. Because the optimiser falls
    back to the best of the population when nothing is feasible, its front is never
    empty, so that rule never yields `relax` on an infeasible problem. Scoring both
    modes against the intended policy is what makes that gap measurable.
    """

    n_feasible = row.get("n_feasible")
    robustness = row.get("robustness_score")
    if n_feasible is not None and n_feasible == 0:
        return "relax"
    if robustness is None:
        return None  # nothing was validated at this point; no defined expectation
    return "accept" if robustness >= ROBUSTNESS_THRESHOLD else "adjust"


def _scripted_ask(scenario: str):
    """One scripted user for the whole run: the same `ask_user` hook serves the
    Translation Agent's clarifications, the preference opt-in, the AHP pairwise
    questions and the final design choice, so it dispatches on the prompt text.

    Kept deliberately neutral and identical across repeats - the variance we want to
    measure is the system's, not the scripted user's.
    """

    def ask(message: str) -> str:
        low = (message or "").lower()
        if "preference questions" in low:
            # The ONLY thing separating the "unsure" cell from its explicit twin.
            return "yes" if scenario == "unsure" else "no"
        if "which design would you like" in low:
            return ""  # accept the TOPSIS recommendation
        if "how much more important" in low or "compared to" in low or "importance" in low:
            return "cost matters somewhat more than pressure, maybe three to one"
        return "yes, that sounds right - go ahead"

    return ask


def _run_one(case: dict, mode: str, repeat: int, quiet_fixtures: bool) -> dict:
    scenario = case.get("scenario", "explicit")
    # A case either STATES its constraints (deterministic: translation is stubbed,
    # so the run measures orchestration alone) or supplies natural language (the
    # symptom cell: translation runs LIVE, because turning a symptom into a
    # constraint is the thing under test).
    live_translation = "input" in case and not case.get("hard")
    network_file = resolve_network(case["network"])
    constraints = None if live_translation else build_constraints(case)
    nl_input = case["input"] if live_translation else constraints.raw_nl_input

    agent = FixtureOptimisationAgent(
        base_pop=case.get("base_pop", 80), base_gen=case.get("base_gen", 80), quiet=quiet_fixtures
    )
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = RUN_DIR / f"{case['id']}_{mode}_r{repeat}.json"

    def _translate(nl_input, network_file=None, ask_user=None, on_reasoning=None):
        return constraints

    # The scripted user is needed whenever a live agent may talk to us: translation
    # clarifications (symptom) and the AHP elicitation (unsure). Elsewhere None keeps
    # the run deterministic - preference elicitation is skipped and TOPSIS auto-accepted.
    ask_user = _scripted_ask(scenario) if scenario in ("symptom", "unsure") else None

    t0 = time.perf_counter()
    with ExitStack() as stack:
        stack.enter_context(patch("agents.main_agent.OptimisationAgent", side_effect=lambda *a, **k: agent))
        if not live_translation:
            stack.enter_context(patch("agents.translation_agent.run", side_effect=_translate))
        stack.enter_context(patch("agents.explainability_agent.run", side_effect=lambda *a, **k: ""))
        try:
            robust, audit = main_agent.run(
                nl_input,
                network_file=network_file,
                mode=mode,
                ask_user=ask_user,
                on_reasoning=lambda *_a, **_k: None,
                audit_path=str(audit_path),
            )
        except Exception as exc:
            return {"id": case["id"], "mode": mode, "repeat": repeat, "scenario": scenario,
                    "error": f"{type(exc).__name__}: {exc}",
                    "run_time_s": round(time.perf_counter() - t0, 2)}

    trace = audit.iterations_trace
    routes = [row.get("route") for row in trace]

    # Per-decision agreement with the intended policy.
    decisions = []
    n_forced = 0
    for row in trace:
        if row.get("forced"):
            # The budget ran out and accept was imposed; the router never chose.
            # Scoring it would penalise every censored run for a decision no model made.
            n_forced += 1
            continue
        want = intended_route(row)
        if want is None:
            continue
        decisions.append({"iteration": row.get("iteration"), "took": row.get("route"), "intended": want,
                          "agrees": row.get("route") == want})

    tokens_per_iteration, previous = [], 0
    for row in trace:
        cumulative = row.get("cumulative_tokens") or 0
        tokens_per_iteration.append(max(0, cumulative - previous))
        previous = cumulative

    final = robust.solution
    return {
        "id": case["id"],
        "mode": mode,
        "scenario": scenario,
        "network": case["network"],
        "repeat": repeat,
        # Outcome of the run, not just how it got there.
        "final_cost": final.objectives.get("cost"),
        "final_objectives": final.objectives,
        "elicited_weights": (audit.constraint_object.get("preferences") or {}).get("weights"),
        "translated_hard": audit.constraint_object.get("hard"),
        "run_time_s": round(time.perf_counter() - t0, 2),
        "total_iterations": audit.total_iterations,
        "termination_reason": audit.termination.get("reason"),
        "route_sequence": routes,
        "robustness_trajectory": [row.get("robustness_score") for row in trace],
        "tokens_per_iteration": tokens_per_iteration,
        "total_tokens": audit.usage_summary.get("total", {}).get("total_tokens", 0),
        "total_llm_calls": audit.usage_summary.get("total", {}).get("calls", 0),
        "n_relaxations": len(audit.relaxations),
        "budget_levels_served": [s["budget_level"] for s in agent.served],
        "robustness_score": robust.robustness_score,
        "meets_robustness_threshold": robust.robustness_score >= ROBUSTNESS_THRESHOLD,
        "feasible": robust.solution.feasible,
        "decisions": decisions,
        "n_forced_accepts": n_forced,
        "expected_first_route": case.get("expected_first_route"),
        "first_route_correct": (
            None if not case.get("expected_first_route") or not routes
            else routes[0] == case["expected_first_route"]
        ),
    }


def _aggregate(results: list[dict]) -> dict:
    ok = [r for r in results if "error" not in r]
    if not ok:
        return {"n_runs": len(results), "n_failed": len(results), "failed_ids": [r["id"] for r in results]}

    iterations = sorted(r["total_iterations"] for r in ok)
    terminations = Counter(r["termination_reason"] for r in ok)
    routes = Counter(route for r in ok for route in r["route_sequence"] if route)

    all_decisions = [d for r in ok for d in r["decisions"]]
    n_agree = sum(d["agrees"] for d in all_decisions)

    # Where the router and the intended policy part ways, and in which direction.
    disagreements = Counter(
        f"{d['intended']} -> {d['took']}" for d in all_decisions if not d["agrees"]
    )

    first_route = [r["first_route_correct"] for r in ok if r["first_route_correct"] is not None]
    per_iteration_tokens = [t for r in ok for t in r["tokens_per_iteration"]]

    return {
        "n_runs": len(results),
        "n_failed": len(results) - len(ok),
        "failed_ids": [r["id"] for r in results if "error" in r],
        "iterations": {
            "mean": round(sum(iterations) / len(iterations), 2),
            "median": statistics.median(iterations),
            "min": iterations[0],
            "max": iterations[-1],
            "histogram": dict(sorted(Counter(iterations).items())),
            "n_censored_at_max": terminations.get("budget_exhausted", 0),
            "censored_rate": round(terminations.get("budget_exhausted", 0) / len(ok), 3),
        },
        "termination_reasons": dict(terminations),
        "route_counts": dict(routes),
        "policy_agreement": {
            "n_decisions": len(all_decisions),
            "n_agree": n_agree,
            "rate": round(n_agree / len(all_decisions), 3) if all_decisions else None,
            "disagreements": dict(disagreements),
            "n_forced_accepts_excluded": sum(r.get("n_forced_accepts", 0) for r in ok),
        },
        "first_route_accuracy": (
            {"n": len(first_route), "correct": sum(first_route), "rate": round(sum(first_route) / len(first_route), 3)}
            if first_route else None
        ),
        "robustness_pass_rate": round(sum(r["meets_robustness_threshold"] for r in ok) / len(ok), 3),
        "feasible_rate": round(sum(r["feasible"] for r in ok) / len(ok), 3),
        "mean_run_time_s": round(sum(r["run_time_s"] for r in ok) / len(ok), 2),
        "mean_total_tokens": round(sum(r["total_tokens"] for r in ok) / len(ok), 1),
        "mean_tokens_per_iteration": (
            round(sum(per_iteration_tokens) / len(per_iteration_tokens), 1) if per_iteration_tokens else None
        ),
    }


def _stability(results: list[dict]) -> dict:
    """How reproducible each (case, mode) is across repeats. With an LLM in the
    control loop this is a headline result in its own right: identical inputs that
    produce different route sequences quantify the cost of putting a language model
    in charge of control flow."""

    grouped: dict[str, list[dict]] = {}
    for r in results:
        if "error" not in r:
            grouped.setdefault(f"{r['id']} | {r['mode']}", []).append(r)

    out = {}
    for key, runs in grouped.items():
        sequences = Counter(" -> ".join(str(x) for x in r["route_sequence"]) for r in runs)
        iters = [r["total_iterations"] for r in runs]
        out[key] = {
            "n_repeats": len(runs),
            "distinct_route_sequences": len(sequences),
            "modal_sequence": sequences.most_common(1)[0][0] if sequences else None,
            "sequences": dict(sequences),
            "iterations": iters,
            "identical_across_repeats": len(sequences) == 1 and len(set(iters)) == 1,
        }
    return out


def build_fixtures(cases: list[dict], levels: int) -> None:
    """Pre-build each case's fronts for budget levels 0..levels-1 (deterministic
    NSGA-II, no LLM, free), so the paid run never stalls waiting on an optimiser.

    A router `adjust` advances a level, so covering the levels a run can actually
    reach (at most MAX_ITERATIONS) keeps the whole live suite waiting only on the
    LLM. Fronts for RELAXED constraint states cannot be pre-built - the relaxed
    bound is chosen at run time - so those are built on first encounter, then
    cached like any other.
    """

    buildable = [c for c in cases if c.get("hard")]
    skipped = [c["id"] for c in cases if not c.get("hard")]
    if skipped:
        print(f"  (symptom cases build on first use - their constraints come from the LLM: "
              f"{', '.join(skipped)})")
    print(f"Building fronts for {len(buildable)} case(s) x {levels} budget level(s) - deterministic, no LLM.")
    for case in buildable:
        agent = FixtureOptimisationAgent(base_pop=case.get("base_pop", 80), base_gen=case.get("base_gen", 80))
        constraints = build_constraints(case)
        for level in range(levels):
            agent.level = level
            pop, gen = agent._budget()
            front = agent.front_for(constraints)
            n_feasible = sum(1 for s in front.solutions if s.feasible)
            print(f"  {case['id']:<24} L{level} (pop={pop:>3}, gen={gen:>3})  {len(front.solutions):>3} solutions, "
                  f"{n_feasible:>3} feasible{'   <- INFEASIBLE problem' if n_feasible == 0 else ''}")



def run_suite(cases: list[dict], modes: list[str], repeats: int) -> None:
    live_notice(f"Orchestration study ({len(cases)} cases x {len(modes)} mode(s) x {repeats} repeat(s))")

    results: list[dict] = []
    for mode in modes:
        print(f"\n=== mode: {mode} ===")
        for case in cases:
            for repeat in range(1, repeats + 1):
                r = _run_one(case, mode, repeat, quiet_fixtures=True)
                results.append(r)
                if "error" in r:
                    print(f"  {case['id']:<24} r{repeat}  ERROR: {r['error']}")
                else:
                    print(f"  {case['id']:<24} r{repeat}  {r['run_time_s']:>6.1f}s  "
                          f"iters={r['total_iterations']} ({r['termination_reason']})  "
                          f"routes={'->'.join(str(x) for x in r['route_sequence'])}  "
                          f"robust={r['robustness_score']:.2f}")

    aggregate = {mode: _aggregate([r for r in results if r["mode"] == mode]) for mode in modes}
    stability = _stability(results)

    print("\n=== Aggregate ===")
    for mode, agg in aggregate.items():
        print(f"\n  -- {mode} --")
        for k, v in agg.items():
            print(f"    {k}: {v}")

    print("\n=== Stability across repeats ===")
    for key, s in sorted(stability.items()):
        flag = "stable" if s["identical_across_repeats"] else f"VARIES ({s['distinct_route_sequences']} sequences)"
        print(f"  {key:<40} {flag}")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "orchestration_suite.json"
    path.write_text(
        json.dumps({"aggregate": aggregate, "stability": stability, "results": results}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[saved to {path}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", action="store_true",
                        help="Pre-build the front fixtures (deterministic, free) and exit.")
    parser.add_argument("--levels", type=int, default=3,
                        help="Budget levels to pre-build per case with --build (default 3; a run can "
                             "reach at most MAX_ITERATIONS).")
    parser.add_argument("--modes", choices=["agentic", "fixed", "both"], default="agentic")
    parser.add_argument("--repeats", type=int, default=3, help="Runs per (case, mode). Default 3.")
    parser.add_argument("--case", nargs="*", help="Limit to these case ids (includes skipped ones).")
    parser.add_argument("--matrix", action="store_true",
                        help="Use the paper matrix (3 networks x 4 scenario types) instead of the "
                             "orchestration case set.")
    args = parser.parse_args()

    cases = load_cases(args.case, include_skipped=bool(args.case),
                       path=MATRIX_CASES if args.matrix else None)
    if not cases:
        print("No cases selected.")
        return

    if args.build:
        build_fixtures(cases, args.levels)
        return

    modes = ["agentic", "fixed"] if args.modes == "both" else [args.modes]
    run_suite(cases, modes, args.repeats)


if __name__ == "__main__":
    main()
