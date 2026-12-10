"""Evaluate the Optimisation agent in isolation.

Single case (LIVE LLM):
    python -m experiments.eval_optimisation [--network hanoi]

Whole suite (LIVE LLM): runs the agent on several initial problems and scores each
front against a cached long deterministic NSGA-II run (hypervolume ratio, or best
cost for single-objective problems; plus published optima where known):
    python -m experiments.eval_optimisation --suite

The reference runs are deterministic and cached under experiments/fixtures/. The
suite treats those caches as read-only fixtures: it only runs the (paid) agent and
scores it against the saved reference. A case whose reference fixture is missing is
reported and skipped rather than silently triggering an expensive rebuild.

Build/refresh the reference fixtures explicitly (deterministic, no LLM) with:
    python -m experiments.eval_optimisation --build-references

Besides solution quality, each run records the search budget the agent spent
(hydraulic evaluations, summed over restarts) against the reference run's budget
(pop_size x n_gen), and the agent's action sequence. --repeats N runs every case
N times (the NSGA-II seed is fixed, so repeats differ only in the LLM's decisions)
and reports mean and SD per case.
"""

import sys
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.optimisation_agent import OptimisationAgent
from experiments.eval_common import FIXTURES, QUIET, base_parser, build_constraints, build_front, live_notice
from experiments.scoring import score_optimisation
from networks import resolve_network
from schemas.constraint import ConstraintObject
from schemas.solution import ParetoFront

CASES = Path(__file__).parent / "cases" / "optimisation_cases.json"


def _constraints(case: dict) -> ConstraintObject:
    return ConstraintObject(
        hard=case.get("hard", []),
        soft=case.get("soft", []),
        network_file=resolve_network(case["network"]),
        raw_nl_input=case["id"],
    )


def _reference_path(case: dict) -> Path:
    return FIXTURES / f"opt_ref_{case['id']}.json"


def _load_reference(case: dict) -> ParetoFront | None:
    """The cached reference fixture, or None if it has not been built yet.

    Read-only: never triggers a (potentially very expensive) reference build.
    """

    path = _reference_path(case)
    if path.exists():
        return ParetoFront.model_validate_json(path.read_text(encoding="utf-8"))
    return None


def build_reference(case: dict) -> ParetoFront:
    """Build and cache the long deterministic NSGA-II reference (the 'best achievable').

    Deterministic, no LLM. This is the only place a reference is (re)built.
    """

    FIXTURES.mkdir(parents=True, exist_ok=True)
    ref = case.get("reference", {"pop_size": 100, "n_gen": 200})
    print(f"  {case['id']:<22} building (pop={ref['pop_size']}, gen={ref['n_gen']}) ...")
    front = build_front(_constraints(case), ref["pop_size"], ref["n_gen"], description=case["id"])
    path = _reference_path(case)
    path.write_text(front.model_dump_json(indent=2), encoding="utf-8")
    print(f"[reference] cached {case['id']}: {len(front.solutions)} solutions -> {path}")
    return front


def build_references() -> None:
    """Build any missing reference fixtures (deterministic, no agent/LLM involved)."""

    cases = [c for c in json.loads(CASES.read_text(encoding="utf-8")) if not c.get("skip")]
    print(f"Building reference fixtures ({len(cases)} cases) - deterministic NSGA-II, no LLM.\n")
    for case in cases:
        if _load_reference(case) is not None:
            print(f"  {case['id']:<22} already cached -> {_reference_path(case).name}")
            continue
        build_reference(case)


def run_single(args) -> None:
    live_notice("Optimisation")
    constraints = build_constraints(args.network)
    front = OptimisationAgent().run(constraints, on_reasoning=QUIET)
    costs = [s.objectives["cost"] for s in front.solutions if "cost" in s.objectives]
    print(f"\nFront: {len(front.solutions)} solutions via {front.algorithm_used}")
    print(f"Params: {front.params_used}")
    if costs:
        print(f"Cost range: {min(costs):,.0f} - {max(costs):,.0f}")


def _reference_budget(case: dict) -> int:
    """Hydraulic evaluations of the reference run: pop_size x n_gen (pymoo's GA and
    NSGA-II create pop_size offspring per generation, plus the initial population)."""

    ref = case.get("reference", {"pop_size": 100, "n_gen": 200})
    return int(ref["pop_size"]) * int(ref["n_gen"])


def _budget_record(agent: OptimisationAgent, front: ParetoFront, case: dict) -> dict:
    """What the agent spent and decided, alongside the reference run's budget."""

    actions = [step["action"] for step in agent.react_log]
    ref_evals = _reference_budget(case)
    return {
        "agent_evaluations": agent.n_evaluations,
        "reference_evaluations": ref_evals,
        "budget_fraction": round(agent.n_evaluations / ref_evals, 4) if ref_evals else None,
        "agent_generations": front.params_used.get("total_generations"),
        "final_pop_size": front.params_used.get("pop_size"),
        "n_restarts": actions.count("restart"),
        "n_decisions": len(actions),
        "actions": actions,
    }


def _quality(s: dict) -> float | None:
    """The case's quality number: HV ratio (multi-objective) or cost ratio (single)."""

    if s.get("hv_ratio") is not None:
        return s["hv_ratio"]
    return s.get("cost_ratio_vs_reference")


def _mean_sd(values: list[float]) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "sd": None, "n": 0}
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": round(statistics.fmean(values), 4), "sd": round(sd, 4), "n": len(values)}


def run_suite(repeats: int = 1) -> None:
    all_cases = json.loads(CASES.read_text(encoding="utf-8"))
    cases = [c for c in all_cases if not c.get("skip")]
    skipped = [c["id"] for c in all_cases if c.get("skip")]
    live_notice(f"Optimisation suite ({len(cases)} cases x {repeats} repeat(s))")
    if skipped:
        print(f"  skipping (marked \"skip\": true): {', '.join(skipped)}\n")

    runs = []        # one entry per (case, repeat)
    summary = []     # one entry per case, aggregated over repeats
    for case in cases:
        reference = _load_reference(case)  # read-only; never rebuilds
        if reference is None:
            print(f"  {case['id']:<22} NO REFERENCE FIXTURE - skipped "
                  f"(build it with: python -m experiments.eval_optimisation --build-references)")
            summary.append({"id": case["id"], "error": "missing reference fixture"})
            continue

        case_runs = []
        for r in range(repeats):
            try:
                agent = OptimisationAgent()
                agent_front = agent.run(_constraints(case), on_reasoning=QUIET)
                s = score_optimisation(agent_front, reference, case.get("published_optimum"))
                s.update(_budget_record(agent, agent_front, case))
            except Exception as exc:
                s = {"error": str(exc), "converged": False}
            s = {"id": case["id"], "repeat": r + 1, **s}
            case_runs.append(s)
            runs.append(s)

            quality = (f"hv_ratio={s['hv_ratio']}" if s.get("hv_ratio") is not None
                       else f"cost_ratio={s.get('cost_ratio_vs_reference')}" if "cost_ratio_vs_reference" in s
                       else s.get("error", "?"))
            opt = f" opt={s['cost_ratio_vs_optimum']}" if s.get("cost_ratio_vs_optimum") is not None else ""
            budget = (f"  evals={s['agent_evaluations']}/{s['reference_evaluations']} "
                      f"({s['budget_fraction']:.1%})  restarts={s['n_restarts']}"
                      if s.get("budget_fraction") is not None else "")
            print(f"  {case['id']:<22} #{r + 1} {quality}{opt}  converged={s.get('converged')}{budget}")

        ok = [s for s in case_runs if "error" not in s]
        summary.append(
            {
                "id": case["id"],
                "metric": "hv_ratio" if any(s.get("hv_ratio") is not None for s in ok) else "cost_ratio_vs_reference",
                "quality": _mean_sd([_quality(s) for s in ok]),
                "budget_fraction": _mean_sd([s.get("budget_fraction") for s in ok]),
                "agent_evaluations": _mean_sd([s.get("agent_evaluations") for s in ok]),
                "reference_evaluations": _reference_budget(case),
                "cost_ratio_vs_optimum": _mean_sd([s.get("cost_ratio_vs_optimum") for s in ok]),
                "converged": f"{sum(bool(s.get('converged')) for s in case_runs)}/{len(case_runs)}",
                "errors": len(case_runs) - len(ok),
            }
        )

    print("\n=== Per case (mean +/- SD over repeats) ===")
    for c in summary:
        if "error" in c:
            print(f"  {c['id']:<22} {c['error']}")
            continue
        q, b = c["quality"], c["budget_fraction"]
        q_txt = f"{q['mean']:.3f} +/- {q['sd']:.3f}" if q["mean"] is not None else "n/a"
        b_txt = f"{b['mean']:.1%} +/- {b['sd']:.1%}" if b["mean"] is not None else "n/a"
        print(f"  {c['id']:<22} {c['metric']}={q_txt}  budget={b_txt}  converged={c['converged']}")

    out = Path(__file__).parent / "eval_out"
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "repeats": repeats,
        "summary": summary,
        "runs": runs,
    }
    path = out / "optimisation_suite.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    # Keep a timestamped copy too, so a later run never overwrites these results.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"optimisation_suite_{stamp}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[saved to {path} (+ timestamped copy)]")


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--suite", action="store_true", help="Run the agent on each case and score it against the saved reference fixtures.")
    parser.add_argument("--build-references", action="store_true", help="Build any missing reference fixtures (deterministic, no LLM), then exit.")
    parser.add_argument("--repeats", type=int, default=1, help="Runs per case in --suite mode (default 1); reports mean and SD.")
    args = parser.parse_args()

    if args.build_references:
        build_references()
    elif args.suite:
        run_suite(repeats=max(1, args.repeats))
    else:
        run_single(args)


if __name__ == "__main__":
    main()
