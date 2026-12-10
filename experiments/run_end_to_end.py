"""End-to-end pipeline evaluation: run N full NL -> RobustSolution cases and
aggregate run time, LLM cost/tokens, and per-agent call counts (LIVE LLM).

Every agent already logs its LLM usage onto the AuditTrail (utils/usage.py),
so this script's only job is to run several cases and roll those numbers up.

    python -m experiments.run_end_to_end [--mode agentic|fixed|both] [--n N]

Results are saved to experiments/eval_out/end_to_end_suite.json; each case's
full audit trail is saved to experiments/eval_out/end_to_end/<case_id>_<mode>.json
(written defensively even if that case fails partway through).
"""

import sys
import json
import statistics
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import main_agent
from experiments.eval_common import OUT, live_notice
from networks import resolve_network

CASES = Path(__file__).parent / "cases" / "end_to_end_cases.json"
RUN_DIR = OUT / "end_to_end"

# Robustness threshold, mirrored from config to flag pass/fail without importing
# the whole config module's side effects.
from config import ROBUSTNESS_THRESHOLD  # noqa: E402


def _auto_ask(message: str) -> str:
    """A single scripted ask_user for the whole pipeline (translation clarification,
    preference elicitation opt-in, and final design selection all share one hook).
    Declines preference elicitation and accepts whatever is recommended, so every
    case runs unattended and comparably."""

    low = message.lower()
    if "preference questions" in low or "answer a few" in low:
        return "no"
    if "which design would you like" in low:
        return ""  # blank -> accepts the pre-selected (TOPSIS) recommendation
    return "yes, go ahead with that suggestion"  # translation clarification turns


def _run_one(case: dict, mode: str) -> dict:
    nl = case["input"]
    network_file = resolve_network(case["network"])
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = RUN_DIR / f"{case['id']}_{mode}.json"

    t0 = time.perf_counter()
    try:
        robust, audit = main_agent.run(
            nl,
            network_file=network_file,
            mode=mode,
            ask_user=_auto_ask,
            on_reasoning=lambda *_a, **_k: None,
            audit_path=str(audit_path),
        )
    except Exception as exc:
        return {"id": case["id"], "mode": mode, "error": f"{type(exc).__name__}: {exc}",
                "run_time_s": round(time.perf_counter() - t0, 2)}

    run_time_s = round(time.perf_counter() - t0, 2)
    calls_per_agent: dict[str, int] = {}
    tokens_per_agent: dict[str, int] = {}
    for call in audit.llm_calls:
        calls_per_agent[call["agent"]] = calls_per_agent.get(call["agent"], 0) + 1
        tokens_per_agent[call["agent"]] = tokens_per_agent.get(call["agent"], 0) + call["total_tokens"]

    route_counts: dict[str, int] = {}
    for d in audit.router_decisions:
        route_counts[d.route] = route_counts.get(d.route, 0) + 1

    # Per-iteration trace (recorded identically by both modes). The cumulative
    # token counter is differenced into a per-iteration spend, so "what does one
    # extra iteration cost?" is answerable directly.
    trace = audit.iterations_trace
    tokens_per_iteration: list[int] = []
    previous = 0
    for row in trace:
        cumulative = row.get("cumulative_tokens") or 0
        tokens_per_iteration.append(max(0, cumulative - previous))
        previous = cumulative

    return {
        "id": case["id"],
        "mode": mode,
        "network": case["network"],
        "run_time_s": run_time_s,
        "total_iterations": audit.total_iterations,
        "total_tokens": audit.usage_summary.get("total", {}).get("total_tokens", 0),
        "total_llm_calls": audit.usage_summary.get("total", {}).get("calls", 0),
        "calls_per_agent": calls_per_agent,
        "tokens_per_agent": tokens_per_agent,
        "route_counts": route_counts,
        "n_relaxations": len(audit.relaxations),
        "n_retry_events": len(audit.retry_events),
        "termination_reason": audit.termination.get("reason"),
        "route_sequence": [row.get("route") for row in trace],
        "robustness_trajectory": [row.get("robustness_score") for row in trace],
        "tokens_per_iteration": tokens_per_iteration,
        "robustness_score": robust.robustness_score,
        "meets_robustness_threshold": robust.robustness_score >= ROBUSTNESS_THRESHOLD,
        "feasible": robust.solution.feasible,
        "followed_recommendation": audit.selection.get("followed_recommendation"),
    }


def _aggregate(results: list[dict]) -> dict:
    ok = [r for r in results if "error" not in r]
    failed = [r for r in results if "error" in r]
    n = len(results)

    def _avg(key: str) -> float | None:
        vals = [r[key] for r in ok if r.get(key) is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    agent_calls: dict[str, list[int]] = {}
    agent_tokens: dict[str, list[int]] = {}
    route_totals: dict[str, int] = {}
    for r in ok:
        for agent, n_calls in r["calls_per_agent"].items():
            agent_calls.setdefault(agent, []).append(n_calls)
        for agent, tok in r["tokens_per_agent"].items():
            agent_tokens.setdefault(agent, []).append(tok)
        for route, count in r["route_counts"].items():
            route_totals[route] = route_totals.get(route, 0) + count

    # --- iterations-to-termination -----------------------------------------
    # The headline number, reported as a DISTRIBUTION plus the reason each run
    # stopped: an iteration count is only interpretable alongside whether the loop
    # accepted on merit or simply hit MAX_ITERATIONS (a censored observation).
    iteration_counts = sorted(r["total_iterations"] for r in ok if r.get("total_iterations") is not None)
    termination_counts: dict[str, int] = {}
    for r in ok:
        reason = r.get("termination_reason") or "unknown"
        termination_counts[reason] = termination_counts.get(reason, 0) + 1
    n_censored = termination_counts.get("budget_exhausted", 0)

    iteration_histogram: dict[str, int] = {}
    for c in iteration_counts:
        iteration_histogram[str(c)] = iteration_histogram.get(str(c), 0) + 1

    per_iteration_tokens = [t for r in ok for t in r.get("tokens_per_iteration", [])]

    return {
        "n_cases": n,
        "n_succeeded": len(ok),
        "n_failed": len(failed),
        "success_rate": round(len(ok) / n, 3) if n else 0.0,
        "avg_run_time_s": _avg("run_time_s"),
        "avg_total_tokens": _avg("total_tokens"),
        "avg_total_llm_calls": _avg("total_llm_calls"),
        "avg_iterations": _avg("total_iterations"),
        "avg_calls_per_agent": {a: round(sum(v) / len(v), 2) for a, v in agent_calls.items()},
        "avg_tokens_per_agent": {a: round(sum(v) / len(v), 1) for a, v in agent_tokens.items()},
        "router_route_totals": route_totals,
        "iterations": {
            "mean": round(sum(iteration_counts) / len(iteration_counts), 2) if iteration_counts else None,
            "median": statistics.median(iteration_counts) if iteration_counts else None,
            "min": iteration_counts[0] if iteration_counts else None,
            "max": iteration_counts[-1] if iteration_counts else None,
            "histogram": iteration_histogram,
            # Runs that stopped only because the budget ran out: their true
            # iteration requirement is >= the value recorded, not equal to it.
            "n_censored_at_max": n_censored,
            "censored_rate": round(n_censored / len(ok), 3) if ok else None,
            "termination_reasons": termination_counts,
        },
        "mean_tokens_per_iteration": (
            round(sum(per_iteration_tokens) / len(per_iteration_tokens), 1) if per_iteration_tokens else None
        ),
        "robustness_pass_rate": round(sum(r["meets_robustness_threshold"] for r in ok) / len(ok), 3) if ok else None,
        "feasible_rate": round(sum(r["feasible"] for r in ok) / len(ok), 3) if ok else None,
        "followed_recommendation_rate": (
            round(sum(1 for r in ok if r.get("followed_recommendation")) / len(ok), 3) if ok else None
        ),
        "failed_ids": [r["id"] for r in failed],
    }


def run_suite(modes: list[str], n: int | None) -> None:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    if n:
        cases = cases[:n]
    live_notice(f"End-to-end suite ({len(cases)} cases x {len(modes)} mode(s))")

    all_results: list[dict] = []
    for mode in modes:
        print(f"\n=== mode: {mode} ===")
        for case in cases:
            r = _run_one(case, mode)
            all_results.append(r)
            if "error" in r:
                print(f"  {case['id']:<22} ERROR: {r['error']}")
            else:
                print(f"  {case['id']:<22} {r['run_time_s']:>7.1f}s  tokens={r['total_tokens']:<7} "
                      f"iters={r['total_iterations']} ({r['termination_reason']})  "
                      f"robust={r['robustness_score']:.2f}  feasible={r['feasible']}")

    aggregate_by_mode = {mode: _aggregate([r for r in all_results if r["mode"] == mode]) for mode in modes}

    print("\n=== Aggregate ===")
    for mode, agg in aggregate_by_mode.items():
        print(f"\n  -- {mode} --")
        for k, v in agg.items():
            print(f"    {k}: {v}")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "end_to_end_suite.json"
    path.write_text(json.dumps({"aggregate": aggregate_by_mode, "results": all_results}, indent=2), encoding="utf-8")
    print(f"\n[saved to {path}]")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["agentic", "fixed", "both"], default="agentic",
                         help="Orchestrator mode(s) to run (default: agentic).")
    parser.add_argument("--n", type=int, default=None, help="Limit to the first N cases (default: all).")
    args = parser.parse_args()

    modes = ["agentic", "fixed"] if args.mode == "both" else [args.mode]
    run_suite(modes, args.n)


if __name__ == "__main__":
    main()
