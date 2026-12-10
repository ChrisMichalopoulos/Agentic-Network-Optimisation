"""Ablation: compare the agentic LangGraph orchestrator against the fixed
deterministic for/if loop on the same input.

The two modes share every numeric component (NSGA-II, TOPSIS, EPyT validation);
they differ only in how routing decisions (relax / adjust / accept) are made -
by an LLM router node ("agentic") or by hardcoded conditionals ("fixed"). This
script runs one or both modes and prints the resulting robustness score, total
iterations, and the routing decisions taken.

Usage:
    python -m experiments.run_ablation --input "Keep pressure above 20m, minimize cost"
    python -m experiments.run_ablation --mode fixed --network hanoi --input "..."
"""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import main_agent
from config import NETWORK_FILE
from networks import resolve_network


def _run_mode(mode: str, nl_input: str, network_file: str) -> None:
    print(f"\n=== Orchestrator mode: {mode} ===")
    robust, audit = main_agent.run(nl_input, network_file=network_file, mode=mode)

    print(f"robustness_score : {robust.robustness_score:.3f} "
          f"({robust.scenarios_passed}/{robust.scenarios_total} scenarios)")
    print(f"total_iterations : {audit.total_iterations}")
    print(f"final_algorithm  : {audit.final_algorithm} {audit.final_params}")

    if audit.router_decisions:
        print("router decisions :")
        for d in audit.router_decisions:
            print(f"  iter {d.iteration}: {d.route} - {d.rationale}")
    if audit.relaxations:
        print("relaxations      :")
        for r in audit.relaxations:
            print(f"  iter {r.iteration}: {r.constraint_id} {r.old_value} -> {r.new_value} ({r.rationale})")
    if audit.retry_events:
        print("retry events     :")
        for e in audit.retry_events:
            print(f"  iter {e.iteration}: {e.reason} - {e.violation_summary}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation: agentic vs fixed orchestrator.")
    parser.add_argument("--input", required=True, help="Natural language constraint description")
    parser.add_argument("--network", default=NETWORK_FILE, help="Network name or path to an .inp file")
    parser.add_argument(
        "--mode",
        choices=["agentic", "fixed", "both"],
        default="both",
        help="Which orchestrator mode(s) to run (default: both)",
    )
    args = parser.parse_args()

    network_file = resolve_network(args.network)
    modes = ["fixed", "agentic"] if args.mode == "both" else [args.mode]
    for mode in modes:
        _run_mode(mode, args.input, network_file)


if __name__ == "__main__":
    main()
