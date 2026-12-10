"""Evaluate the Main Agent's router in isolation (LIVE LLM).

Feeds a scripted run state (a feasible front whose robustness is below threshold)
and prints the relax / adjust / accept decision and its rationale.

    python -m experiments.eval_router
"""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import router
from experiments.eval_common import QUIET, live_notice


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    live_notice("Router")

    summary = {
        "n_solutions": 40,
        "n_feasible": 40,
        "robustness_score": 0.5,
        "robustness_threshold": 0.8,
        "iteration": 1,
        "max_iterations": 5,
        "violations": [],
    }
    print(f"State summary: {summary}")
    decision = router.decide_route(summary, on_reasoning=QUIET)
    print(f"\nRouter decision: {decision['route']}\nRationale: {decision.get('rationale', '')}")


if __name__ == "__main__":
    main()
