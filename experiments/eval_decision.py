"""Evaluate the Decision module in isolation (deterministic, offline - no API calls).

Loads the cached Pareto front and prints the representative set (Ward clusters +
per-objective extremes) and the TOPSIS recommendation.

    python -m experiments.eval_decision [--network hanoi] [--regen]
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import decision_agent
from experiments.eval_common import base_parser, build_constraints, front_fixture


def main() -> None:
    args = base_parser(__doc__).parse_args()
    constraints = build_constraints(args.network)
    front = front_fixture(args.network, args.regen)

    reps = decision_agent.suggest(front)
    print(f"Representative set ({len(reps)} of {len(front.solutions)} front solutions):")
    for rec in reps:
        objs = ", ".join(f"{k}={v:,.2f}" for k, v in rec.solution.objectives.items())
        print(f"  - {' / '.join(rec.labels)}: {objs}")

    selected, meta = decision_agent.choose(front, constraints, ask_user=None)  # non-interactive -> recommendation
    print("\nTOPSIS recommendation (equal weights):")
    print(f"  {' / '.join(meta['recommended_labels'])} -> {selected.objectives}")


if __name__ == "__main__":
    main()
