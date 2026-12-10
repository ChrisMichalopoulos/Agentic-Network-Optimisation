"""Evaluate the Validation module in isolation (deterministic, offline - no API calls).

Selects a design (TOPSIS) from the cached front and reports its robustness score.

    python -m experiments.eval_validation [--network hanoi] [--regen]
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import decision_agent, validation_agent
from experiments.eval_common import base_parser, build_constraints, front_fixture


def main() -> None:
    args = base_parser(__doc__).parse_args()
    constraints = build_constraints(args.network)
    front = front_fixture(args.network, args.regen)

    selected = decision_agent.run(front, constraints)
    robust = validation_agent.run(selected, constraints)
    print(f"Selected design objectives: {selected.objectives}")
    print(f"Robustness: {robust.robustness_score:.2f} ({robust.scenarios_passed}/{robust.scenarios_total} scenarios)")
    if robust.robustness_score == 1.0 and robust.scenarios_total in (0, 1):
        print("NOTE: the Validation module is still a stub (returns 1.0).")


if __name__ == "__main__":
    main()
