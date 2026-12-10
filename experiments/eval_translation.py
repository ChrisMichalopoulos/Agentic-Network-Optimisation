"""Evaluate the Translation agent in isolation (LIVE LLM).

Single case:
    python -m experiments.eval_translation --input "the north has low pressure" --answers yes

Whole gold suite (30 cases -> precision / recall / F1, cost excluded):
    python -m experiments.eval_translation --suite
"""

import sys
import json
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import translation_agent
from experiments.eval_common import OUT, QUIET, base_parser, live_notice
from experiments.scoring import prf, score_translation
from networks import resolve_network

CASES = Path(__file__).parent / "cases" / "translation_cases.json"


def _scripted_ask(answers):
    it = iter(answers)

    def ask(message: str) -> str:
        return next(it, "yes")

    return ask


def run_single(args) -> None:
    live_notice("Translation")
    answers = iter(args.answers or ["yes, go with that"])

    def ask(message: str) -> str:
        print(f"AGENT> {message}")
        reply = next(answers, "yes")
        print(f"USER > {reply}")
        return reply

    nl = args.input or "Customers in the north of the network complain about weak pressure."
    constraints = translation_agent.run(
        nl, network_file=resolve_network(args.network), ask_user=ask, on_reasoning=QUIET
    )
    print("\nResulting ConstraintObject:")
    print(constraints.model_dump_json(indent=2))


def run_suite() -> None:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    live_notice(f"Translation gold suite ({len(cases)} cases)")

    agg = {"tp": 0, "fp": 0, "fn": 0, "net_ok": 0}
    per_cat: dict[str, dict] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "n": 0})
    results = []

    for case in cases:
        try:
            constraints = translation_agent.run(
                case["input"],
                network_file=resolve_network(case.get("network") or "hanoi"),
                ask_user=_scripted_ask(case.get("answers", [])),
                on_reasoning=QUIET,
            )
            s = score_translation(constraints, case)
        except Exception as exc:  # a failed run scores as all-missed
            s = {"tp": 0, "fp": 0, "fn": len(case.get("hard", [])) + len(case.get("soft", [])), "network_ok": False, "error": str(exc)}

        for k in ("tp", "fp", "fn"):
            agg[k] += s[k]
            per_cat[case["category"]][k] += s[k]
        per_cat[case["category"]]["n"] += 1
        agg["net_ok"] += int(s["network_ok"])
        results.append({"id": case["id"], "category": case["category"], **s, **prf(s["tp"], s["fp"], s["fn"])})
        print(f"  {case['id']} [{case['category']:<13}] tp={s['tp']} fp={s['fp']} fn={s['fn']} "
              f"net={'ok' if s['network_ok'] else 'NET?'}{'  ERROR' if 'error' in s else ''}")

    overall = prf(agg["tp"], agg["fp"], agg["fn"])
    print("\n=== Aggregate (micro-averaged, cost excluded) ===")
    print(f"  precision={overall['precision']}  recall={overall['recall']}  f1={overall['f1']}")
    print(f"  network accuracy: {agg['net_ok']}/{len(cases)}")
    print("  per-category F1:")
    for cat, d in sorted(per_cat.items()):
        print(f"    {cat:<14} f1={prf(d['tp'], d['fp'], d['fn'])['f1']:.3f}  ({d['n']} cases)")

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "translation_suite.json"
    path.write_text(json.dumps({"overall": overall, "network_accuracy": f"{agg['net_ok']}/{len(cases)}", "results": results}, indent=2), encoding="utf-8")
    print(f"\n[saved to {path}]")


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--input", help="Natural-language input (single-case mode).")
    parser.add_argument("--answers", nargs="*", help="Scripted user replies (single-case mode).")
    parser.add_argument("--suite", action="store_true", help="Run the full gold case suite and score P/R/F1.")
    args = parser.parse_args()

    run_suite() if args.suite else run_single(args)


if __name__ == "__main__":
    main()
