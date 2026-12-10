"""Evaluate the Preference agent in isolation (LIVE LLM).

Single case:
    python -m experiments.eval_preference --answers "cost matters more" done

Whole gold suite (ordering accuracy over the cached front's criteria):
    python -m experiments.eval_preference --suite

The cached front's criteria are cost and pressure_deficit, so the gold checks
whether the elicited weights order those two the way the scripted user asked.
"""

import sys
import json
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import preference_agent
from experiments.eval_common import OUT, QUIET, base_parser, front_fixture, live_notice
from experiments.scoring import preference_band_error, score_preference, score_preference_range

CASES = Path(__file__).parent / "cases" / "preference_cases.json"


def _scripted_ask(answers):
    it = iter(answers)

    def ask(message: str) -> str:
        return next(it, "no strong preference")

    return ask


def run_single(args) -> None:
    live_notice("Preference")
    front = front_fixture(args.network, args.regen)
    answers = iter(args.answers or ["cost matters a bit more than pressure", "that's all"])

    def ask(message: str) -> str:
        print(f"AGENT> {message}")
        reply = next(answers, "no strong preference")
        print(f"USER > {reply}")
        return reply

    pref = preference_agent.run(front, ask_user=ask, on_reasoning=QUIET)
    print("\nElicited PreferenceModel:")
    print(pref.model_dump_json(indent=2) if pref else "None (falls back to equal weights)")


def run_suite(args) -> None:
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    live_notice(f"Preference gold suite ({len(cases)} cases)")
    front = front_fixture(args.network, args.regen)

    order_ok = band_ok = 0
    results = []
    for case in cases:
        try:
            pref = preference_agent.run(front, ask_user=_scripted_ask(case["answers"]), on_reasoning=QUIET)
        except Exception:
            pref = None
        order = score_preference(pref, case["gold_order"])
        band = score_preference_range(pref, case["gold_weights"])
        err = preference_band_error(pref, case["gold_weights"])
        order_ok += int(order)
        band_ok += int(band)
        weights = {k: round(v, 2) for k, v in (pref.weights.items() if pref else [])}
        print(f"  {case['id']}: order={'ok' if order else 'MISS'} band={'ok' if band else 'MISS'} "
              f"err={err}  weights={weights}")
        results.append({
            "id": case["id"], "order_ok": order, "band_ok": band, "band_error": err,
            "gold_order": case["gold_order"], "gold_weights": case["gold_weights"], "weights": weights,
        })

    n = len(cases)
    mean_band_error = round(sum(r["band_error"] for r in results) / n, 3) if n else 0.0
    print(f"\nOrdering accuracy:            {order_ok}/{n}")
    print(f"Inside-band rate:             {band_ok}/{n} ({100 * band_ok / n:.0f}%)")
    print(f"Mean distance from band centre: {mean_band_error}")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "preference_suite.json"
    path.write_text(
        json.dumps(
            {
                "ordering_accuracy": f"{order_ok}/{n}",
                "inside_band_rate": f"{band_ok}/{n}",
                "inside_band_pct": round(100 * band_ok / n, 1) if n else 0.0,
                "mean_band_error": mean_band_error,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[saved to {path}]")


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--answers", nargs="*", help="Scripted user replies (single-case mode).")
    parser.add_argument("--suite", action="store_true", help="Run the full gold case suite and score ordering accuracy.")
    args = parser.parse_args()

    run_suite(args) if args.suite else run_single(args)


if __name__ == "__main__":
    main()
