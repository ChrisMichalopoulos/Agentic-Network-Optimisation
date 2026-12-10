"""Re-score the saved explainability narratives with the typed grounding metric.

No LLM calls. Each narrative is scored against the fact sheet its model was given
(facts_scored.json in the case folder; see facts_provenance.json for how those were
recovered and verified). As a negative control, every narrative is also scored
against another case's facts on the same network: a metric that tracks the facts
must drop there.

    python -m experiments.rescore_explainability

Writes experiments/eval_out/explainability_cases/matrix_typed.json (per narrative)
and matrix_typed.csv (mean per model x modality).
"""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.scoring import score_explainability_typed

CASE_OUT = Path(__file__).parent / "eval_out" / "explainability_cases"
# Control: another case on the SAME network (shares IDs and diameters, so the control is harsh).
CONTROL = {
    "e01_hanoi_compliant": "e03_hanoi_tight", "e02_hanoi_classic": "e01_hanoi_compliant",
    "e03_hanoi_tight": "e02_hanoi_classic", "e04_net3_compliant": "e06_net3_tight",
    "e05_net3_classic": "e04_net3_compliant", "e06_net3_tight": "e05_net3_classic",
    "e07_balerma_classic": "e08_balerma_tight", "e08_balerma_tight": "e07_balerma_classic",
}
METRICS = ("groundedness", "traceability", "derived_share", "unsupported_share")


def _facts(case: str) -> dict:
    return json.loads((CASE_OUT / case / "facts_scored.json").read_text(encoding="utf-8"))


def main() -> None:
    matrix = json.loads((CASE_OUT / "matrix.json").read_text(encoding="utf-8"))
    rows = []
    for r in matrix["results"]:
        if r.get("modality") not in ("text", "text+image") or "error" in r:
            continue
        md = CASE_OUT / r["case"] / f"{r['model'].replace('/', '_')}__{r['modality'].replace('+', '_')}.md"
        text = md.read_text(encoding="utf-8")
        own = score_explainability_typed(text, _facts(r["case"]))
        ctl = score_explainability_typed(text, _facts(CONTROL[r["case"]]))
        rows.append({
            "case": r["case"], "model": r["model"], "modality": r["modality"],
            "groundedness_old": r["groundedness"], **own,
            "control_groundedness": ctl["groundedness"], "control_traceability": ctl["traceability"],
        })

    cells = defaultdict(list)
    for row in rows:
        cells[(row["model"], row["modality"])].append(row)

    summary = []
    for (model, modality), rs in sorted(cells.items()):
        line = {"model": model, "modality": modality, "n_narratives": len(rs),
                "numbers_per_narrative": round(statistics.fmean(r["n_counted"] for r in rs), 1),
                "groundedness_old": round(statistics.fmean(r["groundedness_old"] for r in rs), 3)}
        for m in METRICS + ("control_groundedness",):
            line[m] = round(statistics.fmean(r[m] for r in rs), 3)
        summary.append(line)

    (CASE_OUT / "matrix_typed.json").write_text(
        json.dumps({"summary": summary, "narratives": rows}, indent=2), encoding="utf-8")
    with open(CASE_OUT / "matrix_typed.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    print(f"{'model':<34}{'modality':<12}{'old':>7}{'grounded':>10}{'traceable':>11}{'derived':>9}"
          f"{'unsupp.':>9}{'control':>9}")
    for s in summary:
        print(f"{s['model']:<34}{s['modality']:<12}{s['groundedness_old']:>7}{s['groundedness']:>10}"
              f"{s['traceability']:>11}{s['derived_share']:>9}{s['unsupported_share']:>9}"
              f"{s['control_groundedness']:>9}")
    print(f"\n[saved {CASE_OUT / 'matrix_typed.json'} and matrix_typed.csv]")


if __name__ == "__main__":
    main()
