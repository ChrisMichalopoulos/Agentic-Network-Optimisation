"""Evaluate the Explainability agent (LIVE LLM, vision).

Three modes:

1. Single tuning run (one cached front, quick prompt/model iteration):
       python -m experiments.eval_explainability [--network hanoi] [--regen]

2. Build the case fixtures (DETERMINISTIC, no LLM): builds + caches one Pareto
   front per case in experiments/cases/explainability_cases.json and renders the
   per-option maps (the "pictures") for inspection:
       python -m experiments.eval_explainability --build-cases [--case e01_hanoi_compliant ...]

3. Model x modality matrix over the cases (LIVE LLM, the actual study): narrates
   each case's SAME fact sheet + maps with every model, in BOTH text-only and
   text+image mode, scoring groundedness / structure / spatial use + latency, plus
   the text-vs-image divergence per model, aggregated across cases:
       python -m experiments.eval_explainability --matrix [--models slug ...] [--case id ...]

The fronts are cached, so the matrix only re-runs the (paid) narration. Narration
models are OpenRouter slugs (needs OPENROUTER_API_KEY); the default list is
experiments/cases/explainability_models.json - VERIFY the slugs at
https://openrouter.ai/models before running.
"""

import sys
import json
import time
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import explainability_agent as xai
from experiments.eval_common import FIXTURES, OUT, QUIET, base_parser, build_constraints, build_front, front_fixture, live_notice
from experiments.scoring import explainability_divergence, score_explainability
from networks import resolve_network
from schemas.constraint import ConstraintObject
from schemas.solution import ParetoFront
from utils import usage

MODELS_FILE = Path(__file__).parent / "cases" / "explainability_models.json"
CASES_FILE = Path(__file__).parent / "cases" / "explainability_cases.json"
CASE_OUT = OUT / "explainability_cases"  # per-case maps, facts, narratives


def _models(args) -> list[str]:
    return args.models or json.loads(MODELS_FILE.read_text(encoding="utf-8"))


def _cases(args) -> list[dict]:
    cases = json.loads(CASES_FILE.read_text(encoding="utf-8"))
    if args.case:  # explicit selection overrides "skip"
        return [c for c in cases if c["id"] in args.case]
    skipped = [c["id"] for c in cases if c.get("skip")]
    if skipped:
        print(f"  skipping (marked \"skip\": true): {', '.join(skipped)}\n")
    return [c for c in cases if not c.get("skip")]


def _case_constraints(case: dict) -> ConstraintObject:
    return ConstraintObject(
        hard=case.get("hard", []),
        soft=case.get("soft", []),
        network_file=resolve_network(case["network"]),
        raw_nl_input=case["id"],
    )


def _front_path(case: dict) -> Path:
    return FIXTURES / f"expl_front_{case['id']}.json"


def _load_front(case: dict) -> ParetoFront | None:
    path = _front_path(case)
    return ParetoFront.model_validate_json(path.read_text(encoding="utf-8")) if path.exists() else None


# --------------------------------------------------------------------------- #
# Mode 2: build the deterministic case fixtures (fronts + maps), no LLM
# --------------------------------------------------------------------------- #
def build_cases(args) -> None:
    cases = _cases(args)
    print(f"Building explainability fronts + maps ({len(cases)} cases) - deterministic NSGA-II, no LLM.\n")
    FIXTURES.mkdir(parents=True, exist_ok=True)

    for case in cases:
        front = _load_front(case)
        status = "cached"
        if front is None:
            budget = case.get("front", {"pop_size": 100, "n_gen": 100})
            print(f"  {case['id']:<24} building (pop={budget['pop_size']}, gen={budget['n_gen']}) ...")
            front = build_front(
                _case_constraints(case), budget["pop_size"], budget["n_gen"], description=case["id"]
            )
            _front_path(case).write_text(front.model_dump_json(indent=2), encoding="utf-8")
            status = "built"

        analysis = xai._analyse_options(front, _case_constraints(case))
        case_dir = CASE_OUT / case["id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        maps = xai.generate_maps(analysis, str(case_dir / "maps")) if analysis["options"] else []
        (case_dir / "facts.json").write_text(
            json.dumps(xai._to_llm_facts(analysis), indent=2, default=str), encoding="utf-8"
        )
        print(f"  {case['id']:<24} {status:<6} front={len(front.solutions):<3} "
              f"options={len(analysis['options'])} maps={len(maps)} -> {case_dir}")


# --------------------------------------------------------------------------- #
# Mode 3: the model x modality matrix over the cases (LIVE LLM)
# --------------------------------------------------------------------------- #
def _aggregate(rows: list[dict]) -> dict:
    """Mean per-cell metrics across cases (+ mean text-vs-image divergence per model)."""

    cells: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    div: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get("modality") in ("text", "text+image") and "error" not in r:
            for m in ("groundedness", "structure", "region_mentions", "word_count", "latency_s",
                      "prompt_tokens", "completion_tokens", "total_tokens"):
                if m in r:
                    cells[(r["model"], r["modality"])][m].append(r[m])
        elif r.get("modality") == "divergence":
            for m in ("number_divergence", "word_divergence"):
                if m in r:
                    div[r["model"]][m].append(r[m])

    out: dict = {}
    for (model, modality), metrics in cells.items():
        agg = {k: round(sum(v) / len(v), 3) for k, v in metrics.items()}
        agg["n_cases"] = len(metrics.get("groundedness", []))
        out[f"{model} | {modality}"] = agg
    for model, metrics in div.items():
        out[f"{model} | text-vs-image divergence"] = {k: round(sum(v) / len(v), 3) for k, v in metrics.items()}
    return out


MATRIX_PATH = CASE_OUT / "matrix.json"


def _row_key(row: dict) -> tuple:
    """Identity of one matrix cell: (case, model, modality). Re-running that exact
    cell replaces it; every other cell in the file is left untouched."""

    return (row.get("case"), row.get("model"), row.get("modality"))


def _load_matrix_rows() -> dict[tuple, dict]:
    """Existing matrix rows keyed by cell, so a re-run merges instead of clobbering.
    A corrupt/absent file is treated as empty (best-effort, never fatal)."""

    if not MATRIX_PATH.exists():
        return {}
    try:
        data = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
        return {_row_key(r): r for r in data.get("results", [])}
    except (json.JSONDecodeError, OSError):
        return {}


def _merge_row(merged: dict[tuple, dict], row: dict) -> None:
    """Upsert one cell. Guard: a fresh error must not overwrite a prior good result
    (a transient API blip shouldn't destroy an expensive successful narration)."""

    key = _row_key(row)
    old = merged.get(key)
    if old is not None and "error" in row and "error" not in old:
        return
    merged[key] = row


def _save_matrix(merged: dict[tuple, dict]) -> None:
    """Persist the full merged set (recomputing the aggregate over everything).
    Called after every case so an interrupted run still leaves a complete file."""

    rows = list(merged.values())
    models = sorted({r["model"] for r in rows if r.get("model")})
    MATRIX_PATH.write_text(
        json.dumps({"models": models, "results": rows, "aggregate": _aggregate(rows)}, indent=2),
        encoding="utf-8",
    )


def run_matrix(args) -> None:
    models = _models(args)
    cases = _cases(args)
    live_notice(f"Explainability matrix ({len(cases)} cases x {len(models)} models x 2 modalities)")
    CASE_OUT.mkdir(parents=True, exist_ok=True)
    usage.reset()  # fresh LLM-usage tally; each cell reads the token delta it added

    merged = _load_matrix_rows()  # start from what's already on disk; upsert per cell
    if merged:
        print(f"  merging into existing matrix.json ({len(merged)} cells kept unless re-run)\n")

    for case in cases:
        front = _load_front(case)
        if front is None:
            print(f"  {case['id']:<24} NO FRONT FIXTURE - skipped (run --build-cases first)")
            continue
        analysis = xai._analyse_options(front, _case_constraints(case))
        if not analysis["options"]:
            print(f"  {case['id']:<24} no options; skipped")
            continue

        case_dir = CASE_OUT / case["id"]
        case_dir.mkdir(parents=True, exist_ok=True)
        image_paths = xai.generate_maps(analysis, str(case_dir / "maps"))
        facts = xai._to_llm_facts(analysis)
        # The exact fact sheet these narratives are given and scored against, so every
        # score can be re-checked later (facts.json from --build-cases may be older).
        (case_dir / "facts_scored.json").write_text(json.dumps(facts, indent=2, default=str), encoding="utf-8")

        narratives: dict[tuple[str, str], str] = {}
        for model in models:
            for modality in ("text", "text+image"):
                if modality == "text+image" and not image_paths:
                    continue
                try:
                    n_before = len(usage.snapshot())
                    t0 = time.perf_counter()
                    if modality == "text":
                        text = xai._narrate_text(facts, QUIET, model=model)
                    else:
                        text = xai._narrate_with_vision(facts, image_paths, model=model)
                    latency = round(time.perf_counter() - t0, 2)
                    # each narration makes exactly one LLM call -> read the usage row(s) it added
                    new_calls = usage.snapshot()[n_before:]
                    tokens = {k: sum(r[k] for r in new_calls)
                              for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
                    s = score_explainability(text, facts)
                    narratives[(model, modality)] = text
                    fname = f"{model.replace('/', '_')}__{modality.replace('+', '_')}.md"
                    (case_dir / fname).write_text(text, encoding="utf-8")
                    row = {"case": case["id"], "model": model, "modality": modality,
                           "latency_s": latency, **tokens, **s}
                    tag = (f"grounded={s['groundedness']} struct={s['structure']} "
                           f"regions={s['region_mentions']} tok={tokens['total_tokens']} {latency}s")
                except Exception as exc:
                    row = {"case": case["id"], "model": model, "modality": modality,
                           "error": f"{type(exc).__name__}: {exc}"}
                    tag = f"ERROR {row['error']}"
                _merge_row(merged, row)
                print(f"  {case['id']:<20} {model:<26} {modality:<11} {tag}")

        for model in models:  # text-vs-image contrast, per model, this case
            a, b = narratives.get((model, "text")), narratives.get((model, "text+image"))
            if a and b:
                _merge_row(merged, {"case": case["id"], "model": model, "modality": "divergence",
                                    **explainability_divergence(a, b)})

        _save_matrix(merged)  # persist after each case: an interrupt keeps completed work

    print("\n=== Aggregate (mean across cases, over the full merged matrix) ===")
    for cell, metrics in _aggregate(list(merged.values())).items():
        print(f"  {cell:<52} {metrics}")
    print(f"\n[saved to {MATRIX_PATH}]")


def run_single(args) -> None:
    live_notice("Explainability")
    constraints = build_constraints(args.network)
    front = front_fixture(args.network, args.regen)
    OUT.mkdir(parents=True, exist_ok=True)
    map_dir = OUT / f"explainability_maps_{args.network}"
    text = xai.run(front, constraints, on_reasoning=QUIET, map_dir=str(map_dir))
    (OUT / f"explainability_{args.network}.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n[maps saved to {map_dir}]")


def main() -> None:
    parser = base_parser(__doc__)
    parser.add_argument("--build-cases", action="store_true", help="Build + cache the case fronts and maps (deterministic, no LLM).")
    parser.add_argument("--matrix", action="store_true", help="Run the model x modality matrix over the cases (live LLM).")
    parser.add_argument("--models", nargs="*", help="OpenRouter model slugs (overrides the config file).")
    parser.add_argument("--case", nargs="*", help="Restrict to these case ids (default: all).")
    args = parser.parse_args()

    if args.build_cases:
        build_cases(args)
    elif args.matrix:
        run_matrix(args)
    else:
        run_single(args)


if __name__ == "__main__":
    main()
