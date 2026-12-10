"""Explainability Agent: compares the candidate options to inform selection.

Runs at the selection stage (once a Pareto front exists, before the user is asked
for preferences). It explains how the suggested solutions differ *as network
designs* so the engineer can choose by intent, not just by objective numbers:

  1. Pipe-design differences  - which pipes each option sizes differently vs the
     cheapest option, how many are up/down-sized, and where the extra cost goes.
  2. Hydraulic differences    - per-option pressure profile (min / mean / worst
     node, nodes below the goal) and peak velocity, from one EPyT sim per option.
  3. Spatial problem areas    - the below-goal nodes clustered into geographic
     regions (`optimisation.spatial`): where the trouble is, how far it sits from
     the source, and which changed pipes feed it.
  4. Per-option network maps  - one PNG each (`simulator.network_map`) showing the
     three differences visually (node pressure, pipe changes, problem regions).

When maps are generated the agent narrates with a VISION model so it actually
*looks at* each map and describes it; the same model narrates the text-only
fallback (no maps). The narration model is routed through OpenRouter, so it can
be swapped across providers (GPT, Claude, Gemini, ...) via
EXPLAINABILITY_VISION_MODEL. The LLM only narrates - every number and pixel is computed deterministically here -
and on any LLM error `run` falls back to a deterministic Markdown rendering.
"""

import base64
import json
import os
import re
import time
from pathlib import Path
from typing import Callable

from openai import OpenAI

from utils import usage

from agents import decision_agent
from config import (
    EXPLAINABILITY_MAX_TOKENS,
    EXPLAINABILITY_VISION_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
)
from optimisation import spatial
from optimisation.objectives import _cost_per_metre, diameter_options
from schemas.constraint import ConstraintObject
from schemas.solution import ParetoFront
from networks import excluded_pipes
from simulator import network_map
from simulator.epyt_runner import (
    SimulationError,
    get_network_geometry,
    get_pipe_diameters,
    get_pipe_lengths,
    run_simulation,
)

SYSTEM_PROMPT = """
You are a decision-support assistant for a water-network pipe-sizing pipeline. A
water engineer must CHOOSE one design from a few candidates. Your job is to help
them DECIDE - not to describe each design in isolation. You are given a JSON
object of DETERMINISTIC FACTS comparing the candidate designs (each is a whole set
of pipe diameters), and, when available, a rendered network MAP per option.

Write a tight, comparative, decision-oriented Markdown brief:

1. Open with the SINGLE key trade-off across the options, in 1-2 sentences (cost
   vs how fully the pressure goal is met, and where the shortfalls sit).

2. For each option, in cost order, a SHORT entry (no walls of text):
   - one line: its cost and whether it meets the goal everywhere; if not, WHERE it
     still falls short (name the deficient region(s), e.g. "Region 1", and the
     worst node);
   - if it differs from the cheapest, one line on what the extra money buys and
     which area it fixes (tie the upsized pipes to the region they feed);
   - a bold "**Choose this if ...**" line stating the concrete condition under
     which this is the right pick (e.g. "the budget is hard-capped and some
     shortfall in Region 1 is acceptable", or "every node must clear goal").
   Always frame RELATIVELY: e.g. "the cheapest option that clears every node",
   "only worth its extra cost if you need Region 1 fixed".

3. Add a short "**How the designs relate**" paragraph from `design_comparison`:
   how many pipes form an INVARIANT backbone (sized the same in every option, so
   the trade-off is not about them), which "lever" pipes carry the trade-off and
   how they GROW across the options as cost rises (lever_trajectories, cost-
   ordered), and how different the options are from one another
   (pairwise_differing_pipes = how many pipes differ per pair; most_similar /
   most_different). Use this to show whether the options are genuinely distinct
   designs or minor variations.

4. When `marginal_changes` is given, walk the options as a cost LADDER: for each
   step from one option to the next, say what the extra spend (`delta_cost`) buys
   - the few pipes it changes (`pipes_changed`, biggest jumps first) - and which
   low-pressure pocket it clears (`regions_resolved`, referenced by its
   `around_node`, e.g. "the pocket around node 13 is cleared"). This is the "what
   the next dollar buys" story; keep it to one short line per step.

5. End with a **Bottom line**: your recommendation for each of the common
   priorities - tightest budget, full compliance, and best balance - naming the
   concrete option (by its label) for each.

Use the MAP to locate WHERE the problems are and to confirm which areas an upgrade
fixes, and point at those areas. Do NOT recite the legend or colour key and do NOT
narrate map mechanics - the engineer can see the map; give insight, not a caption.

CRITICAL: use ONLY the numbers present in the facts - never invent, re-round, or
recompute a value, and never speculate about causes the facts don't support. If a
figure is not in the facts, do not state it.
"""

_narration_client: OpenAI | None = None


def _get_narration_client() -> OpenAI:
    """Client for the narration (vision or text) via OpenRouter, an
    OpenAI-compatible multi-provider gateway. Raises if OPENROUTER_API_KEY is
    unset; `run` then falls back to the deterministic Markdown summary."""

    global _narration_client
    if _narration_client is None:
        if not OPENROUTER_API_KEY:
            raise RuntimeError("OPENROUTER_API_KEY is not set")
        _narration_client = OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL,
            default_headers={"X-Title": "WaterPlanningAgent-Explainability"},
        )
    return _narration_client


def _narration_model() -> str:
    """The narration model id: an OpenRouter slug (e.g. 'anthropic/claude-sonnet-5')."""

    return EXPLAINABILITY_VISION_MODEL


def _pressure_goal(constraints: ConstraintObject | None) -> float | None:
    """The pressure target the options are judged against (soft target or hard bound)."""

    if constraints is None:
        return None
    for soft in constraints.soft:
        if soft.parameter == "pressure":
            return soft.target
    for hard in constraints.hard:
        if hard.parameter == "pressure":
            return hard.value
    return None


def _pipe_design_diff(baseline: dict, other: dict, pipe_lengths: dict) -> dict:
    """How `other`'s diameters differ from the `baseline` design: up/down-sized
    counts and the pipe changes that move the most cost."""

    changes = []
    n_up = n_down = 0
    for pipe_id, d_new in other.items():
        d_base = baseline.get(pipe_id)
        if d_base is None or d_new == d_base:
            continue
        n_up += d_new > d_base
        n_down += d_new < d_base
        cost_delta = (_cost_per_metre(d_new) - _cost_per_metre(d_base)) * pipe_lengths.get(pipe_id, 0.0)
        changes.append({"pipe": pipe_id, "from_mm": d_base, "to_mm": d_new, "cost_delta": round(cost_delta, 2)})

    changes.sort(key=lambda c: abs(c["cost_delta"]), reverse=True)
    return {"pipes_upsized": n_up, "pipes_downsized": n_down, "biggest_changes": changes[:3]}


def _changed_pipes(baseline: dict, other: dict) -> set[str]:
    return {pid for pid, d in other.items() if baseline.get(pid) is not None and d != baseline[pid]}


def _summarise_hydraulics(junction_pressures: dict[str, float], goal: float | None) -> dict:
    """Compact pressure summary for a design (from its demand-node pressures)."""

    if not junction_pressures:
        return {"solver": "failed"}
    worst_id = min(junction_pressures, key=junction_pressures.get)
    facts: dict = {
        "min_pressure": round(min(junction_pressures.values()), 2),
        "mean_pressure": round(sum(junction_pressures.values()) / len(junction_pressures), 2),
        "worst_node": {"id": worst_id, "pressure": round(junction_pressures[worst_id], 2)},
    }
    if goal is not None:
        facts["nodes_below_goal"] = sum(1 for v in junction_pressures.values() if v < goal)
    return facts


def _analyse_options(pareto_front: ParetoFront, constraints: ConstraintObject | None) -> dict:
    """Deterministic per-option analysis: one EPyT sim each, plus design diffs and
    spatial problem regions. This is the shared fact source for both the narration
    and the maps; it carries a few render-only fields (`solution`,
    `junction_pressures`, `geometry`) that `_to_llm_facts` strips before the LLM.
    """

    suggestions = decision_agent.suggest(pareto_front)
    if not suggestions or constraints is None:
        return {"pressure_goal": None, "options": [], "geometry": None}

    network_file = constraints.network_file
    pipe_lengths = get_pipe_lengths(network_file)
    goal = _pressure_goal(constraints)

    try:
        geometry = get_network_geometry(network_file)
    except SimulationError:
        geometry = None
    coords = geometry["coords"] if geometry else {}
    sources = geometry["sources"] if geometry else []
    endpoints = geometry["endpoints"] if geometry else {}

    # Pipes excluded from optimisation keep their .inp diameter; grab those so the
    # maps can draw them (frozen, grey) instead of leaving holes in the network.
    frozen_diameters: dict[str, float] = {}
    excluded = excluded_pipes(network_file)
    if excluded:
        try:
            all_diameters = get_pipe_diameters(network_file)
            frozen_diameters = {p: all_diameters[p] for p in excluded if p in all_diameters}
        except SimulationError:
            frozen_diameters = {}

    cheapest = suggestions[0].solution  # suggest() is ordered by cost
    options: list[dict] = []
    for rank, rec in enumerate(suggestions):
        solution = rec.solution
        try:
            sim = run_simulation(network_file, solution.decision_variables)
            junction_pressures = {j: sim.pressures[j] for j in sim.junction_ids}
        except SimulationError:
            junction_pressures = {}

        entry: dict = {
            "labels": rec.labels,
            "objectives": solution.objectives,
            "solution": solution,
            "junction_pressures": junction_pressures,
            "hydraulics": _summarise_hydraulics(junction_pressures, goal),
            "regions": [],
        }
        if rank > 0:
            entry["design_vs_cheapest"] = _pipe_design_diff(
                cheapest.decision_variables, solution.decision_variables, pipe_lengths
            )

        if coords and junction_pressures and goal is not None:
            deficient = {n: p for n, p in junction_pressures.items() if p < goal}
            regions = spatial.deficient_regions(deficient, endpoints, coords, sources)
            changed = _changed_pipes(cheapest.decision_variables, solution.decision_variables) if rank > 0 else set()
            for region in regions:
                region["fed_by_changed_pipes"] = spatial.pipes_touching(region["nodes"], changed, endpoints)[:5]
            entry["regions"] = regions

        options.append(entry)

    return {"pressure_goal": goal, "options": options, "geometry": geometry, "frozen_diameters": frozen_diameters}


# How many of the most-varying "lever" pipes to trace across the options.
_MAX_LEVER_TRAJECTORIES = 6


def _cross_option_design_analysis(options: list[dict]) -> dict | None:
    """How the candidate designs relate to one another (options assumed cost-ordered):

      - the invariant BACKBONE: pipes sized identically in every option (no matter
        which objective you favour, these must be this size);
      - the LEVER pipes that carry the trade-off, with each one's diameter
        trajectory across the cost-ordered options (how the design evolves);
      - a pairwise DISSIMILARITY matrix = the number of pipes that differ between
        each pair of options (Hamming), plus the most-similar / most-different pair.
    """

    designs = [opt["solution"].decision_variables for opt in options]
    if len(designs) < 2:
        return None
    pipe_ids = [p for p in designs[0] if all(p in d for d in designs)]
    if not pipe_ids:
        return None

    invariant = [p for p in pipe_ids if len({d[p] for d in designs}) == 1]
    variable = [p for p in pipe_ids if len({d[p] for d in designs}) > 1]

    # Rank the levers by how far they move across the discrete catalogue (step
    # spread), so "biggest lever" respects the non-uniform diameter sizes.
    rank = {diameter: i for i, diameter in enumerate(diameter_options())}
    def _step_spread(pipe: str) -> int:
        ranks = [rank.get(d[pipe], 0) for d in designs]
        return max(ranks) - min(ranks)

    levers = sorted(variable, key=_step_spread, reverse=True)[:_MAX_LEVER_TRAJECTORIES]
    trajectories = [{"pipe": p, "diameters_mm": [d[p] for d in designs]} for p in levers]

    n = len(designs)
    matrix = [[sum(1 for p in pipe_ids if designs[i][p] != designs[j][p]) for j in range(n)] for i in range(n)]
    labels = [" / ".join(opt["labels"]) for opt in options]
    pairs = [(i, j, matrix[i][j]) for i in range(n) for j in range(i + 1, n)]

    result: dict = {
        "n_pipes": len(pipe_ids),
        "n_invariant_pipes": len(invariant),
        "n_variable_pipes": len(variable),
        "lever_trajectories": trajectories,
        "option_order": labels,  # row/column order of the matrix
        "pairwise_differing_pipes": matrix,
    }
    if pairs:
        a, b, d = min(pairs, key=lambda t: t[2])
        result["most_similar_options"] = {"a": labels[a], "b": labels[b], "differing_pipes": d}
        a, b, d = max(pairs, key=lambda t: t[2])
        result["most_different_options"] = {"a": labels[a], "b": labels[b], "differing_pipes": d}
    return result


# How many changed pipes to list per step up the cost ladder (biggest jumps first).
_MAX_STEP_PIPES = 5


def _resolved_pockets(regions_a: list[dict], regions_b: list[dict]) -> list[dict]:
    """Low-pressure pockets present in option A that option B clears, matched by
    NODE membership (region numbering is not stable across options, so 'Region 1'
    in A need not be 'Region 1' in B). A pocket is (partly) resolved when some of
    its nodes are no longer deficient in B."""

    still_deficient: set[str] = set().union(*[set(r["nodes"]) for r in regions_b]) if regions_b else set()
    resolved: list[dict] = []
    for r in regions_a:
        nodes = set(r.get("nodes", []))
        if not nodes:
            continue
        remaining = nodes & still_deficient
        if len(remaining) < len(nodes):  # at least one node cleared
            resolved.append({
                "around_node": r["worst_node"],
                "nodes_cleared": len(nodes) - len(remaining),
                "nodes_total": len(nodes),
                "fully_resolved": not remaining,
            })
    return resolved


def _marginal_changes(options: list[dict]) -> list[dict]:
    """Adjacent-step diffs along the cost-ordered options: for each rung up the
    cost ladder (option k -> k+1), what pipes it changes and which low-pressure
    pocket it clears. A deterministic diff of the decision variables plus reuse of
    each option's deficient regions - no new simulation. This is the 'what the next
    dollar buys' story that the per-option and pairwise views don't make explicit."""

    if len(options) < 2:
        return []

    rank = {diameter: i for i, diameter in enumerate(diameter_options())}
    steps: list[dict] = []
    for a, b in zip(options, options[1:]):
        da, db = a["solution"].decision_variables, b["solution"].decision_variables
        changed: list[dict] = []
        n_up = n_down = 0
        for pipe_id, d_new in db.items():
            d_base = da.get(pipe_id)
            if d_base is None or d_new == d_base:
                continue
            n_up += d_new > d_base
            n_down += d_new < d_base
            changed.append({"pipe": pipe_id, "from_mm": d_base, "to_mm": d_new,
                            "_step": abs(rank.get(d_new, 0) - rank.get(d_base, 0))})
        changed.sort(key=lambda c: c["_step"], reverse=True)  # biggest diameter jumps first
        for c in changed:
            c.pop("_step")

        cost_a, cost_b = a["objectives"].get("cost"), b["objectives"].get("cost")
        delta_cost = round(cost_b - cost_a, 2) if (cost_a is not None and cost_b is not None) else None
        steps.append({
            "from": " / ".join(a["labels"]),
            "to": " / ".join(b["labels"]),
            "delta_cost": delta_cost,
            "n_changed": len(changed),
            "pipes_upsized": n_up,
            "pipes_downsized": n_down,
            "pipes_changed": changed[:_MAX_STEP_PIPES],
            "regions_resolved": _resolved_pockets(a.get("regions", []), b.get("regions", [])),
        })
    return steps


def _to_llm_facts(analysis: dict) -> dict:
    """Project the analysis down to the JSON fact sheet handed to the LLM (drops
    the render-only fields and the bulky per-node coordinate/pressure arrays)."""

    options = []
    for opt in analysis["options"]:
        entry: dict = {"labels": opt["labels"], "objectives": opt["objectives"], "hydraulics": opt["hydraulics"]}
        if "design_vs_cheapest" in opt:
            entry["design_vs_cheapest"] = opt["design_vs_cheapest"]
        if opt.get("regions"):
            entry["deficient_regions"] = [
                {k: v for k, v in region.items() if k not in ("nodes", "centroid")} for region in opt["regions"]
            ]
        if opt.get("map"):
            entry["map"] = opt["map"]
        options.append(entry)

    facts = {"pressure_goal": analysis["pressure_goal"], "options": options}
    design_comparison = _cross_option_design_analysis(analysis["options"])
    if design_comparison:
        facts["design_comparison"] = design_comparison
    marginal = _marginal_changes(analysis["options"])
    if marginal:
        facts["marginal_changes"] = marginal
    return facts


def compare_options(pareto_front: ParetoFront, constraints: ConstraintObject | None) -> dict:
    """Deterministic comparison of the suggested options (the fact sheet the
    explanation is grounded in). Runs one EPyT simulation per option."""

    return _to_llm_facts(_analyse_options(pareto_front, constraints))


def _slug(labels: list[str]) -> str:
    return re.sub(r"[^a-z0-9]+", "_", " ".join(labels).lower()).strip("_")[:40] or "option"


def generate_maps(analysis: dict, output_dir: str) -> list[tuple[list[str], str]]:
    """Render one PNG per option into `output_dir`; returns (labels, path) pairs.
    Also tags each analysed option with its map filename (so the fact sheet can
    reference it). Empty when the network has no geometry to draw."""

    geometry = analysis.get("geometry")
    if not geometry or not geometry["coords"]:
        return []

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    goal = analysis["pressure_goal"]
    cheapest = analysis["options"][0]["solution"]

    saved: list[tuple[list[str], str]] = []
    for rank, opt in enumerate(analysis["options"]):
        if not opt.get("junction_pressures"):
            continue
        filename = f"option_{rank + 1}_{_slug(opt['labels'])}.png"
        path = out / filename
        network_map.render_option_map(
            str(path),
            title=" / ".join(opt["labels"]),
            coords=geometry["coords"],
            endpoints=geometry["endpoints"],
            sources=geometry["sources"],
            junction_pressures=opt["junction_pressures"],
            goal=goal,
            diameters=opt["solution"].decision_variables,
            baseline_diameters=None if rank == 0 else cheapest.decision_variables,
            regions=opt.get("regions", []),
            frozen_diameters=analysis.get("frozen_diameters"),
        )
        opt["map"] = filename
        saved.append((opt["labels"], str(path)))
    return saved


def _render_facts_markdown(facts: dict) -> str:
    """Deterministic fallback: render the option comparison without an LLM."""

    lines = ["## Comparing the options"]
    goal = facts.get("pressure_goal")
    if goal is not None:
        lines.append(f"\nPressure goal: **{goal} m**.")
    for opt in facts["options"]:
        lines.append(f"\n### {' / '.join(opt['labels'])}")
        lines.append(f"- Objectives: {opt['objectives']}")
        hy = opt.get("hydraulics", {})
        if "min_pressure" in hy:
            below = hy.get("nodes_below_goal")
            below_txt = f", {below} node(s) below goal" if below is not None else ""
            lines.append(
                f"- Hydraulics: min {hy['min_pressure']} m at {hy['worst_node']['id']}, "
                f"mean {hy['mean_pressure']} m{below_txt}"
            )
        for region in opt.get("deficient_regions", []):
            fed = ", ".join(region.get("fed_by_changed_pipes", []))
            fed_txt = f"; fed by changed pipes {fed}" if fed else ""
            lines.append(
                f"- Problem area ({region['region']}): {region['n_nodes']} node(s), "
                f"worst {region['worst_node']} at {region['worst_pressure']} m{fed_txt}"
            )
        design = opt.get("design_vs_cheapest")
        if design:
            biggest = ", ".join(f"{c['pipe']} {c['from_mm']}->{c['to_mm']}mm" for c in design["biggest_changes"])
            lines.append(
                f"- Design vs cheapest: {design['pipes_upsized']} up / {design['pipes_downsized']} down-sized"
                + (f"; biggest: {biggest}" if biggest else "")
            )
        if opt.get("map"):
            lines.append(f"- Map: `{opt['map']}`")

    dc = facts.get("design_comparison")
    if dc:
        lines.append("\n### How the designs relate")
        lines.append(
            f"- {dc['n_invariant_pipes']} of {dc['n_pipes']} pipes are an invariant backbone "
            f"(sized the same in every option); {dc['n_variable_pipes']} carry the trade-off."
        )
        for t in dc.get("lever_trajectories", []):
            traj = " -> ".join(f"{d:g}" for d in t["diameters_mm"])
            lines.append(f"- Lever pipe {t['pipe']} (mm, cheap->dear): {traj}")
        if "most_different_options" in dc:
            md = dc["most_different_options"]
            ms = dc["most_similar_options"]
            lines.append(
                f"- Most different: {md['a']} vs {md['b']} ({md['differing_pipes']} pipes differ); "
                f"most similar: {ms['a']} vs {ms['b']} ({ms['differing_pipes']})."
            )

    marginal = facts.get("marginal_changes")
    if marginal:
        lines.append("\n### Stepping up the options (what the next dollar buys)")
        for step in marginal:
            pipes = ", ".join(f"{c['pipe']} {c['from_mm']:g}->{c['to_mm']:g}mm" for c in step["pipes_changed"])
            resolved = ", ".join(
                f"pocket around {r['around_node']}"
                + ("" if r["fully_resolved"] else f" ({r['nodes_cleared']}/{r['nodes_total']} nodes)")
                for r in step["regions_resolved"]
            )
            cost_txt = f"+{step['delta_cost']:,.0f}" if step["delta_cost"] is not None else "?"
            extra = f"; clears {resolved}" if resolved else ""
            more = f" (+{step['n_changed'] - len(step['pipes_changed'])} more)" if step["n_changed"] > len(step["pipes_changed"]) else ""
            lines.append(f"- {step['from']} -> {step['to']}: cost {cost_txt}, changes {pipes}{more}{extra}")
    return "\n".join(lines)


def _call_llm(messages: list[dict], model: str | None = None):
    """Text-only narration (same narration model/gateway as the vision path).
    `model` overrides the configured narration model (used by the model-sweep
    evaluation); temperature is pinned to 0 for reproducibility, matching the
    vision path."""

    used = model or _narration_model()
    _t0 = time.perf_counter()
    response = _get_narration_client().chat.completions.create(
        model=used,
        max_tokens=EXPLAINABILITY_MAX_TOKENS,
        temperature=0,
        messages=messages,
    )
    usage.record("explainability", used, getattr(response, "usage", None), time.perf_counter() - _t0)
    return response.choices[0].message


def _data_url(path: str) -> str:
    with open(path, "rb") as fh:
        encoded = base64.b64encode(fh.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _narrate_text(facts: dict, on_reasoning: Callable[[str], None], model: str | None = None) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(facts, indent=2, default=str)},
    ]
    message = _call_llm(messages, model=model)
    reasoning = getattr(message, "reasoning_content", None) or ""
    if reasoning:
        on_reasoning(reasoning)
    return (message.content or "").strip() or _render_facts_markdown(facts)


def _narrate_with_vision(
    facts: dict, image_paths: list[tuple[list[str], str]], model: str | None = None
) -> str:
    """Vision narration: hand the LLM the fact sheet plus each option's map image.
    `model` overrides the configured narration model (used by the model-sweep
    evaluation)."""

    content: list[dict] = [{"type": "text", "text": "FACTS:\n" + json.dumps(facts, indent=2, default=str)}]
    for labels, path in image_paths:
        content.append({"type": "text", "text": f"Map for option: {' / '.join(labels)} ({os.path.basename(path)})"})
        content.append({"type": "image_url", "image_url": {"url": _data_url(path)}})

    used = model or _narration_model()
    _t0 = time.perf_counter()
    response = _get_narration_client().chat.completions.create(
        model=used,
        max_tokens=EXPLAINABILITY_MAX_TOKENS,
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ],
    )
    usage.record("explainability_vision", used, getattr(response, "usage", None), time.perf_counter() - _t0)
    return (response.choices[0].message.content or "").strip() or _render_facts_markdown(facts)


def _map_links_section(image_paths: list[tuple[list[str], str]]) -> str:
    lines = [
        "",
        "### Network maps",
        "",
        "Per-option maps (green node = meets goal, yellow->red = pressure deficit "
        "(light yellow just short, deep red worst); black square = source, blue pipe = "
        "upsized vs cheapest, orange = downsized, red shaded = problem region):",
        "",
    ]
    lines += [f"- **{' / '.join(labels)}**: `{path}`" for labels, path in image_paths]
    return "\n".join(lines)


def run(
    pareto_front: ParetoFront,
    constraints: ConstraintObject | None = None,
    on_reasoning: Callable[[str], None] = print,
    map_dir: str | None = None,
) -> str:
    """Explain how the candidate options differ (design, hydraulics, spatial problem
    areas) to inform selection. When `map_dir` is given, render a network map per
    option and narrate them with a vision model; otherwise narrate the facts as
    text. Numbers/maps are deterministic; the LLM only narrates; on any LLM error
    it falls back to a deterministic Markdown rendering."""

    analysis = _analyse_options(pareto_front, constraints)
    if not analysis["options"]:
        return ""

    # Emit a visible heartbeat: the vision call below is silent and can take a
    # while, so without this the whole step looks like it never ran.
    on_reasoning(f"Comparing {len(analysis['options'])} candidate options to inform the selection...")

    image_paths: list[tuple[list[str], str]] = []
    if map_dir:
        try:
            image_paths = generate_maps(analysis, map_dir)
            if image_paths:
                on_reasoning(f"Rendered {len(image_paths)} option maps; reviewing them with {_narration_model()} (OpenRouter)...")
        except Exception as exc:
            on_reasoning(f"Could not render option maps ({type(exc).__name__}); narrating from the numbers instead.")
            image_paths = []

    facts = _to_llm_facts(analysis)  # after generate_maps, so each option carries its map filename
    try:
        text = _narrate_with_vision(facts, image_paths) if image_paths else _narrate_text(facts, on_reasoning)
    except Exception as exc:
        on_reasoning(f"Narration model unavailable ({type(exc).__name__}); showing the computed comparison.")
        text = _render_facts_markdown(facts)

    if image_paths:
        text += "\n\n" + _map_links_section(image_paths)
    return text
