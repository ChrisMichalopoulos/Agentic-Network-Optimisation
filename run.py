"""Interactive entry point for running the full pipeline.

Edit NL_INPUT below to try different requests, then run/debug this file.
Output is rendered with `rich`: agent reasoning is shown in panels, and the
final solution / audit trail are pretty-printed, highlighted JSON.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from agents import main_agent
from config import NETWORK_FILE
from optimisation.objectives import diameter_options, pipe_cost
from schemas.solution import ParetoFront
from simulator.epyt_runner import get_pipe_ids, get_pipe_lengths, run_simulation
from utils.plotting import plot_pareto_front

NL_INPUT = "What is the issue with this network ?"

AUDIT_DIR = Path(__file__).parent / "audit_trails"

console = Console()


def show_reasoning(text: str) -> None:
    """on_reasoning hook: render each agent's visible chain-of-thought.

    DeepSeek's reasoning_content is Markdown, so render it as Markdown inside the
    panel instead of as raw text."""

    text = (text or "").strip()
    if text:
        console.print(Panel(Markdown(text), title="[bold]reasoning[/]", border_style="cyan", expand=False))


def ask_user_markdown(message: str) -> str:
    """ask_user hook: render the agent's question as Markdown, then read the reply.

    Without this, the Translation/Preference agents fall back to a raw input()
    prompt, so their (Markdown) messages print unformatted."""

    console.print(Markdown(message))
    return console.input("[bold cyan]> [/]")


def _md_table(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> str:
    """Build a GitHub-flavoured Markdown table. `aligns` entries are one of
    '---' (left), '---:' (right), ':--:' (center), defaulting to left."""

    aligns = aligns or ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(aligns) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def show_markdown(md: str) -> None:
    """Render a Markdown string to the terminal via rich."""

    console.print(Markdown(md))


def _pressure_targets(constraint_object: dict) -> list[dict]:
    """Pull every pressure goal the Translation Agent captured (soft objectives
    or hard constraints) out of the audit trail's constraint object."""

    targets = []
    for soft in constraint_object.get("soft", []):
        if soft.get("parameter") == "pressure":
            targets.append({"kind": "soft (objective)", "goal": soft["target"], "unit": soft.get("unit", "m")})
    for hard in constraint_object.get("hard", []):
        if hard.get("parameter") == "pressure":
            targets.append(
                {"kind": f"hard ({hard['operator']})", "goal": hard["value"], "unit": hard.get("unit", "m")}
            )
    return targets


def show_pressure_diagnostic(network_file: str, constraint_object: dict) -> None:
    """Simulate the two pipe-sizing corners (all-smallest / all-largest diameters)
    to print the achievable demand-node pressure window, next to the captured
    pressure goal. These are the same two corners now seeded into the optimiser's
    initial population, so this shows the ends it actually starts from.

    The surplus (negative) branch of the pressure objective can only ever fire if
    the worst achievable pressure (all-largest-pipes corner) reaches the goal.
    """

    md = ["## Pressure diagnostic", ""]

    targets = _pressure_targets(constraint_object)
    if targets:
        for t in targets:
            md.append(f"- Captured pressure goal: **{t['goal']}{t['unit']}** - {t['kind']}")
    else:
        md.append("- No pressure goal was captured from the request.")
    md.append("")

    pipe_ids = get_pipe_ids(network_file)
    pipe_lengths = get_pipe_lengths(network_file)
    diameters = diameter_options()
    corners = [("all-smallest pipes", diameters[0]), ("all-largest pipes", diameters[-1])]

    rows = []
    worst_achievable_max = None  # the all-largest corner's min demand-node pressure
    for label, diameter in corners:
        decision_variables = {pid: diameter for pid in pipe_ids}
        try:
            sim = run_simulation(network_file, decision_variables)
            pressures = [sim.pressures[j] for j in sim.junction_ids]
            min_p, max_p = min(pressures), max(pressures)
            if label == "all-largest pipes":
                worst_achievable_max = min_p
            cost = pipe_cost(decision_variables, pipe_lengths)
            rows.append([label, f"{diameter:.1f}", f"{cost:,.0f}", f"{min_p:.2f}", f"{max_p:.2f}"])
        except Exception as exc:  # solver failure on a corner is itself informative
            rows.append([label, f"{diameter:.1f}", "-", "solver", f"failed: {exc}"])

    md.append("Achievable pressure window (demand nodes):")
    md.append("")
    md.append(_md_table(["Corner", "Diameter (mm)", "Cost", "Min P", "Max P"], rows, ["---", "---:", "---:", "---:", "---:"]))
    md.append("")

    if targets and worst_achievable_max is not None:
        goal = targets[0]["goal"]
        if worst_achievable_max >= goal:
            md.append(
                f"> Best-case corner reaches every demand node "
                f"({worst_achievable_max:.2f} >= {goal}); surplus (negative) pressure values are reachable."
            )
        else:
            md.append(
                f"> Even all-largest pipes leave the worst node at {worst_achievable_max:.2f} < {goal}; "
                f"no solution can zero the deficit, so pressure stays positive across the whole front."
            )

    show_markdown("\n".join(md))


def show_pareto_front(front: ParetoFront) -> None:
    """on_front hook: render the Optimisation Agent's front as a terminal plot.

    The suggested anchor solutions aren't printed here - the Explainability Agent
    surfaces the same set (with design/hydraulic differences) at the selection
    stage, so listing them twice would be redundant."""

    show_markdown("## Pareto front")
    objective_order = list(front.solutions[0].objectives.keys()) if front.solutions else []
    plot_pareto_front(front, objective_order)  # plotext scatter (not Markdown)


def show_explanation(text: str) -> None:
    """on_explanation hook: render the option comparison that informs selection."""

    if text:
        console.rule("[bold green]Comparing the options[/]")
        show_markdown(text)


def save_audit_trail(audit_trail, run_dir: Path) -> Path:
    """Persist the audit trail as JSON inside this run's folder; return its path."""

    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / f"{audit_trail.session_id}.json"
    path.write_text(audit_trail.model_dump_json(indent=2), encoding="utf-8")
    return path


def show_selection(selection: dict) -> None:
    """Render which option was chosen vs the system's recommendation."""

    if not selection or not selection.get("chosen_labels"):
        return
    chosen = " / ".join(selection["chosen_labels"])
    recommended = " / ".join(selection.get("recommended_labels", []))
    source = "you chose" if selection.get("source") == "user" else "auto-selected (recommended)"
    md = [f"## Selected design\n", f"- **{source}:** {chosen}"]
    if recommended and not selection.get("followed_recommendation", True):
        md.append(f"- **System recommendation was:** {recommended}")
    show_markdown("\n".join(md))


def show_relaxations(audit_trail) -> None:
    """Report any constraint that was LOOSENED during the run.

    This is the one thing in the output the user has not agreed to: the design being
    recommended is held to a weaker requirement than the one they stated. Burying it
    in the audit JSON is not good enough - a run that quietly answers an easier
    question than the one asked is misleading, however sound the engineering reason.
    """

    relaxations = getattr(audit_trail, "relaxations", None)
    if not relaxations:
        return

    rows = []
    for event in relaxations:
        unit = ""
        for hard in audit_trail.constraint_object.get("hard", []):
            if hard.get("parameter") and hard["parameter"] in event.constraint_id:
                unit = f" {hard.get('unit', '')}".rstrip()
                break
        rows.append([
            event.constraint_id,
            f"{event.old_value:,.2f}{unit}",
            f"{event.new_value:,.2f}{unit}",
            f"{abs(event.new_value - event.old_value) / event.old_value:.0%}" if event.old_value else "-",
        ])

    md = [
        "## :warning: Your requirement was relaxed",
        "",
        "The design below meets a **weaker** requirement than the one you asked for,",
        "because the one you asked for could not be met on this network.",
        "",
        _md_table(["Constraint", "You asked for", "Design was held to", "Loosened by"], rows,
                  ["---", "---:", "---:", "---:"]),
        "",
        "### Why",
        "",
    ]
    md += [f"- {event.rationale}" for event in relaxations]

    # The soft target is deliberately NOT relaxed alongside the hard bound, so the
    # two differ in the audit and look inconsistent without this note. Only the
    # GUARANTEE was lowered; the design still aims at what was originally asked for,
    # which is what keeps the objective pushing pressure up rather than settling at
    # the relaxed bound.
    targets = [s for s in audit_trail.constraint_object.get("soft", []) if s.get("parameter") == "pressure"]
    if targets:
        target = targets[0]
        md += [
            "",
            f"The design still *targets* your original {target['target']:,.2f} {target.get('unit', '')}".rstrip()
            + " - only the guaranteed minimum was lowered, so the optimiser keeps"
            " pushing pressure as high as the cost trade-off allows.",
        ]
    show_markdown("\n".join(md))


def show_robust_solution(robust) -> None:
    """Render the final robust recommendation as Markdown."""

    solution = robust.solution
    md = [
        "## Robust solution",
        "",
        f"- **Robustness:** {robust.robustness_score:.2f} "
        f"({robust.scenarios_passed}/{robust.scenarios_total} scenarios passed)",
        f"- **Feasible:** {'yes' if solution.feasible else 'no'}",
        "",
        "### Objectives",
        "",
        _md_table(
            ["Objective", "Value"],
            [[k, f"{v:,.2f}"] for k, v in solution.objectives.items()],
            ["---", "---:"],
        ),
    ]
    if solution.constraint_violations:
        md += ["", "### Constraint violations", ""]
        md += [f"- {v}" for v in solution.constraint_violations]
    md += ["", "### Decision variables (pipe diameters, mm)", "", "```json", json.dumps(solution.decision_variables, indent=2), "```"]
    show_markdown("\n".join(md))


def main() -> None:
    show_markdown(f"# Request\n\n> {NL_INPUT}")

    # One folder per run holds both the audit trail and the Explainability Agent's
    # per-option network maps.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = AUDIT_DIR / stamp
    audit_path = run_dir / "audit_trail.json"

    # audit_path lets the orchestrator persist the trail defensively (in a finally),
    # so even an interrupted or failed run still leaves an audit on disk.
    robust, audit_trail = main_agent.run(
        NL_INPUT,
        network_file=NETWORK_FILE,
        on_reasoning=show_reasoning,
        on_front=show_pareto_front,
        ask_user=ask_user_markdown,
        on_explanation=show_explanation,
        map_dir=str(run_dir / "maps"),
        audit_path=str(audit_path),
    )

    network_used = audit_trail.constraint_object.get("network_file", NETWORK_FILE)
    show_pressure_diagnostic(network_used, audit_trail.constraint_object)
    # Before the design itself: if the requirement was loosened, that frames
    # everything below it.
    show_relaxations(audit_trail)
    show_selection(audit_trail.selection)
    show_robust_solution(robust)

    console.print(f"[dim]Audit trail saved to[/] {audit_path}")


if __name__ == "__main__":
    main()
