"""Terminal Pareto-front plotting (plotext).

Rendered right after the Optimisation Agent returns its front, so the engineer
sees the achievable trade-offs in the terminal before preferences are elicited.

Cost is always the x-axis; each remaining objective gets its own subplot on the
y-axis (so cost-vs-pressure_deficit, cost-vs-velocity, ... side by side).
Feasible solutions are drawn in green, infeasible ones in red. This is purely a
view: it reads the ParetoFront and prints, changing no state. It is wired in as
an optional `on_front` hook, so it never runs in tests (which don't pass one).
"""

import sys
from typing import Optional

import plotext as plt

from schemas.solution import ParetoFront

_FEASIBLE_COLOR = "green"
_INFEASIBLE_COLOR = "red"
_ZERO_LINE_COLOR = "gray"


def _emit(figure: str) -> None:
    """Write a built plotext figure to stdout, tolerating consoles (e.g. the
    Windows cp1252 default) that can't encode plotext's Unicode block/braille
    glyphs - fall back to the raw UTF-8 bytes rather than crashing the run."""

    try:
        sys.stdout.write(figure + "\n")
    except UnicodeEncodeError:
        sys.stdout.flush()
        sys.stdout.buffer.write((figure + "\n").encode("utf-8", errors="replace"))
        sys.stdout.buffer.flush()


def plot_pareto_front(front: ParetoFront, objective_order: list[str], title: Optional[str] = None) -> None:
    """Print a terminal scatter of the Pareto front: cost (x) vs each other
    objective (y), one subplot per objective, feasible/infeasible colored."""

    solutions = front.solutions
    if not solutions:
        print("(no solutions to plot)")
        return

    keys = list(objective_order) if objective_order else list(solutions[0].objectives.keys())
    x_key = keys[0]  # "cost"
    y_keys = keys[1:]

    if not y_keys:
        _plot_single_objective(solutions, x_key, title)
        return

    feasible = [s for s in solutions if s.feasible]
    infeasible = [s for s in solutions if not s.feasible]

    plt.clear_figure()
    plt.subplots(1, len(y_keys))
    header = title or f"Pareto front - {front.algorithm_used} ({len(solutions)} solutions)"

    for i, y_key in enumerate(y_keys, start=1):
        sub = plt.subplot(1, i)
        sub.title(header if i == 1 else "")
        sub.xlabel(x_key)
        sub.ylabel(y_key)
        # Reference line at y=0: for deviation objectives (e.g. pressure_deficit)
        # this is the "target met everywhere" line - above it some nodes fall
        # short, below it there is surplus headroom.
        sub.horizontal_line(0.0, color=_ZERO_LINE_COLOR)
        if feasible:
            sub.scatter(
                [s.objectives[x_key] for s in feasible],
                [s.objectives[y_key] for s in feasible],
                marker="dot",
                color=_FEASIBLE_COLOR,
                label="feasible",
            )
        if infeasible:
            sub.scatter(
                [s.objectives[x_key] for s in infeasible],
                [s.objectives[y_key] for s in infeasible],
                marker="dot",
                color=_INFEASIBLE_COLOR,
                label="infeasible",
            )

    _emit(plt.build())


def _plot_single_objective(solutions, x_key: str, title: Optional[str]) -> None:
    """Single-objective runs have no trade-off to scatter; show the spread of
    the objective across the final front as sorted points instead."""

    values = sorted(s.objectives[x_key] for s in solutions)
    if len(values) < 2:
        print(f"{x_key}: {values[0]:,.2f}" if values else "(no solutions to plot)")
        return

    plt.clear_figure()
    plt.title(title or f"Final {x_key} spread ({len(values)} solutions)")
    plt.xlabel("solution (sorted)")
    plt.ylabel(x_key)
    plt.scatter(list(range(len(values))), values, marker="dot", color=_FEASIBLE_COLOR)
    _emit(plt.build())
