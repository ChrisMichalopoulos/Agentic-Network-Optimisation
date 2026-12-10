"""Render a per-option network map (matplotlib, headless).

One PNG per candidate design, encoding on a single figure the three differences
the engineer asked to see:

  - node colour       = demand-node pressure vs goal (red below / green at-or-above)
  - pipe colour+width = diameter, and change vs the cheapest design
                        (grey unchanged, blue upsized, orange downsized)
  - shaded hulls      = the clustered below-goal problem regions, labelled by compass

Uses the headless Agg backend so it runs in a terminal/CI with no display. Every
number is supplied by the caller (from EPyT); this module only draws.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon  # noqa: E402

try:  # optional; only used to draw the region outlines
    from scipy.spatial import ConvexHull
except Exception:  # pragma: no cover - scipy is a hard dep, but degrade gracefully
    ConvexHull = None


def _pipe_style(diameter: float, baseline: float | None, dmin: float, dmax: float) -> tuple[str, float]:
    """Colour + line width for a pipe: width scales with diameter; colour flags a
    change vs the cheapest design (grey unchanged / blue up / orange down)."""

    frac = (diameter - dmin) / (dmax - dmin) if dmax > dmin else 0.5
    lw = 1.0 + 4.0 * frac
    if baseline is None or diameter == baseline:
        return "0.6", lw
    return ("tab:blue", lw) if diameter > baseline else ("tab:orange", lw)


def _add_legend(ax, show_change: bool, show_meets_goal: bool, show_frozen: bool = False) -> None:
    # Deficit magnitude is shown via the colourbar; the legend carries the
    # categorical markers, incl. the solid-green "meets goal" nodes.
    handles = []
    if show_meets_goal:
        handles.append(
            Line2D([0], [0], marker="o", color="w", markerfacecolor="tab:green", markeredgecolor="k",
                   markersize=8, label="meets goal")
        )
    handles.append(Line2D([0], [0], marker="s", color="w", markerfacecolor="black", markersize=9, label="source"))
    if show_change:
        handles += [
            Line2D([0], [0], color="tab:blue", lw=3, label="upsized vs cheapest"),
            Line2D([0], [0], color="tab:orange", lw=3, label="downsized vs cheapest"),
        ]
    if show_frozen:
        handles.append(Line2D([0], [0], color="0.8", lw=2.5, ls="--", label="fixed (not optimised)"))
    handles.append(Patch(facecolor="tab:red", alpha=0.15, edgecolor="tab:red", label="problem region"))
    # Place the legend below the map (outside the axes) so it never covers the
    # network; savefig(bbox_inches="tight") expands the canvas to include it.
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=len(handles),
        fontsize=7,
        framealpha=0.9,
    )


def render_option_map(
    path: str,
    *,
    title: str,
    coords: dict[str, tuple[float, float]],
    endpoints: dict[str, tuple[str, str]],
    sources: list[str],
    junction_pressures: dict[str, float],
    goal: float | None,
    diameters: dict[str, float],
    baseline_diameters: dict[str, float] | None,
    regions: list[dict],
    frozen_diameters: dict[str, float] | None = None,
) -> str:
    """Draw one option's map and save it to `path`. Returns `path`.

    `baseline_diameters` is the cheapest design's diameters (None for the cheapest
    option itself, which has nothing to compare against). `regions` are the
    clustered problem areas from `optimisation.spatial.deficient_regions`.
    `frozen_diameters` are pipes EXCLUDED from optimisation (kept at their .inp
    diameter); they are drawn light-grey dashed so the network still reads whole.
    """

    fig, ax = plt.subplots(figsize=(8, 7))

    frozen_diameters = frozen_diameters or {}
    dvals = list(diameters.values()) + list(frozen_diameters.values())
    dmin, dmax = (min(dvals), max(dvals)) if dvals else (0.0, 1.0)

    # 1) pipes (drawn first, underneath the nodes)
    for pid, (a, b) in endpoints.items():
        if a not in coords or b not in coords:
            continue
        if pid in diameters:  # an optimised pipe: coloured by change vs cheapest
            baseline = baseline_diameters.get(pid) if baseline_diameters else None
            color, lw = _pipe_style(diameters[pid], baseline, dmin, dmax)
            linestyle = "-"
        elif pid in frozen_diameters:  # excluded/frozen pipe: light-grey dashed
            _, lw = _pipe_style(frozen_diameters[pid], None, dmin, dmax)
            color, linestyle = "0.8", (0, (4, 2))
        else:
            continue
        (xa, ya), (xb, yb) = coords[a], coords[b]
        ax.plot([xa, xb], [ya, yb], color=color, lw=lw, ls=linestyle, zorder=1, solid_capstyle="round")

    # 2) problem-region hulls + compass labels
    for region in regions:
        pts = np.array([coords[n] for n in region["nodes"] if n in coords], dtype=float)
        if ConvexHull is not None and len(pts) >= 3:
            try:
                hull = ConvexHull(pts)
                ax.add_patch(
                    Polygon(pts[hull.vertices], closed=True, facecolor="tab:red", alpha=0.12,
                            edgecolor="tab:red", lw=1.0, zorder=0)
                )
            except Exception:  # pragma: no cover - collinear points etc.
                pass
        cx, cy = region["centroid"]
        ax.annotate(region["region"], (cx, cy), color="tab:red", fontsize=9, fontweight="bold",
                    ha="center", va="center", zorder=5)

    # 3) demand nodes: nodes that meet the goal are solid green; deficient nodes are
    #    a light-yellow (just short) -> red (worst) gradient, so the map shows *how
    #    far* below goal each shortfall is. Surplus above goal is not distinguished.
    plotted = [n for n in junction_pressures if n in coords]
    if plotted and goal is not None:
        deficient = [n for n in plotted if junction_pressures[n] < goal]
        met = [n for n in plotted if junction_pressures[n] >= goal]
        if deficient:
            deficits = [junction_pressures[n] - goal for n in deficient]  # negative
            norm = Normalize(vmin=min(deficits), vmax=0.0)
            cmap = plt.get_cmap("YlOrRd_r")  # worst deficit = red, just-short = light yellow
            scatter = ax.scatter(
                [coords[n][0] for n in deficient], [coords[n][1] for n in deficient],
                c=deficits, cmap=cmap, norm=norm, s=34, edgecolors="black", linewidths=0.4, zorder=3
            )
            # Label each deficient node with its deficit (m), so the exact shortfall
            # is readable, not just inferred from colour.
            for node_id, deficit in zip(deficient, deficits):
                ax.annotate(
                    f"{deficit:.1f}", coords[node_id], textcoords="offset points", xytext=(0, 6),
                    ha="center", va="bottom", fontsize=6, color="black", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.1", facecolor="white", alpha=0.6, linewidth=0),
                )
            cbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("pressure deficit (m)", fontsize=8)
            cbar.ax.tick_params(labelsize=7)
        if met:
            ax.scatter(
                [coords[n][0] for n in met], [coords[n][1] for n in met],
                c="tab:green", s=34, edgecolors="black", linewidths=0.4, zorder=3
            )
    elif plotted:  # no goal: fall back to a raw-pressure spectrum
        values = [junction_pressures[n] for n in plotted]
        scatter = ax.scatter(
            [coords[n][0] for n in plotted], [coords[n][1] for n in plotted],
            c=values, cmap=plt.get_cmap("viridis"), norm=Normalize(min(values), max(values)),
            s=34, edgecolors="black", linewidths=0.4, zorder=3
        )
        cbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("pressure (m)", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

    # 4) sources
    for source in sources:
        if source in coords:
            ax.scatter(*coords[source], marker="s", s=130, c="black", zorder=4)

    ax.set_title(title, fontsize=11)
    ax.set_aspect("equal")
    ax.axis("off")
    _add_legend(ax, baseline_diameters is not None, goal is not None, bool(frozen_diameters))

    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
