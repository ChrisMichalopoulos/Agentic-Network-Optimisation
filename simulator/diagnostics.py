"""Deterministic baseline diagnosis of a network's current pressure situation.

This is what lets the Translation Agent *listen* to a stakeholder ("the north
part has low pressure") and ground the complaint in reality instead of guessing:
it runs the network as-is (the diameters in the .inp), finds where pressure is
actually lowest, and - reusing `optimisation.spatial` - clusters those nodes into
named geographic regions with a sense of *how low* they are versus the rest.
Every number here is computed, never LLM-generated; the agent only narrates it.
"""

import numpy as np

from networks import excluded_nodes
from optimisation import spatial
from simulator.epyt_runner import SimulationError, get_network_geometry, run_simulation

# Fraction of demand nodes treated as "the lowest-pressure area" when no explicit
# adequacy threshold has been given yet.
_LOW_QUANTILE = 0.25


def baseline_pressure_diagnosis(network_file: str, threshold: float | None = None) -> dict:
    """Simulate the network as-is and describe where pressure is worst.

    Returns::

        {"n_nodes", "min_pressure", "mean_pressure", "max_pressure",
         "worst_node": {"id", "pressure"},
         "threshold"?, "n_below_threshold"?,      # only when threshold given
         "low_pressure_cutoff"?,                   # only when no threshold
         "low_pressure_regions": [                 # compass-labelled clusters,
             {"region", "n_nodes", "worst_node", "worst_pressure",
              "mean_pressure", "mean_distance_from_source"} ]}

    Regions come from `spatial.deficient_regions` (worst region first). `threshold`
    is optional: with it, "low" means below that adequacy target; without it, the
    lowest quartile - a relative read the agent uses to say *how low* the area is.
    """

    try:
        sim = run_simulation(network_file)  # no decision vars -> the .inp's own diameters
    except SimulationError as exc:
        return {"solver": "failed", "error": str(exc)}

    # Nodes pipe sizing cannot serve (networks.EXCLUDED_NODES) are left out of the
    # diagnosis, exactly as the optimiser and validator leave them out - otherwise
    # they set the worst node / low-pressure areas and the agent would propose a
    # target the rest of the pipeline ignores. They are reported separately so the
    # agent can tell the user about them rather than silently hiding them.
    skip = set(excluded_nodes(network_file))
    pressures = {j: sim.pressures[j] for j in sim.junction_ids if j not in skip}
    if not pressures:
        return {"solver": "failed", "error": "no demand nodes"}

    values = list(pressures.values())
    worst_id = min(pressures, key=pressures.get)
    result: dict = {
        "n_nodes": len(pressures),
        "min_pressure": round(min(values), 2),
        "mean_pressure": round(float(np.mean(values)), 2),
        "max_pressure": round(max(values), 2),
        "worst_node": {"id": worst_id, "pressure": round(pressures[worst_id], 2)},
    }
    excluded = {j: round(sim.pressures[j], 2) for j in sim.junction_ids if j in skip}
    if excluded:
        result["excluded_nodes"] = {
            "pressures": excluded,
            "reason": "cannot be served by pipe resizing (above the source's hydraulic grade); "
            "excluded from network-wide constraints, objectives and this diagnosis",
        }

    # Which nodes count as "low": below the given adequacy threshold, or - when the
    # stakeholder hasn't named one yet - the lowest quartile (a relative read).
    if threshold is not None:
        low = {n: p for n, p in pressures.items() if p < threshold}
        result["threshold"] = threshold
        result["n_below_threshold"] = len(low)
    else:
        cutoff = float(np.quantile(values, _LOW_QUANTILE))
        low = {n: p for n, p in pressures.items() if p <= cutoff}
        result["low_pressure_cutoff"] = round(cutoff, 2)

    try:
        geometry = get_network_geometry(network_file)
    except SimulationError:
        geometry = None

    regions_out = []
    if geometry and geometry["coords"] and low:
        for region in spatial.deficient_regions(low, geometry["endpoints"], geometry["coords"], geometry["sources"]):
            member_pressures = [pressures[n] for n in region["nodes"]]
            regions_out.append(
                {
                    "region": region["region"],
                    "n_nodes": region["n_nodes"],
                    "worst_node": region["worst_node"],
                    "worst_pressure": region["worst_pressure"],
                    "mean_pressure": round(float(np.mean(member_pressures)), 2),
                    "mean_distance_from_source": region["mean_distance_from_source"],
                }
            )
    result["low_pressure_regions"] = regions_out

    return result
