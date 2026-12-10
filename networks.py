"""Registry of available EPANET network (.inp) files.

Add new benchmark networks here as they are placed in benchmarks/, then
select the active one via NETWORKS.NETWORK in config.py.
"""

from pathlib import Path

BENCHMARKS_DIR = Path(__file__).parent / "benchmarks"

NETWORKS = {
    "hanoi": str(BENCHMARKS_DIR / "hanoi.inp"),
    "balerma": str(BENCHMARKS_DIR / "Balerma.inp"),
    # The original Net3.inp is in US customary units (GPM/inches/PSI); this
    # system's diameter catalog and constraint units are metric (mm/m)
    # throughout, so it must be a converted, metric copy - not the original -
    # or every diameter/pressure value is silently misinterpreted.
    "net3": str(BENCHMARKS_DIR / "Net3_LPS.inp"),
}


def resolve_network(name_or_path: str) -> str:
    """Resolve a network name (a key in NETWORKS) to its file path.

    If the given value is not a known network name, it is returned
    unchanged (treated as a direct file path).
    """

    return NETWORKS.get(name_or_path, name_or_path)


# Pipes to EXCLUDE from optimisation, per network. An excluded pipe is frozen at
# the diameter it has in that network's .inp file - the optimiser never resizes it
# and it is not a decision variable - so every listed ID must EXACTLY match a pipe
# ID in the .inp. Empty list = size every pipe. Fill these per network as needed.
EXCLUDED_PIPES: dict[str, list[str]] = {
    "hanoi": [],
    "net3": ["20", "40","50"],
    "balerma": ["5", "298", "324", "325", "414", "415", "416", "417", "418"],
}


# Nodes to EXCLUDE from NETWORK-WIDE constraints and objectives, per network.
# Some demand nodes cannot be served by pipe resizing at all - they sit above the
# hydraulic grade line of their source, so no diameter makes them compliant. Left
# in, they make every network-wide pressure requirement infeasible and, worse, drag
# the objective toward an unreachable target: on Net3 four such nodes (10, 40, 50,
# 20, which top out at 1.1-8.8 m with every pipe at the largest diameter) cap the
# whole 92-junction network at 1.08 m, against 27.02 m for the other 88.
# A utility would address these by other means (booster pump, PRV re-setting, a new
# main) - none of which is in this optimiser's action space of pipe sizing.
# They are still simulated and still drawn on the maps; they are only removed from
# the constraint/objective view. A node named EXPLICITLY in a constraint
# (node_or_pipe) is always honoured, exclusion or not.
EXCLUDED_NODES: dict[str, list[str]] = {
    "hanoi": [],
    "net3": ["10", "40", "50", "20"],
    "balerma": [],
}


def excluded_nodes(name_or_path: str) -> list[str]:
    """Nodes omitted from network-wide constraints/objectives for a network."""

    if name_or_path in EXCLUDED_NODES:
        return list(EXCLUDED_NODES[name_or_path])
    for name, path in NETWORKS.items():
        if path == name_or_path:
            return list(EXCLUDED_NODES.get(name, []))
    return []


def excluded_pipes(name_or_path: str) -> list[str]:
    """Pipe IDs frozen at their .inp diameter for a network (given by name or path)."""

    if name_or_path in EXCLUDED_PIPES:
        return list(EXCLUDED_PIPES[name_or_path])
    for name, path in NETWORKS.items():  # a file path -> reverse-map to its network name
        if path == name_or_path:
            return list(EXCLUDED_PIPES.get(name, []))
    return []
