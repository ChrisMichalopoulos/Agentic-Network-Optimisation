"""Deterministic segmentation of a network's problem areas into regions.

A *region* is a **connected pocket of below-target nodes**: two deficient nodes
belong to the same region when a pipe joins them and both are deficient, so the
healthy (at-or-above-target) nodes - being excluded - form the borders that
separate one pocket from another. Each connected component of the deficient
sub-graph is one region; regions are numbered "Region 1..N" by size (most nodes
first). This is the physically meaningful notion of a low-pressure area (a
contiguous part of the network), computed from the pipe graph rather than from raw
coordinates. Every figure here is computed, never LLM-generated.
"""

import numpy as np


def nearest_source_distance(point: tuple[float, float], source_coords: list[tuple[float, float]]) -> float | None:
    """Euclidean distance from `point` to the closest source (reservoir/tank).
    None when the network has no located source."""

    if not source_coords:
        return None
    return min(float(np.hypot(point[0] - sx, point[1] - sy)) for sx, sy in source_coords)


def _connected_components(nodes: set[str], endpoints: dict[str, tuple[str, str]]) -> list[list[str]]:
    """Connected components of `nodes` under the sub-graph of pipes whose BOTH
    ends are in `nodes` (union-find). Healthy nodes are excluded, so they act as
    borders between pockets."""

    parent = {n: n for n in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b in endpoints.values():
        if a in nodes and b in nodes:
            union(a, b)

    components: dict[str, list[str]] = {}
    for n in nodes:
        components.setdefault(find(n), []).append(n)
    return list(components.values())


def deficient_regions(
    deficient_pressures: dict[str, float],
    endpoints: dict[str, tuple[str, str]],
    coords: dict[str, tuple[float, float]] | None = None,
    sources: list[str] | None = None,
) -> list[dict]:
    """Segment the below-target nodes into connected pockets ("Region 1..N").

    Returns one entry per region, ordered by size (most nodes first; ties broken by
    the worse pocket)::

        {"region": "Region k", "nodes", "n_nodes",
         "worst_node", "worst_pressure",
         "centroid"?, "mean_distance_from_source"?}   # only when coords/sources given

    `endpoints` is the pipe graph (`get_network_geometry`); `coords`/`sources` are
    optional and only add the geometric fields (centroid for map placement, mean
    distance from the source). Empty when nothing is deficient.
    """

    nodes = set(deficient_pressures)
    if not nodes:
        return []

    components = _connected_components(nodes, endpoints)
    # Region 1 = largest pocket; ties broken by the deeper (worse) pocket.
    components.sort(key=lambda m: (-len(m), min(deficient_pressures[x] for x in m)))

    source_coords = [coords[s] for s in (sources or []) if coords and s in coords] if coords else []

    regions: list[dict] = []
    for i, members in enumerate(components, start=1):
        worst_node = min(members, key=lambda n: deficient_pressures[n])
        region: dict = {
            "region": f"Region {i}",
            "nodes": members,
            "n_nodes": len(members),
            "worst_node": worst_node,
            "worst_pressure": round(deficient_pressures[worst_node], 2),
        }
        if coords:
            points = [coords[m] for m in members if m in coords]
            if points:
                region["centroid"] = (
                    sum(x for x, _ in points) / len(points),
                    sum(y for _, y in points) / len(points),
                )
                if source_coords:
                    distances = [nearest_source_distance(p, source_coords) for p in points]
                    distances = [d for d in distances if d is not None]
                    region["mean_distance_from_source"] = (
                        round(sum(distances) / len(distances), 1) if distances else None
                    )
        regions.append(region)

    return regions


def pipes_touching(node_ids: list[str], pipe_ids: set[str], endpoints: dict[str, tuple[str, str]]) -> list[str]:
    """Which of `pipe_ids` have an endpoint among `node_ids` (i.e. feed the area)."""

    members = set(node_ids)
    touching = [pid for pid in pipe_ids if pid in endpoints and (endpoints[pid][0] in members or endpoints[pid][1] in members)]
    return sorted(touching)
