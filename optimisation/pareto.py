"""Pareto front utilities: crowding-distance based capping.

Large networks may produce 1000+ Pareto solutions; this caps
the front at config.MAX_PARETO_SOLUTIONS while preserving diversity (boundary
solutions and those in sparse regions of objective space are kept first).
"""

import numpy as np

from schemas.solution import ParetoFront


def crowding_distance(objective_matrix: np.ndarray) -> np.ndarray:
    """Standard NSGA-II crowding distance for each row of objective_matrix."""

    n_points, n_obj = objective_matrix.shape
    if n_points <= 2:
        return np.full(n_points, np.inf)

    distances = np.zeros(n_points)
    for m in range(n_obj):
        order = np.argsort(objective_matrix[:, m])
        f_min = objective_matrix[order[0], m]
        f_max = objective_matrix[order[-1], m]

        distances[order[0]] = np.inf
        distances[order[-1]] = np.inf

        if f_max == f_min:
            continue

        for i in range(1, n_points - 1):
            distances[order[i]] += (
                objective_matrix[order[i + 1], m] - objective_matrix[order[i - 1], m]
            ) / (f_max - f_min)

    return distances


def cap_front(front: ParetoFront, max_size: int, objective_order: list[str]) -> ParetoFront:
    """Return a copy of front with at most max_size solutions, spread evenly across it.

    Thinned by ITERATIVE truncation: drop the single most crowded solution, recompute
    crowding distances over what remains, repeat. This is how NSGA-II itself uses
    crowding distance - as a repeated local comparison during survival selection -
    and it preserves the objective extremes, whose distance is infinite.

    It must not be done as a one-shot "keep the top max_size by crowding distance",
    which is the opposite filter: it keeps whatever lies in the SPARSEST regions, so
    on any front that is unevenly sampled - all of them, since NSGA-II concentrates
    where the trade-off is steep - entire ranges are discarded. On the 200-solution
    Hanoi reference that put 23 of 50 retained designs in the cheapest cost decile
    and left the fifth decile empty. Hypervolume barely registers it (~2%, since the
    extremes dominate), but this front is what the Decision Agent draws its options
    from, so the engineer was shown a menu skewed to the cheap end with a hole in the
    middle.
    """

    if len(front.solutions) <= max_size:
        return front

    matrix = np.array([[s.objectives.get(name, 0.0) for name in objective_order] for s in front.solutions])
    keep = list(range(len(matrix)))
    while len(keep) > max_size:
        distances = crowding_distance(matrix[keep])
        keep.pop(int(np.argmin(distances)))  # the most crowded; extremes are inf
    keep_sorted = sorted(keep)

    return ParetoFront(
        solutions=[front.solutions[i] for i in keep_sorted],
        algorithm_used=front.algorithm_used,
        params_used=front.params_used,
    )
