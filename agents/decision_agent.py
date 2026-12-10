"""Decision Agent: ParetoFront -> selected Solution.

Deterministic, no LLM involved. Uses TOPSIS (Technique for Order of
Preference by Similarity to Ideal Solution):
  1. Normalize the objective matrix
  2. Apply the criteria weights
  3. Compute distance to the ideal and anti-ideal solutions
  4. Select the solution with the highest closeness coefficient

The criteria weights come from AHP (`constraints.preferences.weights`, derived
deterministically in `optimisation.ahp` from the user's pairwise preference
judgments). When no preferences are supplied, all objectives are weighted
equally. All objectives are in minimize-form (cost + soft deviation-from-target),
so lower is better for every criterion.
"""

from typing import Callable

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from config import N_COMPROMISE_ZONES
from schemas.constraint import ConstraintObject
from schemas.solution import ParetoFront, Recommendation, Solution


def _soft_keys(objective_keys: list[str]) -> list[str]:
    """The deviation objectives (everything but cost). For these, <= 0 means the
    target is met everywhere (deficit gone), > 0 means some shortfall remains."""

    return [k for k in objective_keys if k != "cost"]


def _meets_targets(solution: Solution, soft_keys: list[str]) -> bool:
    return all(solution.objectives.get(k, 0.0) <= 0 for k in soft_keys)


def _minmax_normalize(matrix: np.ndarray) -> np.ndarray:
    """Min-max normalize each objective column to [0, 1] (0 = best, 1 = worst,
    since every objective is minimize-form). Sign-agnostic and zero-safe, so it
    behaves for deviation objectives like pressure_deficit that straddle zero
    (surplus < 0, met = 0, deficit > 0). A constant column (no spread) maps to 0
    everywhere - that criterion simply can't discriminate, which is correct."""

    mins = matrix.min(axis=0)
    maxs = matrix.max(axis=0)
    span = np.where(maxs > mins, maxs - mins, 1.0)
    return (matrix - mins) / span


def _knee(solutions: list[Solution], objective_keys: list[str]) -> Solution:
    """The diminishing-returns elbow: normalize every objective across the front,
    then pick the solution closest to the ideal point (all-zeros). Preference-
    free, so it's the natural 'balanced' compromise."""

    matrix = np.array([[s.objectives[k] for k in objective_keys] for s in solutions], dtype=float)
    distances = np.linalg.norm(_minmax_normalize(matrix), axis=1)
    return solutions[int(np.argmin(distances))]


def recommend(pareto_front: ParetoFront, constraints: ConstraintObject | None = None) -> list[Recommendation]:
    """Suggest a few decision-relevant anchor solutions (deterministic, no LLM):
    the corners and the compromise, each labelled with why it stands out. Several
    labels can collapse onto the same solution (deduplicated), which is itself
    informative (e.g. the cheapest feasible solution IS the cheapest at target
    when the target is a hard constraint)."""

    solutions = pareto_front.solutions
    if not solutions:
        return []

    objective_keys = list(solutions[0].objectives.keys())
    soft_keys = _soft_keys(objective_keys)
    feasible = [s for s in solutions if s.feasible]
    at_target = [s for s in solutions if _meets_targets(s, soft_keys)] if soft_keys else []

    # (label, rationale, solution-or-None). None entries are skipped.
    candidates: list[tuple[str, str, Solution | None]] = [
        (
            "Cheapest feasible",
            "lowest cost among solutions meeting all hard constraints",
            min(feasible, key=lambda s: s.objectives["cost"]) if feasible else None,
        ),
        (
            "Cheapest at target",
            "lowest cost while every demand node meets the soft target (deficit <= 0)",
            min(at_target, key=lambda s: s.objectives["cost"]) if at_target else None,
        ),
        (
            "Best compliance",
            "best service - the most pressure headroom / least shortfall",
            min(solutions, key=lambda s: sum(s.objectives.get(k, 0.0) for k in soft_keys)) if soft_keys else None,
        ),
        (
            "Balanced knee",
            "the diminishing-returns compromise (closest to the ideal point)",
            _knee(feasible or solutions, objective_keys),
        ),
    ]

    # Deduplicate by the underlying solution: identical picks merge their labels.
    recommendations: list[Recommendation] = []
    by_key: dict[tuple, Recommendation] = {}
    for label, rationale, solution in candidates:
        if solution is None:
            continue
        key = tuple(sorted(solution.objectives.items()))
        if key in by_key:
            by_key[key].labels.append(label)
        else:
            rec = Recommendation(labels=[label], rationale=rationale, solution=solution)
            by_key[key] = rec
            recommendations.append(rec)

    return recommendations


def _cluster_labels(normalized: np.ndarray, k: int) -> np.ndarray:
    """Partition the (normalized) front into k groups with deterministic
    agglomerative (Ward) clustering; returns a 0-based cluster id per row. Ward
    has no random initialization, so the suggestions stay reproducible."""

    n = len(normalized)
    if k <= 1 or n <= 1:
        return np.zeros(n, dtype=int)
    if k >= n:
        return np.arange(n, dtype=int)  # each point is its own zone; avoids a degenerate linkage
    return fcluster(linkage(normalized, method="ward"), t=k, criterion="maxclust") - 1


def _zone_label(rank: int, n_zones: int, soft_keys: list[str]) -> tuple[str, str]:
    """Name a zone by its position along cost (zones are pre-sorted cheap->dear).

    The endpoints are always cost-/performance-optimized. Middle zones get a UNIQUE
    label: a lone middle zone is just "Balanced zone", but when there are several
    they are NUMBERED from the cheap end - "Balanced zone 1" is the cheapest
    compromise, higher numbers cost more - so the order (and which is closer to the
    cost end) is unambiguous. General for any number of zones."""

    performance = " / ".join(soft_keys) or "performance"
    if rank == 0:
        return "Cost-optimized zone", "the cheapest compromise region of the front"
    if rank == n_zones - 1:
        return "Performance-optimized zone", f"the best-{performance} region of the front"

    n_middle = n_zones - 2
    if n_middle == 1:
        return "Balanced zone", "a middle-ground compromise region of the front"
    return (
        f"Balanced zone {rank}/{n_middle}",  # rank runs 1..n_middle over the middle zones, cheap -> dear
        f"middle-ground compromise {rank} of {n_middle}, numbered from the cheap end "
        f"(1 = cheapest, {n_middle} = costliest)",
    )


def cluster_recommend(pareto_front: ParetoFront, k: int = 3) -> list[Recommendation]:
    """Suggest k representative solutions, one per 'compromise zone'.

    Deterministic and preference-free: the front is min-max normalized, split into
    k zones by agglomerative clustering, and each zone's KNEE (the member closest
    to that zone's own ideal point) is chosen. Zones are labelled by their
    position along cost, so the suggestions read cost-optimized -> balanced ->
    performance-optimized. Complements the semantic anchors from recommend()."""

    solutions = pareto_front.solutions
    if not solutions:
        return []

    objective_keys = list(solutions[0].objectives.keys())
    soft_keys = _soft_keys(objective_keys)
    cost_idx = objective_keys.index("cost") if "cost" in objective_keys else 0

    matrix = np.array([[s.objectives[x] for x in objective_keys] for s in solutions], dtype=float)
    normalized = _minmax_normalize(matrix)

    k = max(1, min(k, len(solutions)))
    labels = _cluster_labels(normalized, k)

    # One knee per non-empty cluster: the member closest to that cluster's ideal.
    representatives: list[int] = []
    for cluster_id in range(int(labels.max()) + 1):
        members = np.where(labels == cluster_id)[0]
        if len(members) == 0:
            continue
        cluster_ideal = normalized[members].min(axis=0)
        distances = np.linalg.norm(normalized[members] - cluster_ideal, axis=1)
        representatives.append(int(members[int(np.argmin(distances))]))

    # Order zones cheap -> dear so the labels read cost -> performance.
    representatives.sort(key=lambda i: matrix[i, cost_idx])

    recommendations: list[Recommendation] = []
    for rank, i in enumerate(representatives):
        label, rationale = _zone_label(rank, len(representatives), soft_keys)
        recommendations.append(Recommendation(labels=[label], rationale=rationale, solution=solutions[i]))
    return recommendations


def _merge(recommendations: list[Recommendation]) -> list[Recommendation]:
    """Concatenate recommendation lists, merging entries that point at the same
    solution (identical objectives) into one with the union of their labels;
    input order is preserved."""

    merged: list[Recommendation] = []
    by_key: dict[tuple, Recommendation] = {}
    for rec in recommendations:
        key = tuple(sorted(rec.solution.objectives.items()))
        if key in by_key:
            for label in rec.labels:
                if label not in by_key[key].labels:
                    by_key[key].labels.append(label)
        else:
            copy = Recommendation(labels=list(rec.labels), rationale=rec.rationale, solution=rec.solution)
            by_key[key] = copy
            merged.append(copy)
    return merged


def objective_extremes(pareto_front: ParetoFront) -> list[Recommendation]:
    """The two extreme solutions for every objective: the min and the max on each
    criterion - the points that bracket the achievable range. Deduplicated, so on
    a bi-objective front these collapse onto the two Pareto corners (each carrying
    both of its extreme labels)."""

    solutions = pareto_front.solutions
    if not solutions:
        return []

    objective_keys = list(solutions[0].objectives.keys())
    recs: list[Recommendation] = []
    for key in objective_keys:
        lowest = min(solutions, key=lambda s: s.objectives[key])
        highest = max(solutions, key=lambda s: s.objectives[key])
        recs.append(Recommendation(labels=[f"Lowest {key}"], rationale=f"the minimum achievable {key}", solution=lowest))
        recs.append(Recommendation(labels=[f"Highest {key}"], rationale=f"the maximum achievable {key}", solution=highest))
    return _merge(recs)


def suggest(pareto_front: ParetoFront, k: int = N_COMPROMISE_ZONES) -> list[Recommendation]:
    """The set the agent presents: k clustered compromise zones PLUS the extreme
    (min/max) solution for every objective, merged/deduplicated and ordered by
    cost. Deterministic and preference-free. `k` defaults to config.N_COMPROMISE_ZONES
    (so the presented count is up to k + the objective corners, e.g. 4 + 2 = 6)."""

    solutions = pareto_front.solutions
    if not solutions:
        return []

    objectives = solutions[0].objectives
    cost_key = "cost" if "cost" in objectives else next(iter(objectives))
    combined = _merge(cluster_recommend(pareto_front, k) + objective_extremes(pareto_front))
    combined.sort(key=lambda r: r.solution.objectives[cost_key])
    return combined


def _objective_weights(objective_keys: list[str], constraints: ConstraintObject | None) -> np.ndarray:
    """AHP weights mapped onto the objective order, or equal weights as fallback."""

    preferences = getattr(constraints, "preferences", None) if constraints else None
    if preferences and preferences.weights:
        weights = np.array([preferences.weights.get(key, 0.0) for key in objective_keys], dtype=float)
        if weights.sum() > 0:
            return weights / weights.sum()

    return np.full(len(objective_keys), 1.0 / len(objective_keys))


def _topsis_closeness(
    solutions: list[Solution], objective_keys: list[str], constraints: ConstraintObject | None
) -> np.ndarray:
    """TOPSIS closeness coefficient per solution (higher = better compromise).

    1. min-max normalize (0=best, 1=worst; sign-agnostic, zero-safe so deviation
       objectives that straddle zero are handled), 2. apply the AHP criteria
       weights (equal when no preferences), 3. distance to ideal/anti-ideal,
       4. closeness = d_anti / (d_ideal + d_anti). Shared by run() and the
       recommendation over the presented options."""

    matrix = np.array([[s.objectives[k] for k in objective_keys] for s in solutions], dtype=float)
    weighted = _minmax_normalize(matrix) * _objective_weights(objective_keys, constraints)

    ideal = weighted.min(axis=0)
    anti_ideal = weighted.max(axis=0)
    dist_to_ideal = np.linalg.norm(weighted - ideal, axis=1)
    dist_to_anti_ideal = np.linalg.norm(weighted - anti_ideal, axis=1)

    denom = dist_to_ideal + dist_to_anti_ideal
    denom[denom == 0] = 1.0
    return dist_to_anti_ideal / denom


def run(pareto_front: ParetoFront, constraints: ConstraintObject | None = None) -> Solution:
    """Select a single solution from the Pareto front via TOPSIS.

    Lower objective values are assumed to be better (cost, energy, etc.).
    """

    solutions = [s for s in pareto_front.solutions if s.feasible]
    if not solutions:
        solutions = pareto_front.solutions

    if len(solutions) == 1:
        return solutions[0]

    objective_keys = list(solutions[0].objectives.keys())
    closeness = _topsis_closeness(solutions, objective_keys, constraints)
    return solutions[int(np.argmax(closeness))]


def recommended_index(options: list[Recommendation], constraints: ConstraintObject | None = None) -> int:
    """Which of the presented anchor options TOPSIS ranks best (the recommendation
    the user sees pre-selected). Scored over the options only, so the recommended
    option is always one of the ones being shown."""

    if len(options) <= 1:
        return 0
    objective_keys = list(options[0].solution.objectives.keys())
    closeness = _topsis_closeness([o.solution for o in options], objective_keys, constraints)
    return int(np.argmax(closeness))


def _selection_meta(options: list[Recommendation], chosen: int, recommended: int, source: str) -> dict:
    return {
        "source": source,  # "user" (chose interactively) | "auto" (non-interactive fallback)
        "chosen_labels": list(options[chosen].labels),
        "chosen_objectives": dict(options[chosen].solution.objectives),
        "recommended_labels": list(options[recommended].labels),
        "followed_recommendation": chosen == recommended,
    }


def _render_choice_prompt(options: list[Recommendation], recommended: int) -> str:
    objective_keys = list(options[0].solution.objectives.keys())
    lines = [
        "**Which design would you like to use?**",
        "",
        f"Reply with a number (1-{len(options)}), or press Enter to accept the recommended option.",
        "",
    ]
    for i, opt in enumerate(options):
        objs = ", ".join(f"{k} {opt.solution.objectives[k]:,.2f}" for k in objective_keys)
        mark = "  **(recommended)**" if i == recommended else ""
        lines.append(f"{i + 1}. **{' / '.join(opt.labels)}** - {objs}{mark}")
    return "\n".join(lines)


def _parse_choice(reply: str, n_options: int, default: int) -> int:
    """1-based reply -> 0-based index; blank or invalid input falls back to the
    recommended (default) option rather than erroring."""

    reply = (reply or "").strip()
    if not reply:
        return default
    try:
        index = int(reply) - 1
    except ValueError:
        return default
    return index if 0 <= index < n_options else default


def choose(
    pareto_front: ParetoFront,
    constraints: ConstraintObject | None = None,
    ask_user: Callable[[str], str] | None = None,
    on_reasoning: Callable[[str], None] = print,
) -> tuple[Solution, dict]:
    """Let the user pick the final design from the explained anchor options, with
    the TOPSIS recommendation pre-selected. Returns (chosen solution, selection
    metadata for the audit trail).

    Non-interactive (`ask_user is None`, e.g. the CLI / experiments / tests) falls
    back to the TOPSIS recommendation automatically, so those paths stay
    deterministic and unchanged."""

    options = suggest(pareto_front)
    if not options:
        # No anchors (empty front): defer to the plain TOPSIS pick.
        return run(pareto_front, constraints), {"source": "auto", "chosen_labels": [], "recommended_labels": []}

    recommended = recommended_index(options, constraints)
    if ask_user is None:
        return options[recommended].solution, _selection_meta(options, recommended, recommended, "auto")

    reply = ask_user(_render_choice_prompt(options, recommended))
    chosen = _parse_choice(reply, len(options), recommended)
    return options[chosen].solution, _selection_meta(options, chosen, recommended, "user")
