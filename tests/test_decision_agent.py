"""Tests for the deterministic Decision Agent (TOPSIS + AHP weights)."""

from agents import decision_agent
from networks import NETWORKS
from schemas.constraint import ConstraintObject, HardConstraint, PreferenceModel, SoftConstraint
from schemas.solution import ParetoFront, Solution

# Two trade-off solutions (objectives are minimize-form, lower is better):
#  - cheap: great on cost, poor on pressure deviation
#  - tight: poor on cost, great on pressure deviation
_CHEAP = Solution(
    decision_variables={"p1": 304.8},
    objectives={"cost": 100.0, "pressure": 10.0},
    constraint_violations=[],
    feasible=True,
)
_TIGHT = Solution(
    decision_variables={"p1": 1016.0},
    objectives={"cost": 200.0, "pressure": 0.0},
    constraint_violations=[],
    feasible=True,
)


def _front() -> ParetoFront:
    return ParetoFront(solutions=[_CHEAP, _TIGHT], algorithm_used="NSGA-II", params_used={})


def _constraints(weights: dict | None) -> ConstraintObject:
    preferences = None
    if weights is not None:
        preferences = PreferenceModel(criteria=list(weights), weights=weights, consistency_ratio=0.0)
    return ConstraintObject(
        hard=[HardConstraint(parameter="pressure", operator=">=", value=20.0, unit="m", node_or_pipe=None)],
        soft=[SoftConstraint(parameter="cost", target=0.0, unit="EURO", node_or_pipe=None)],
        network_file=NETWORKS["hanoi"],
        raw_nl_input="...",
        preferences=preferences,
    )


def test_cost_weighted_preference_selects_cheap_solution():
    constraints = _constraints({"cost": 0.9, "pressure": 0.1})
    selected = decision_agent.run(_front(), constraints)
    assert selected is _CHEAP


def test_pressure_weighted_preference_selects_tight_solution():
    constraints = _constraints({"cost": 0.1, "pressure": 0.9})
    selected = decision_agent.run(_front(), constraints)
    assert selected is _TIGHT


def test_no_preferences_falls_back_to_equal_weights():
    selected = decision_agent.run(_front(), _constraints(None))
    assert selected in (_CHEAP, _TIGHT)  # deterministic equal-weight TOPSIS still returns one


# Three-solution front for the anchor suggestions (objectives minimize-form):
#  - over budget but most surplus, mid cost meets target exactly, cheap fails target
_OVERBUILT = Solution(
    decision_variables={"p1": 1016.0},
    objectives={"cost": 300.0, "pressure_deficit": -50.0},
    constraint_violations=[],
    feasible=True,
)
_AT_TARGET = Solution(
    decision_variables={"p1": 609.6},
    objectives={"cost": 200.0, "pressure_deficit": 0.0},
    constraint_violations=[],
    feasible=True,
)
_SHORT = Solution(
    decision_variables={"p1": 304.8},
    objectives={"cost": 100.0, "pressure_deficit": 40.0},
    constraint_violations=["pressure deficit 40 across 1 node(s)"],
    feasible=False,
)


def _anchor_front() -> ParetoFront:
    return ParetoFront(solutions=[_OVERBUILT, _AT_TARGET, _SHORT], algorithm_used="NSGA-II", params_used={})


def test_recommend_surfaces_labelled_anchor_solutions():
    recs = decision_agent.recommend(_anchor_front())
    by_label = {label: r for r in recs for label in r.labels}

    # Cheapest feasible: cheapest among feasible (SHORT is infeasible) -> AT_TARGET.
    assert by_label["Cheapest feasible"].solution is _AT_TARGET
    # Cheapest at target: cheapest with deficit <= 0 -> AT_TARGET (SHORT has +40).
    assert by_label["Cheapest at target"].solution is _AT_TARGET
    # Best compliance: lowest pressure_deficit (most surplus) -> OVERBUILT.
    assert by_label["Best compliance"].solution is _OVERBUILT


def test_recommend_deduplicates_coinciding_anchors():
    recs = decision_agent.recommend(_anchor_front())
    # AT_TARGET is both 'Cheapest feasible' and 'Cheapest at target' -> one entry, merged labels.
    at_target_recs = [r for r in recs if r.solution is _AT_TARGET]
    assert len(at_target_recs) == 1
    assert {"Cheapest feasible", "Cheapest at target"} <= set(at_target_recs[0].labels)


def test_recommend_empty_front_returns_nothing():
    assert decision_agent.recommend(ParetoFront(solutions=[], algorithm_used="GA", params_used={})) == []


def _solution(cost: float, deficit: float, feasible: bool = True) -> Solution:
    return Solution(
        decision_variables={"p1": 304.8},
        objectives={"cost": cost, "pressure_deficit": deficit},
        constraint_violations=[],
        feasible=feasible,
    )


def test_topsis_handles_deficit_straddling_zero():
    """pressure_deficit spans surplus(<0)/met(0)/deficit(>0); weighting it heavily
    must select the best-pressure (most negative) solution, not crash."""

    front = ParetoFront(
        solutions=[_solution(100.0, 40.0), _solution(120.0, 0.0), _solution(140.0, -30.0)],
        algorithm_used="NSGA-II",
        params_used={},
    )
    selected = decision_agent.run(front, _constraints({"cost": 0.1, "pressure_deficit": 0.9}))
    assert selected.objectives["pressure_deficit"] == -30.0  # most surplus wins under pressure weight


def test_cluster_recommend_returns_k_ordered_zones():
    """Clustering suggestions: k representative zones, ordered cheap -> dear,
    spanning cost-optimized to performance-optimized. Deterministic."""

    solutions = [_solution(2.0e6 + i * 2.0e5, 8000.0 - i * 260.0) for i in range(30)]
    front = ParetoFront(solutions=solutions, algorithm_used="NSGA-II", params_used={})

    recs = decision_agent.cluster_recommend(front, k=3)
    assert len(recs) == 3
    costs = [r.solution.objectives["cost"] for r in recs]
    deficits = [r.solution.objectives["pressure_deficit"] for r in recs]
    assert costs == sorted(costs)  # cost-optimized first
    assert deficits[0] > deficits[-1]  # ... and best pressure last
    assert recs[0].labels == ["Cost-optimized zone"]
    assert recs[-1].labels == ["Performance-optimized zone"]

    # Deterministic (agglomerative Ward has no random init).
    again = decision_agent.cluster_recommend(front, k=3)
    assert [r.solution.objectives for r in again] == [r.solution.objectives for r in recs]


def test_suggest_combines_zones_and_objective_extremes():
    """The presented set = k clustered zones + the min/max of every objective,
    merged/deduplicated and ordered by cost."""

    solutions = [_solution(2.0e6 + i * 2.0e5, 8000.0 - i * 260.0) for i in range(30)]
    front = ParetoFront(solutions=solutions, algorithm_used="NSGA-II", params_used={})

    recs = decision_agent.suggest(front, k=3)
    costs = [r.solution.objectives["cost"] for r in recs]
    assert costs == sorted(costs)  # ordered by cost

    all_labels = {label for r in recs for label in r.labels}
    # the three zones...
    assert {"Cost-optimized zone", "Balanced zone", "Performance-optimized zone"} <= all_labels
    # ...plus the per-objective extremes (min/max of cost and pressure_deficit)
    assert {"Lowest cost", "Highest cost", "Lowest pressure_deficit", "Highest pressure_deficit"} <= all_labels

    # the cheapest solution carries both 'Lowest cost' and 'Highest pressure_deficit'
    cheapest = min(solutions, key=lambda s: s.objectives["cost"])
    cheapest_rec = next(r for r in recs if r.solution.objectives == cheapest.objectives)
    assert {"Lowest cost", "Highest pressure_deficit"} <= set(cheapest_rec.labels)


def test_cluster_recommend_handles_k_larger_than_front():
    front = ParetoFront(
        solutions=[_solution(100.0, 10.0), _solution(200.0, 0.0)], algorithm_used="GA", params_used={}
    )
    recs = decision_agent.cluster_recommend(front, k=5)
    assert len(recs) == 2  # capped at the number of solutions, no crash/warning


def test_topsis_handles_all_zero_objective_column():
    """An objective that is identical (all zero) across the front can't
    discriminate; the other objective decides and nothing divides by zero."""

    front = ParetoFront(
        solutions=[_solution(100.0, 0.0), _solution(200.0, 0.0)],
        algorithm_used="NSGA-II",
        params_used={},
    )
    selected = decision_agent.run(front, _constraints(None))  # equal weights
    assert selected.objectives["cost"] == 100.0  # cheaper one wins; no crash


# --- choose(): user picks from the explained options, recommendation pre-selected ---


def test_choose_non_interactive_returns_topsis_recommendation():
    """With no ask_user (CLI / experiments / tests), choose() auto-accepts the
    TOPSIS recommendation and records it as an 'auto' selection."""

    front = _anchor_front()
    selected, meta = decision_agent.choose(front, _constraints(None), ask_user=None)

    options = decision_agent.suggest(front)
    rec = options[decision_agent.recommended_index(options, _constraints(None))]
    assert selected is rec.solution
    assert meta["source"] == "auto"
    assert meta["followed_recommendation"] is True
    assert meta["chosen_labels"] == rec.labels


def test_choose_honours_explicit_user_pick():
    front = _anchor_front()
    options = decision_agent.suggest(front)

    def ask_user(_prompt: str) -> str:
        return "2"  # pick the second listed option

    selected, meta = decision_agent.choose(front, _constraints(None), ask_user=ask_user)
    assert selected is options[1].solution
    assert meta["source"] == "user"
    assert meta["chosen_labels"] == options[1].labels
    assert meta["recommended_labels"] == options[decision_agent.recommended_index(options, _constraints(None))].labels


def test_choose_blank_or_invalid_reply_falls_back_to_recommendation():
    front = _anchor_front()
    options = decision_agent.suggest(front)
    recommended = options[decision_agent.recommended_index(options, _constraints(None))]

    for reply in ("", "   ", "banana", "99"):
        selected, meta = decision_agent.choose(front, _constraints(None), ask_user=lambda _p, r=reply: r)
        assert selected is recommended.solution
        assert meta["followed_recommendation"] is True


def test_recommended_index_is_one_of_the_options():
    front = _anchor_front()
    options = decision_agent.suggest(front)
    idx = decision_agent.recommended_index(options, _constraints(None))
    assert 0 <= idx < len(options)
