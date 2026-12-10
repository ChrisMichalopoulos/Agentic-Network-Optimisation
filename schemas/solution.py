from pydantic import BaseModel


class Solution(BaseModel):
    decision_variables: dict    # e.g. {"pump_speed_1": 0.8, "valve_setting_2": 0.5}
    objectives: dict             # e.g. {"cost": 1200.0, "energy": 340.0}
    constraint_violations: list[str]
    feasible: bool


class ParetoFront(BaseModel):
    solutions: list[Solution]
    algorithm_used: str
    params_used: dict


class RobustSolution(BaseModel):
    solution: Solution
    robustness_score: float      # 0.0-1.0
    scenarios_passed: int
    scenarios_total: int


class Recommendation(BaseModel):
    """A labelled, decision-relevant solution the Decision Agent suggests so the
    engineer sees concrete options (the corners + the compromise), not just one
    pick. Deterministic - several labels may point at the same solution."""

    labels: list[str]            # e.g. ["Cheapest at target", "Cheapest feasible"]
    rationale: str               # one-line explanation of why it stands out
    solution: Solution
