from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from optimisation.parameters import is_known_parameter, known_parameters


class HardConstraint(BaseModel):
    parameter: str          # must be a key in optimisation.parameters.PARAMETER_REGISTRY
    operator: Literal[">=", "<=", "==", "!="]
    value: float
    unit: str                # e.g. "m", "m/s", "mg/L"
    node_or_pipe: Optional[str] = None  # specific node/pipe ID or None for global

    @field_validator("parameter")
    @classmethod
    def parameter_must_be_known(cls, v: str) -> str:
        if not is_known_parameter(v):
            raise ValueError(f"Unknown parameter '{v}'. Available parameters: {known_parameters()}")
        return v


class SoftConstraint(BaseModel):
    parameter: str
    target: float
    unit: str
    node_or_pipe: Optional[str] = None
    # NB: criterion importance is NOT stored here. It is derived from the user's
    # pairwise preferences via AHP (see PreferenceModel) and applied by the
    # Decision Agent's TOPSIS step.

    @field_validator("parameter")
    @classmethod
    def parameter_must_be_known(cls, v: str) -> str:
        if not is_known_parameter(v):
            raise ValueError(f"Unknown parameter '{v}'. Available parameters: {known_parameters()}")
        return v


class PairwiseJudgment(BaseModel):
    """One AHP comparison: criterion `a` is `intensity` times as important as `b`
    (Saaty scale: 1 equal, 3 moderate, 5 strong, 7 very strong, 9 extreme;
    fractions for the reverse)."""

    a: str
    b: str
    intensity: float


class PreferenceModel(BaseModel):
    """User preferences over the optimisation criteria, resolved via AHP.

    `comparisons` are the pairwise judgments (inferred by the Translation Agent);
    `weights` and `consistency_ratio` are filled deterministically by
    `optimisation.ahp`. The Decision Agent uses `weights` in TOPSIS.
    """

    criteria: list[str]
    comparisons: list[PairwiseJudgment] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)
    consistency_ratio: Optional[float] = None


class ConstraintObject(BaseModel):
    hard: list[HardConstraint]
    soft: list[SoftConstraint]
    network_file: str        # path to .inp file
    raw_nl_input: str         # original user text, for audit
    clarifications: list[dict] = Field(default_factory=list)  # [{"question": ..., "answer": ...}, ...]
    preferences: Optional[PreferenceModel] = None  # AHP-derived criteria weights
