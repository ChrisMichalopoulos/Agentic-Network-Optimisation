from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class RetryEvent(BaseModel):
    reason: Literal["no_feasible_solution", "robustness_below_threshold"]
    iteration: int
    algo_params: dict
    violation_summary: str
    timestamp: datetime


class RouterDecision(BaseModel):
    """A single decision made by the agentic orchestrator's LLM router."""

    iteration: int
    route: Literal["relax", "adjust", "accept"]
    rationale: str                      # the router's own explanation of the choice
    reasoning: str = ""                 # visible chain-of-thought, if any
    state_summary: dict = Field(default_factory=dict)
    timestamp: datetime


class RelaxationEvent(BaseModel):
    """A single targeted constraint relaxation and its engineering rationale."""

    iteration: int
    constraint_id: str
    old_value: float
    new_value: float
    rationale: str
    timestamp: datetime


class AuditTrail(BaseModel):
    session_id: str
    nl_input: str
    constraint_object: dict
    retry_events: list[RetryEvent]
    router_decisions: list[RouterDecision] = Field(default_factory=list)
    relaxations: list[RelaxationEvent] = Field(default_factory=list)
    orchestrator_mode: str = "fixed"
    final_algorithm: str
    final_params: dict
    total_iterations: int
    explanation: str = ""               # Explainability Agent's narrative of the run + trade-offs
    selection: dict = Field(default_factory=dict)  # user's chosen option vs the TOPSIS recommendation
    llm_calls: list[dict] = Field(default_factory=list)  # one row per LLM call: agent, model, tokens, latency
    usage_summary: dict = Field(default_factory=dict)    # per-model + grand-total tokens/latency rollup
    # One row per orchestration iteration, recorded identically by BOTH modes, so
    # iteration counts and per-iteration cost are comparable across the agentic /
    # fixed ablation (the agentic router_decisions alone have no fixed-mode twin).
    iterations_trace: list[dict] = Field(default_factory=list)
    # Why the loop stopped - the field that makes `total_iterations` interpretable:
    # a run that stopped at 3 because the router was satisfied means something very
    # different from one that stopped at 3 because 3 was the cap.
    #   accepted_on_merit  - the router/loop accepted a solution on its own judgement
    #   budget_exhausted   - MAX_ITERATIONS was reached and accept was forced
    #   incomplete         - the run was interrupted or raised before terminating
    termination: dict = Field(default_factory=lambda: {"reason": "incomplete"})
