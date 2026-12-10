"""Audit trail logging helpers."""

import json
from datetime import datetime, timezone
from pathlib import Path

from schemas.audit import AuditTrail, RelaxationEvent, RetryEvent, RouterDecision
from utils import usage


class AuditLogger:
    """Accumulates retry/router/relaxation events for a single optimization
    session and produces a finalized AuditTrail."""

    def __init__(self, session_id: str, nl_input: str, constraint_object: dict):
        self.session_id = session_id
        self.nl_input = nl_input
        self.constraint_object = constraint_object
        self.retry_events: list[RetryEvent] = []
        self.router_decisions: list[RouterDecision] = []
        self.relaxations: list[RelaxationEvent] = []
        self.explanation = ""
        self.selection: dict = {}
        self.iterations = 0
        # Stays "incomplete" unless a mode explicitly records why it stopped, so an
        # interrupted run (saved from a finally block) is never mistaken for a
        # deliberate accept.
        self.termination: dict = {"reason": "incomplete"}
        self.iterations_trace: list[dict] = []

    def set_explanation(self, explanation: str) -> None:
        self.explanation = explanation

    def set_selection(self, selection: dict) -> None:
        self.selection = selection

    def log_iteration(self, iteration: int, route: str | None = None, **state) -> None:
        """Record one orchestration iteration (both modes). `state` carries the
        per-iteration numbers - robustness, feasibility, cumulative token spend -
        so the cost of an iteration is the diff against the previous row."""

        self.iterations_trace.append({"iteration": iteration, "route": route, **state})

    def set_termination(self, reason: str, **details) -> None:
        """Record WHY the orchestration loop stopped. `reason` is one of
        accepted_on_merit / budget_exhausted / incomplete; `details` carries the
        supporting numbers (iteration, robustness_score, ...)."""

        self.termination = {"reason": reason, **details}

    def log_retry(self, reason: str, iteration: int, algo_params: dict, violation_summary: str) -> None:
        self.retry_events.append(
            RetryEvent(
                reason=reason,
                iteration=iteration,
                algo_params=algo_params,
                violation_summary=violation_summary,
                timestamp=datetime.now(timezone.utc),
            )
        )

    def log_router_decision(
        self, iteration: int, route: str, rationale: str, reasoning: str = "", state_summary: dict | None = None
    ) -> None:
        self.router_decisions.append(
            RouterDecision(
                iteration=iteration,
                route=route,
                rationale=rationale,
                reasoning=reasoning,
                state_summary=state_summary or {},
                timestamp=datetime.now(timezone.utc),
            )
        )

    def log_relaxation(
        self, iteration: int, constraint_id: str, old_value: float, new_value: float, rationale: str
    ) -> None:
        self.relaxations.append(
            RelaxationEvent(
                iteration=iteration,
                constraint_id=constraint_id,
                old_value=old_value,
                new_value=new_value,
                rationale=rationale,
                timestamp=datetime.now(timezone.utc),
            )
        )

    def finalize(
        self,
        final_algorithm: str = "",
        final_params: dict | None = None,
        total_iterations: int = 0,
        orchestrator_mode: str = "fixed",
    ) -> AuditTrail:
        """Produce the AuditTrail. Arguments default so a partial/interrupted run
        can still be finalized (best-effort). LLM usage is read from utils.usage,
        which the orchestrator resets at the start of the run."""

        return AuditTrail(
            session_id=self.session_id,
            nl_input=self.nl_input,
            constraint_object=self.constraint_object,
            retry_events=self.retry_events,
            router_decisions=self.router_decisions,
            relaxations=self.relaxations,
            orchestrator_mode=orchestrator_mode,
            final_algorithm=final_algorithm,
            final_params=final_params or {},
            total_iterations=total_iterations,
            explanation=self.explanation,
            selection=self.selection,
            llm_calls=usage.snapshot(),
            usage_summary=usage.summary(),
            termination=self.termination,
            iterations_trace=self.iterations_trace,
        )

    def save(self, path: str | Path, **finalize_kwargs) -> Path:
        """Write the (best-effort) finalized trail to `path` as JSON. Safe to call
        from a finally block so an interrupted run still leaves an audit trail."""

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.finalize(**finalize_kwargs).model_dump_json(indent=2), encoding="utf-8")
        return path
