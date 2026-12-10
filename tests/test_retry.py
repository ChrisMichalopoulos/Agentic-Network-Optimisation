"""Tests for constraint relaxation (utils/retry.py).

`reasoned_relaxation` calls an LLM `relax_constraint` tool; the call is mocked
via retry._call_llm so these tests run offline. They assert that the binding
constraint is targeted with the model's value+rationale, that hard constraints
are never dropped, and that invalid / failed relaxations fall back to the
deterministic heuristic.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

from config import MAX_RELAX_FRACTION, RELAX_HEADROOM, RELAX_STEP_FRACTION
from networks import NETWORKS
from schemas.constraint import ConstraintObject, HardConstraint, SoftConstraint
from utils import retry

_NO_REASONING = lambda *_args, **_kwargs: None  # noqa: E731


def _constraints(value: float = 30.0) -> ConstraintObject:
    return ConstraintObject(
        hard=[
            HardConstraint(parameter="pressure", operator=">=", value=value, unit="m", node_or_pipe=None),
            HardConstraint(parameter="velocity", operator="<=", value=2.0, unit="m/s", node_or_pipe=None),
        ],
        soft=[SoftConstraint(parameter="cost", target=0.0, unit="USD", node_or_pipe=None)],
        network_file=NETWORKS["hanoi"],
        raw_nl_input="Keep pressure above 30m and velocity below 2 m/s, minimize cost",
    )


def _relax_message(constraint_id, rationale="loosen the binding pressure constraint", reasoning="thinking"):
    """The model nominates a constraint and justifies it. It does NOT supply a bound -
    that is computed, so there is no value here to pass in."""

    tool_call = SimpleNamespace(
        id="call_1",
        type="function",
        function=SimpleNamespace(
            name="relax_constraint",
            arguments=json.dumps({"constraint_id": constraint_id, "rationale": rationale}),
        ),
    )
    return SimpleNamespace(reasoning_content=reasoning, content="", tool_calls=[tool_call])


def test_reasoned_relaxation_targets_the_binding_constraint():
    """The model nominates a constraint; the bound is computed, not proposed."""

    constraints = _constraints()   # pressure >= 30

    with patch.object(retry, "_call_llm", return_value=_relax_message("0")):
        relaxed, events = retry.reasoned_relaxation(
            constraints, violations=["pressure at J3 = 22.0m violates >= 30.0m"], on_reasoning=_NO_REASONING
        )

    assert relaxed.hard[0].value == 30.0 * (1 - RELAX_STEP_FRACTION)   # a flat 10% step
    assert events[0]["old_value"] == 30.0
    assert events[0]["rationale"]
    assert "pressure" in events[0]["constraint_id"]
    assert len(relaxed.hard) == len(constraints.hard)   # never dropped, only loosened


def test_relaxation_is_a_proportional_step_by_default():
    """With no measurement to anchor to, the step is purely proportional."""

    constraints = _constraints()   # pressure >= 30

    with patch.object(retry, "_call_llm", return_value=_relax_message("0")):
        relaxed, _ = retry.reasoned_relaxation(
            constraints, feasible_bounds=None, on_reasoning=_NO_REASONING
        )

    assert relaxed.hard[0].value == 27.0


def test_the_step_widens_when_ten_percent_would_not_clear_the_network():
    """A proportional step alone can leave the bound above what the network can
    deliver. Measured on Hanoi: a 55 m requirement stepped 10% gives 49.5 m against
    49.956 m achievable - 0.46 m of slack, which then fails validation. The floor
    widens the step until the result clears the achievable value plus headroom."""

    constraints = _constraints(value=55.0)
    achievable = 49.956

    with patch.object(retry, "_call_llm", return_value=_relax_message("0")):
        relaxed, _ = retry.reasoned_relaxation(
            constraints, feasible_bounds=[achievable], on_reasoning=_NO_REASONING
        )

    assert relaxed.hard[0].value < 55.0 * (1 - RELAX_STEP_FRACTION)   # wider than 10%
    assert relaxed.hard[0].value <= achievable - RELAX_HEADROOM       # room left to degrade


def test_relaxation_never_exceeds_the_permitted_maximum():
    """A problem too infeasible to fix within MAX_RELAX_FRACTION is capped, so the run
    makes its best legitimate effort and then fails honestly rather than gutting the
    requirement. Net3 unscoped needs a 96% relaxation; policy permits 50%."""

    constraints = _constraints(value=25.0)

    with patch.object(retry, "_call_llm", return_value=_relax_message("0")):
        relaxed, _ = retry.reasoned_relaxation(
            constraints, feasible_bounds=[1.08], on_reasoning=_NO_REASONING
        )

    assert relaxed.hard[0].value == 25.0 * (1 - MAX_RELAX_FRACTION)


def test_the_model_cannot_supply_a_bound():
    """The schema offers no value field. When it did, the model derived one that was
    discarded and then wrote a rationale describing it, so the audit recorded a
    justification contradicting the action."""

    properties = retry.TOOLS[0]["function"]["parameters"]["properties"]

    assert set(properties) == {"constraint_id", "rationale"}
    assert "new_value" not in retry.TOOLS[0]["function"]["parameters"]["required"]


def test_the_recorded_rationale_states_what_actually_happened():
    """The audited rationale must describe the bound that was applied, not a number
    the model imagined."""

    constraints = _constraints()   # pressure >= 30

    with patch.object(retry, "_call_llm", return_value=_relax_message("0", rationale="north is limiting")):
        _, events = retry.reasoned_relaxation(
            constraints, feasible_bounds=[24.62], on_reasoning=_NO_REASONING
        )

    rationale = events[0]["rationale"]
    assert "north is limiting" in rationale          # the model's own reasoning is kept
    assert "30" in rationale and "24.62" in rationale  # alongside the real numbers



def test_reasoned_relaxation_falls_back_on_llm_error():
    constraints = _constraints()

    with patch.object(retry, "_call_llm", side_effect=RuntimeError("network down")):
        relaxed, events = retry.reasoned_relaxation(constraints, on_reasoning=_NO_REASONING)

    # Deterministic fallback widens the hard bounds (never drops one).
    assert len(relaxed.hard) == len(constraints.hard)
    assert relaxed.hard[0].value == 27.0  # pressure >= 30 widened by 10%
    assert relaxed.hard[1].value == 2.2  # velocity <= 2.0 widened by 10%
    assert "fallback" in events[0]["rationale"]


def test_deterministic_relax_widens_hard_bounds_when_no_soft_weight():
    constraints = ConstraintObject(
        hard=[HardConstraint(parameter="pressure", operator=">=", value=20.0, unit="m", node_or_pipe=None)],
        soft=[],
        network_file=NETWORKS["hanoi"],
        raw_nl_input="pressure >= 20m",
    )

    relaxed = retry.relax_constraints(constraints)

    assert relaxed.hard[0].value == 18.0  # 20 * (1 - 0.10)
    assert len(relaxed.hard) == 1


def test_relaxation_leaves_room_to_degrade_not_just_to_be_feasible():
    """The failure this guards: a relaxation sized to the bare minimum admits exactly
    the design that prompted it, sitting ON the new bound with no slack - so the next
    iteration fails validation and the relaxation achieved nothing.

    Observed on Hanoi: a 50 m requirement relaxed to 49.95 m (0.05 m), and a 55 m
    requirement relaxed to 49.36 m, whose design then scored robustness 0.00.
    """

    constraints = _constraints()   # pressure >= 30
    worst_node = 24.62             # what the best design actually reaches

    with patch.object(retry, "_call_llm", return_value=_relax_message("0")):
        relaxed, _ = retry.reasoned_relaxation(
            constraints, feasible_bounds=[worst_node], on_reasoning=_NO_REASONING
        )

    slack = worst_node - relaxed.hard[0].value
    assert slack >= RELAX_HEADROOM, f"only {slack:.2f} m of slack; a design here cannot degrade"


def test_descriptors_report_the_shortfall_the_model_should_judge_by():
    """The model was shown a MEAN per-node margin alongside a worst-node violation
    message 30x larger, and spent its reasoning reconciling them before hedging. The
    descriptor now leads with the quantity that decides feasibility."""

    constraints = _constraints()   # pressure >= 30
    d = retry._constraint_descriptors(constraints, [0.0014396], [24.62])[0]

    assert d["best_achievable"] == 24.62
    assert d["shortfall"] == round(30.0 - 24.62, 4)      # the worst-case gap
    assert d["mean_margin"] == 0.0014396                  # kept, but labelled as the gradient


def test_a_satisfied_constraint_reports_no_shortfall():
    constraints = _constraints()   # pressure >= 30
    d = retry._constraint_descriptors(constraints, [0.0], [41.0])[0]

    assert d["shortfall"] == 0.0
