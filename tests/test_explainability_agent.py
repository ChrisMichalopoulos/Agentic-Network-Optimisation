"""Tests for the Explainability Agent (option comparison for selection).

`compare_options` derives the differences between candidate designs
deterministically; EPyT (run_simulation / get_pipe_lengths / get_network_geometry)
is mocked so the tests stay offline. Map rendering runs for real (headless Agg)
into a tmp dir. Narration is tested with the LLM boundary mocked - the vision path
(with maps) and the deterministic fallback.
"""

from types import SimpleNamespace
from unittest.mock import patch

from agents import explainability_agent
from networks import NETWORKS
from schemas.constraint import ConstraintObject, HardConstraint, SoftConstraint
from schemas.solution import ParetoFront, Solution
from simulator.epyt_runner import SimulationResult

_NO_REASONING = lambda *_args, **_kwargs: None  # noqa: E731

# Two designs: cheap (all 304.8) and dearer (P1 upsized to 406.4).
_CHEAP = Solution(
    decision_variables={"P1": 304.8, "P2": 304.8},
    objectives={"cost": 100.0, "pressure_deficit": 8.0},
    constraint_violations=["x"],
    feasible=False,
)
_DEAR = Solution(
    decision_variables={"P1": 406.4, "P2": 304.8},
    objectives={"cost": 200.0, "pressure_deficit": -3.0},
    constraint_violations=[],
    feasible=True,
)

# Small geometry: two demand nodes + a source, two pipes.
_GEOMETRY = {
    "coords": {"J1": (0.0, 0.0), "J2": (10.0, 0.0), "S": (5.0, 10.0)},
    "endpoints": {"P1": ("S", "J1"), "P2": ("J1", "J2")},
    "sources": ["S"],
}


def _front() -> ParetoFront:
    return ParetoFront(solutions=[_CHEAP, _DEAR], algorithm_used="NSGA-II", params_used={})


def _constraints() -> ConstraintObject:
    return ConstraintObject(
        hard=[HardConstraint(parameter="pressure", operator=">=", value=30.0, unit="m", node_or_pipe=None)],
        soft=[SoftConstraint(parameter="pressure", target=30.0, unit="m", node_or_pipe=None)],
        network_file=NETWORKS["hanoi"],
        raw_nl_input="x",
    )


def _fake_sim(network_file, decision_variables):
    # Bigger P1 -> higher pressure at J1 (a crude but deterministic stand-in).
    p1 = decision_variables["P1"]
    pressure = 25.0 if p1 <= 304.8 else 33.0
    return SimulationResult(
        junction_ids=["J1", "J2"],
        pipe_ids=["P1", "P2"],
        pressures={"J1": pressure, "J2": 40.0},
        heads={"J1": 50.0, "J2": 65.0},
        velocities={"P1": 1.2, "P2": 0.8},
        flows={"P1": 10.0, "P2": 5.0},
    )


def _patched_epyt():
    """Patch the three EPyT entry points the agent uses."""

    return (
        patch.object(explainability_agent, "run_simulation", side_effect=_fake_sim),
        patch.object(explainability_agent, "get_pipe_lengths", return_value={"P1": 100.0, "P2": 100.0}),
        patch.object(explainability_agent, "get_network_geometry", return_value=_GEOMETRY),
    )


def test_compare_options_reports_design_hydraulic_and_spatial_diffs():
    sim, lengths, geom = _patched_epyt()
    with sim, lengths, geom:
        facts = explainability_agent.compare_options(_front(), _constraints())

    assert facts["pressure_goal"] == 30.0
    assert len(facts["options"]) == 2  # ordered by cost: cheap then dear

    cheap, dear = facts["options"]
    # design vs the cheapest: P1 was upsized 304.8 -> 406.4
    design = dear["design_vs_cheapest"]
    assert design["pipes_upsized"] == 1 and design["pipes_downsized"] == 0
    assert design["biggest_changes"][0]["pipe"] == "P1"
    # hydraulics: dear clears the 30 m goal; cheap does not
    assert dear["hydraulics"]["min_pressure"] == 33.0
    assert dear["hydraulics"]["nodes_below_goal"] == 0
    assert cheap["hydraulics"]["nodes_below_goal"] == 1
    # spatial: the cheapest's single deficient node (J1) becomes a labelled region
    regions = cheap["deficient_regions"]
    assert len(regions) == 1 and regions[0]["worst_node"] == "J1"
    assert "region" in regions[0] and regions[0]["mean_distance_from_source"] is not None


def test_compare_options_includes_cross_option_design_comparison():
    sim, lengths, geom = _patched_epyt()
    with sim, lengths, geom:
        facts = explainability_agent.compare_options(_front(), _constraints())

    dc = facts["design_comparison"]
    # P2 is identical (304.8) in both designs -> invariant; P1 differs -> the lever.
    assert dc["n_pipes"] == 2
    assert dc["n_invariant_pipes"] == 1 and dc["n_variable_pipes"] == 1
    assert dc["lever_trajectories"][0]["pipe"] == "P1"
    assert dc["lever_trajectories"][0]["diameters_mm"] == [304.8, 406.4]  # cheap -> dear
    # pairwise Hamming: the two options differ in exactly one pipe (P1)
    assert dc["pairwise_differing_pipes"] == [[0, 1], [1, 0]]
    assert dc["most_different_options"]["differing_pipes"] == 1


def _fake_vision_client(capture: dict):
    def create(**kwargs):
        capture.update(kwargs)
        message = SimpleNamespace(content="## Comparing the options\nvision narrative")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_run_generates_maps_and_narrates_with_vision(tmp_path):
    sim, lengths, geom = _patched_epyt()
    capture: dict = {}
    with sim, lengths, geom, patch.object(explainability_agent, "_get_narration_client", return_value=_fake_vision_client(capture)):
        text = explainability_agent.run(
            _front(), _constraints(), on_reasoning=_NO_REASONING, map_dir=str(tmp_path)
        )

    # maps rendered to disk, one per option
    pngs = list(tmp_path.glob("*.png"))
    assert len(pngs) == 2
    # the vision model was actually handed image(s)
    content = capture["messages"][1]["content"]
    assert any(part.get("type") == "image_url" for part in content)
    # narration + a maps section referencing the files
    assert "vision narrative" in text
    assert "### Network maps" in text


def test_run_falls_back_to_deterministic_markdown_on_llm_error(tmp_path):
    sim, lengths, geom = _patched_epyt()
    with sim, lengths, geom, patch.object(explainability_agent, "_get_narration_client", side_effect=RuntimeError("no api")):
        text = explainability_agent.run(
            _front(), _constraints(), on_reasoning=_NO_REASONING, map_dir=str(tmp_path)
        )

    assert "Comparing the options" in text  # deterministic fallback rendered the facts
    assert "P1" in text
    assert list(tmp_path.glob("*.png"))  # maps still generated


def test_run_without_maps_uses_text_model():
    message = SimpleNamespace(reasoning_content="", content="## Comparing the options\ntext narrative")
    sim, lengths, geom = _patched_epyt()
    with sim, lengths, geom, patch.object(explainability_agent, "_call_llm", return_value=message) as mock_llm:
        text = explainability_agent.run(_front(), _constraints(), on_reasoning=_NO_REASONING)

    assert mock_llm.call_count == 1
    assert "text narrative" in text
    assert "### Network maps" not in text  # no maps requested
