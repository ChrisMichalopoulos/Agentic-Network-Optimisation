"""Tests for simulator.diagnostics.baseline_pressure_diagnosis.

EPyT (run_simulation / get_network_geometry) is mocked so the diagnosis of where
pressure is lowest is tested deterministically and offline.
"""

from unittest.mock import patch

from simulator import diagnostics
from simulator.epyt_runner import SimulationResult

# Two low nodes far apart (SW, NW) + three comfortable ones.
_GEOMETRY = {
    "coords": {
        "J1": (0.0, 0.0),    # south-west, lowest
        "J2": (0.0, 10.0),   # north-west
        "J3": (10.0, 5.0),
        "J4": (10.0, 10.0),
        "J5": (5.0, 5.0),
        "S": (5.0, 12.0),
    },
    "endpoints": {"P1": ("J1", "J2"), "P2": ("J2", "J3"), "P3": ("J3", "J4"), "P4": ("J4", "J5"), "P5": ("S", "J1")},
    "sources": ["S"],
}


def _fake_sim(network_file, decision_variables=None):
    return SimulationResult(
        junction_ids=["J1", "J2", "J3", "J4", "J5"],
        pipe_ids=[],
        pressures={"J1": 10.0, "J2": 12.0, "J3": 40.0, "J4": 45.0, "J5": 50.0, "S": 60.0},
        heads={}, velocities={}, flows={},
    )


def _patched():
    return (
        patch.object(diagnostics, "run_simulation", side_effect=_fake_sim),
        patch.object(diagnostics, "get_network_geometry", return_value=_GEOMETRY),
    )


def test_diagnosis_reports_overall_and_worst_node():
    sim, geom = _patched()
    with sim, geom:
        d = diagnostics.baseline_pressure_diagnosis("net.inp")

    assert d["n_nodes"] == 5
    assert d["min_pressure"] == 10.0
    assert d["max_pressure"] == 50.0
    assert d["worst_node"] == {"id": "J1", "pressure": 10.0}


def test_relative_diagnosis_names_lowest_regions():
    sim, geom = _patched()
    with sim, geom:
        d = diagnostics.baseline_pressure_diagnosis("net.inp")  # no threshold

    assert "low_pressure_cutoff" in d  # relative read
    regions = d["low_pressure_regions"]
    assert regions, "expected at least one low-pressure region"
    # worst region first, carrying compass label + how-low figures
    first = regions[0]
    assert first["worst_node"] == "J1" and first["worst_pressure"] == 10.0
    assert "region" in first and "mean_pressure" in first


def test_threshold_diagnosis_counts_below():
    sim, geom = _patched()
    with sim, geom:
        d = diagnostics.baseline_pressure_diagnosis("net.inp", threshold=30.0)

    assert d["threshold"] == 30.0
    assert d["n_below_threshold"] == 2  # J1 (10) and J2 (12)
    assert {r["worst_node"] for r in d["low_pressure_regions"]} <= {"J1", "J2"}


def test_solver_failure_is_reported_not_raised():
    from simulator.epyt_runner import SimulationError

    with patch.object(diagnostics, "run_simulation", side_effect=SimulationError("boom")):
        d = diagnostics.baseline_pressure_diagnosis("net.inp")
    assert d["solver"] == "failed"
