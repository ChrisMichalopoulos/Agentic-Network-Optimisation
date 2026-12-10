"""Smoke test for the network map renderer: it should write a non-empty PNG using
the headless Agg backend (no display), for both the cheapest option (no baseline)
and a changed option (with problem regions)."""

from simulator import network_map

_COORDS = {"J1": (0.0, 0.0), "J2": (10.0, 0.0), "J3": (5.0, 8.0), "R": (5.0, 12.0)}
_ENDPOINTS = {"P1": ("R", "J1"), "P2": ("J1", "J2"), "P3": ("J2", "J3")}
_SOURCES = ["R"]


def test_render_option_map_writes_png(tmp_path):
    path = tmp_path / "cheapest.png"
    network_map.render_option_map(
        str(path),
        title="Cheapest",
        coords=_COORDS,
        endpoints=_ENDPOINTS,
        sources=_SOURCES,
        junction_pressures={"J1": 15.0, "J2": 25.0, "J3": 40.0},
        goal=20.0,
        diameters={"P1": 300.0, "P2": 300.0, "P3": 300.0},
        baseline_diameters=None,
        regions=[],
    )
    assert path.exists() and path.stat().st_size > 0


def test_render_option_map_with_changes_and_regions(tmp_path):
    path = tmp_path / "option2.png"
    network_map.render_option_map(
        str(path),
        title="Option 2",
        coords=_COORDS,
        endpoints=_ENDPOINTS,
        sources=_SOURCES,
        junction_pressures={"J1": 15.0, "J2": 25.0, "J3": 40.0},
        goal=20.0,
        diameters={"P1": 400.0, "P2": 300.0, "P3": 250.0},  # P1 up, P3 down vs baseline
        baseline_diameters={"P1": 300.0, "P2": 300.0, "P3": 300.0},
        regions=[{"region": "Region 1", "nodes": ["J1"], "centroid": (0.0, 0.0)}],
    )
    assert path.exists() and path.stat().st_size > 0
