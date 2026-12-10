"""Tests for optimisation.spatial - segmenting below-target nodes into connected
pockets ("Region 1..N"), bounded by healthy nodes, from the pipe graph. Offline."""

from optimisation import spatial


def test_regions_are_pipe_connected_pockets_bounded_by_healthy_nodes():
    # Two deficient pockets {A,B} and {D,E,F}, separated by the healthy node C.
    deficient = {"A": 10.0, "B": 12.0, "D": 15.0, "E": 18.0, "F": 20.0}  # C is healthy -> excluded
    endpoints = {
        "P1": ("A", "B"),
        "P2": ("B", "C"),  # crosses into a healthy node -> not a within-region edge
        "P3": ("C", "D"),  # same
        "P4": ("D", "E"),
        "P5": ("E", "F"),
    }
    regions = spatial.deficient_regions(deficient, endpoints)

    assert len(regions) == 2
    # numbered by size: the 3-node pocket is Region 1
    assert regions[0]["region"] == "Region 1" and regions[0]["n_nodes"] == 3
    assert set(regions[0]["nodes"]) == {"D", "E", "F"}
    assert regions[1]["region"] == "Region 2" and set(regions[1]["nodes"]) == {"A", "B"}
    # worst (lowest-pressure) node per region
    assert regions[0]["worst_node"] == "D" and regions[0]["worst_pressure"] == 15.0
    assert regions[1]["worst_node"] == "A" and regions[1]["worst_pressure"] == 10.0


def test_isolated_deficient_node_is_its_own_region():
    # X has no deficient neighbour (its only pipe goes to a healthy node) -> own region.
    regions = spatial.deficient_regions({"X": 5.0}, {"P1": ("X", "H")})
    assert len(regions) == 1 and regions[0]["nodes"] == ["X"] and regions[0]["region"] == "Region 1"


def test_regions_add_geometry_when_coords_and_sources_given():
    deficient = {"A": 10.0, "B": 12.0}
    regions = spatial.deficient_regions(
        deficient, {"P1": ("A", "B")}, coords={"A": (0.0, 0.0), "B": (10.0, 0.0), "S": (5.0, 20.0)}, sources=["S"]
    )
    r = regions[0]
    assert "centroid" in r and r["mean_distance_from_source"] is not None


def test_no_deficient_nodes_returns_empty():
    assert spatial.deficient_regions({}, {"P1": ("A", "B")}) == []


def test_pipes_touching_finds_feeders():
    endpoints = {"P1": ("S", "D1"), "P2": ("D1", "D2"), "P3": ("H", "D2")}
    assert spatial.pipes_touching(["D1"], {"P1", "P2", "P3"}, endpoints) == ["P1", "P2"]
