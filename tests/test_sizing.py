"""Tests for the initial NSGA-II parameter heuristic (optimisation/sizing.py)."""

from config import GENS_BOUNDS, GEN_CHUNK_BOUNDS, POP_SIZE_BOUNDS
from optimisation.sizing import recommend_parameters


def test_scales_with_problem_size_for_hanoi():
    # 34 pipes, single objective (cost): pop ~ 4*34 = 136, total ~ 6*34 = 204
    pop, chunk, total = recommend_parameters(n_var=34, n_obj=1)
    assert pop == 136
    assert total == 204
    assert chunk == 34


def test_more_objectives_increase_population():
    pop1, _, _ = recommend_parameters(n_var=34, n_obj=1)
    pop2, _, _ = recommend_parameters(n_var=34, n_obj=2)
    assert pop2 > pop1  # +10 per extra objective


def test_population_is_even():
    for n_var in range(1, 60):
        pop, _, _ = recommend_parameters(n_var=n_var, n_obj=2)
        assert pop % 2 == 0


def test_bounds_are_respected():
    # Tiny problem clamps up to the lower bounds.
    pop, chunk, total = recommend_parameters(n_var=1, n_obj=1)
    assert pop == POP_SIZE_BOUNDS[0]
    assert total == GENS_BOUNDS[0]
    assert chunk == GEN_CHUNK_BOUNDS[0]

    # Huge problem clamps down to the upper bounds.
    pop, chunk, total = recommend_parameters(n_var=1000, n_obj=5)
    assert pop == POP_SIZE_BOUNDS[1]
    assert total == GENS_BOUNDS[1]
    assert chunk == GEN_CHUNK_BOUNDS[1]
