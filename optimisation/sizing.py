"""Heuristic for the initial NSGA-II control parameters.

The starting population size and generation budget strongly affect convergence,
and good values depend on the problem: more pipes (decision variables) need a
bigger population to cover the search space and more generations to converge;
more objectives need a slightly bigger population to cover the Pareto front.

`recommend_parameters` turns the problem size into (pop_size, gen_chunk,
total_gens) using simple, tunable scaling rules (constants in config.py). It is
a pure function of two integers so it is trivially testable and never touches the
simulator. The Optimisation Agent uses it as the *starting point* when no
explicit parameters were given; its ReAct loop (continue / restart /
adjust_params) refines from there.
"""

from config import (
    GEN_CHUNK_BOUNDS,
    GEN_CHUNK_FRACTION,
    GENS_BOUNDS,
    GENS_PER_VAR,
    POP_SIZE_BOUNDS,
    POP_SIZE_PER_OBJECTIVE,
    POP_SIZE_PER_VAR,
)


def _clamp(value: int, bounds: tuple[int, int]) -> int:
    low, high = bounds
    return max(low, min(high, value))


def recommend_parameters(n_var: int, n_obj: int) -> tuple[int, int, int]:
    """Return (pop_size, gen_chunk, total_gens) sized from the problem.

    n_var = number of decision variables (pipes); n_obj = number of objectives.
    pop_size is rounded up to an even number (NSGA-II works in pairs).
    """

    pop_size = round(POP_SIZE_PER_VAR * n_var + POP_SIZE_PER_OBJECTIVE * max(0, n_obj - 1))
    pop_size = _clamp(pop_size, POP_SIZE_BOUNDS)
    if pop_size % 2:
        pop_size += 1

    total_gens = _clamp(round(GENS_PER_VAR * n_var), GENS_BOUNDS)
    gen_chunk = _clamp(total_gens // GEN_CHUNK_FRACTION, GEN_CHUNK_BOUNDS)

    return pop_size, gen_chunk, total_gens
