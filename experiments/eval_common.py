"""Shared fixtures and helpers for the per-agent evaluation scripts.

Each experiments/eval_<agent>.py runs one agent in isolation on these fixed
fixtures, so a component can be evaluated (or iterated on) without the whole
pipeline. The fixtures are deterministic and cached under experiments/fixtures/:
a canonical ConstraintObject, and a Pareto front produced by running NSGA-II
directly (NO LLM), so agents that need a front (Explainability, Preference,
Decision, Validation) reuse the cached one instead of re-optimising each time.
"""

import argparse
import sys
from pathlib import Path

# Windows conda envs often default stdout to the cp1252 codepage, which can't
# encode most emoji/Unicode a live LLM reply may contain - crashing on print()
# instead of just replacing the character. Reconfigure to UTF-8 up front since
# every eval_*.py script imports this module before printing anything.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from pymoo.termination import get_termination

from networks import NETWORKS, resolve_network
from optimisation.algorithms import (
    PipeSizingProblem,
    build_algorithm,
    front_from_algorithm,
    run_generations,
    seeded_sampling,
)
from schemas.constraint import ConstraintObject, HardConstraint, SoftConstraint
from schemas.solution import ParetoFront

FIXTURES = Path(__file__).parent / "fixtures"
OUT = Path(__file__).parent / "eval_out"

QUIET = lambda *_a, **_k: None  # noqa: E731  (silence on_reasoning)


def build_constraints(network: str, target: float = 30.0) -> ConstraintObject:
    """Canonical problem: minimise cost, keep pressure >= target at every node."""

    return ConstraintObject(
        hard=[HardConstraint(parameter="pressure", operator=">=", value=target, unit="m", node_or_pipe=None)],
        soft=[SoftConstraint(parameter="pressure", target=target, unit="m", node_or_pipe=None)],
        network_file=resolve_network(network),
        raw_nl_input=f"minimise cost and keep pressure at or above {target} m across {network}",
    )


def build_front(
    constraints: ConstraintObject, pop_size: int = 60, n_gen: int = 60, description: str = "Building front fixture"
) -> ParetoFront:
    """Run NSGA-II directly (no agent, no LLM) to produce a Pareto-front fixture."""

    problem = PipeSizingProblem(constraints)
    algorithm, name = build_algorithm(problem.n_obj, pop_size, seeded_sampling(problem, pop_size))
    algorithm.setup(problem, termination=get_termination("n_gen", n_gen), seed=1, verbose=False)
    run_generations(algorithm, problem, n_gen, description)
    solutions = front_from_algorithm(algorithm, problem, constraints)
    return ParetoFront(solutions=solutions, algorithm_used=name, params_used={"pop_size": pop_size, "n_gen": n_gen})


def front_fixture(network: str, regen: bool = False) -> ParetoFront:
    """Load the cached Pareto front for a network, building and caching it if needed."""

    FIXTURES.mkdir(parents=True, exist_ok=True)
    path = FIXTURES / f"front_{network}.json"
    if path.exists() and not regen:
        return ParetoFront.model_validate_json(path.read_text(encoding="utf-8"))
    front = build_front(build_constraints(network))
    path.write_text(front.model_dump_json(indent=2), encoding="utf-8")
    print(f"[fixture] built and cached {len(front.solutions)}-solution front -> {path}")
    return front


def base_parser(description: str) -> argparse.ArgumentParser:
    """A parser preloaded with the arguments common to the eval scripts."""

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--network", default="hanoi", help=f"Network name ({', '.join(sorted(NETWORKS))}) or a path to an .inp file."
    )
    parser.add_argument("--regen", action="store_true", help="Rebuild the cached Pareto-front fixture.")
    return parser


def live_notice(agent: str) -> None:
    print(f"[live] {agent} makes real LLM API calls (needs keys / incurs cost).\n")


def active_cases(cases: list[dict]) -> list[dict]:
    """Cases not marked `"skip": true`, printing which ones were skipped.
    A per-case escape hatch (e.g. a case already re-run and confirmed good, or
    one that's temporarily broken) without deleting it from the suite."""

    skipped = [c["id"] for c in cases if c.get("skip")]
    if skipped:
        print(f"  skipping (marked \"skip\": true): {', '.join(skipped)}\n")
    return [c for c in cases if not c.get("skip")]
