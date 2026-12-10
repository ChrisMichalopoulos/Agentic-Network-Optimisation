"""Fixture-backed Optimisation Agent for the orchestration study (Tier 1).

The end-to-end suite re-runs NSGA-II on every router `adjust`, which dominates its
wall clock (hours per case) without measuring anything: front quality is already
scored, far better, by `eval_optimisation.py` against long deterministic
references. For a study of the ORCHESTRATION - which routes the router picks, how
many iterations it takes, whether it recovers from infeasibility - the optimiser
only needs to behave plausibly, not to be re-measured.

So this module swaps the live Optimisation Agent for one that serves *cached,
deterministic* Pareto fronts, keyed by (constraint state, budget level):

  - a front is built ONCE per key with plain NSGA-II (no LLM, seed=1) and cached
    to disk, so every later run - and every repeat - reuses it for free;
  - `adjust_params()` advances the budget level, so a router `adjust` really does
    return a front from a wider search, exactly as the live agent would;
  - a `relax` changes the constraints, hence the key, so the relaxed problem gets
    its own front (built on demand the first time, cached thereafter).

The result keeps the whole control loop intact and honest while making a run cost
seconds instead of hours - which is what makes repeats, and therefore variance
estimates over the router's decisions, affordable.

It deliberately does NOT reproduce the live agent's ReAct loop: no LLM decides
when to stop here. That is the point of the isolation, and the paper has to
describe Tier 1 that way - orchestration under a fixed optimiser - with the live
end-to-end runs as the reality check.
"""

import hashlib
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import MAX_PARETO_SOLUTIONS
from experiments.eval_common import FIXTURES, build_front
from optimisation.pareto import cap_front
from schemas.constraint import ConstraintObject
from schemas.solution import ParetoFront

CACHE = FIXTURES / "orchestration"
MANIFEST = CACHE / "manifest.json"

# Budget growth per level, mirroring OptimisationAgent.adjust_params (pop x1.2,
# generations x1.5) so an `adjust` buys the same *kind* of widening it would live.
POP_GROWTH = 1.2
GEN_GROWTH = 1.5


def constraint_signature(constraints: ConstraintObject) -> str:
    """A stable key for the OPTIMISATION PROBLEM the constraints describe.

    Only the parts that change the front are included: the hard bounds, the soft
    targets and the network. `preferences` is excluded deliberately - it is
    attached part-way through a run and changes only the TOPSIS weighting, not the
    front - as are the NL input and clarifications.
    """

    payload = {
        "hard": sorted(
            (h.parameter, h.operator, float(h.value), h.node_or_pipe or "") for h in constraints.hard
        ),
        "soft": sorted((s.parameter, float(s.target), s.node_or_pipe or "") for s in constraints.soft),
        "network": Path(constraints.network_file).name,
    }
    blob = json.dumps(payload, sort_keys=True)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def _describe(constraints: ConstraintObject) -> str:
    """Human-readable problem summary, recorded in the manifest so a cache
    directory of hashes stays inspectable."""

    hard = "; ".join(f"{h.parameter}{h.operator}{h.value:g}{h.node_or_pipe and f'@{h.node_or_pipe}' or ''}"
                     for h in constraints.hard) or "none"
    soft = "; ".join(f"{s.parameter}->{s.target:g}" for s in constraints.soft) or "none"
    return f"{Path(constraints.network_file).name} | hard: {hard} | soft: {soft}"


def _record_manifest(signature: str, constraints: ConstraintObject) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = {}
    if MANIFEST.exists():
        try:
            manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    manifest[signature] = _describe(constraints)
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


class FixtureOptimisationAgent:
    """Drop-in stand-in for OptimisationAgent, serving cached deterministic fronts.

    Implements the surface the orchestrator actually uses: `run`, `adjust_params`,
    `params` and `algorithm`.
    """

    def __init__(self, base_pop: int = 80, base_gen: int = 80, quiet: bool = False):
        self.base_pop = base_pop
        self.base_gen = base_gen
        self.quiet = quiet
        self.level = 0
        self.algorithm_used = "NSGA-II"
        # One row per served front, so a harness can report where each came from.
        self.served: list[dict] = []

    # --- budget ---------------------------------------------------------- #
    def _budget(self) -> tuple[int, int]:
        pop = int(round(self.base_pop * POP_GROWTH**self.level))
        gen = int(round(self.base_gen * GEN_GROWTH**self.level))
        return pop + (pop % 2), gen  # NSGA-II wants an even population

    def adjust_params(self) -> None:
        """A router `adjust`: widen the search - i.e. serve the next budget level."""

        self.level += 1

    @property
    def params(self) -> dict:
        pop, gen = self._budget()
        return {"pop_size": pop, "n_gen": gen, "budget_level": self.level, "source": "fixture"}

    @property
    def algorithm(self) -> str:
        return self.algorithm_used

    # --- fronts ---------------------------------------------------------- #
    def _path(self, signature: str, pop: int, gen: int) -> Path:
        # The ACTUAL budget goes in the filename, not the level: two agents can sit
        # at the same level with different base budgets, and a fixture built at
        # pop=8 must never be served to a run configured for pop=80.
        return CACHE / f"front_{signature}_p{pop}g{gen}.json"

    def front_for(self, constraints: ConstraintObject) -> ParetoFront:
        """The cached front for these constraints at the current budget level,
        building and caching it (deterministic NSGA-II, no LLM) on a miss."""

        signature = constraint_signature(constraints)
        pop, gen = self._budget()
        path = self._path(signature, pop, gen)
        if path.exists():
            return ParetoFront.model_validate_json(path.read_text(encoding="utf-8"))

        if not self.quiet:
            print(f"  [fixture] building front {signature} L{self.level} (pop={pop}, gen={gen}) "
                  f"- {_describe(constraints)}")
        front = build_front(constraints, pop, gen, description=f"fixture {signature} L{self.level}")
        # Mirror the live agent, which caps the front before handing it on.
        front = cap_front(front, MAX_PARETO_SOLUTIONS, list(front.solutions[0].objectives)) if front.solutions else front
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(front.model_dump_json(indent=2), encoding="utf-8")
        _record_manifest(signature, constraints)
        return front

    def run(self, constraints: ConstraintObject, on_reasoning=None, on_front=None) -> ParetoFront:
        front = self.front_for(constraints)
        self.algorithm_used = front.algorithm_used or self.algorithm_used
        self.served.append(
            {
                "signature": constraint_signature(constraints),
                "budget_level": self.level,
                "n_solutions": len(front.solutions),
                "n_feasible": sum(1 for s in front.solutions if s.feasible),
            }
        )
        if on_front is not None:
            on_front(front)
        return front
