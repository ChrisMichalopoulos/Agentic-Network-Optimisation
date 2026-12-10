"""NSGA-II wrapper for the pipe-diameter sizing problem, built on pymoo.

The Optimisation Agent runs NSGA-II in chunks of generations (manual
stepping via Algorithm.setup()/.next()) so it can observe convergence and
decide whether to continue, terminate, or restart with a different
population size between chunks.
"""

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.algorithm import Algorithm
from pymoo.core.problem import ElementwiseProblem
from pymoo.indicators.hv import HV
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from tqdm import tqdm

from networks import excluded_pipes
from optimisation.objectives import diameter_options, evaluate, objective_name
from config import ENSURE_SOFT_PRESSURE_TARGET
from schemas.constraint import ConstraintObject, SoftConstraint
from schemas.solution import Solution
from simulator.epyt_runner import get_pipe_ids, get_pipe_lengths


def ensure_soft_pressure_target(constraints: ConstraintObject) -> ConstraintObject:
    """Give a pressure-constrained run a pressure OBJECTIVE as well as a bound.

    A hard `pressure >= X` with no soft pressure target leaves cost as the only
    objective, which has one optimum - a single design sitting exactly on the
    constraint boundary, since spare pressure is spare money. That leaves nothing for
    the Explainability, Preference or Decision agents to compare, and no headroom for
    the design to survive validation. Mirroring the bound as a soft target makes the
    run bi-objective and yields a real cost-versus-pressure front (measured on Hanoi:
    1 design at 30.02 m and robustness 0.55, versus 60 designs, a pick at 37.78 m and
    robustness 0.99).

    The target EQUALS the bound deliberately - see the config note. Offsetting it
    upward only re-centres the deficit axis; it does not buy headroom.

    Returns the constraints unchanged when disabled, when a pressure target already
    exists, or when there is no `pressure >=` bound to mirror. At most ONE target is
    added: each soft parameter becomes an objective, and NSGA-II degrades past about
    three. A network-wide bound is preferred; failing that the first one, keeping its
    node scope so a single-node requirement yields a single-node objective.
    """

    if not ENSURE_SOFT_PRESSURE_TARGET:
        return constraints
    if any(s.parameter == "pressure" for s in constraints.soft):
        return constraints

    bounds = [h for h in constraints.hard if h.parameter == "pressure" and h.operator == ">="]
    if not bounds:
        return constraints
    binding = next((h for h in bounds if h.node_or_pipe is None), bounds[0])

    framed = constraints.model_copy(deep=True)
    framed.soft.append(
        SoftConstraint(
            parameter="pressure", target=binding.value, unit=binding.unit, node_or_pipe=binding.node_or_pipe
        )
    )
    return framed


def soft_objective_names(constraints: ConstraintObject) -> list[str]:
    names = []
    for soft in constraints.soft:
        if soft.parameter != "cost" and soft.parameter not in names:
            names.append(soft.parameter)
    return names


class PipeSizingProblem(ElementwiseProblem):
    """Choose a diameter (catalog index) per pipe to minimize cost and any
    soft-constraint objectives, subject to hard-constraint margins."""

    def __init__(self, constraints: ConstraintObject):
        self.constraints = constraints
        self.pipe_lengths = get_pipe_lengths(constraints.network_file)
        self.diameters = diameter_options()

        # Decision variables = every pipe EXCEPT the ones frozen for this network.
        # An excluded pipe keeps its .inp diameter (run_simulation only overrides the
        # pipes it is handed), so it is simply left out of the decision vector.
        all_pipes = get_pipe_ids(constraints.network_file)
        excluded = set(excluded_pipes(constraints.network_file))
        unknown = excluded - set(all_pipes)
        if unknown:
            raise ValueError(
                f"Excluded pipes {sorted(unknown)} are not pipes in the network .inp "
                f"({len(all_pipes)} pipes, e.g. {all_pipes[:5]}). Excluded IDs must match the .inp exactly."
            )
        self.excluded_pipes = sorted(excluded)
        self.pipe_ids = [p for p in all_pipes if p not in excluded]
        self.soft_objective_names = soft_objective_names(constraints)
        # objective_order holds the REPORTED keys (display names); the scorers are
        # still looked up by raw parameter inside evaluate(), which maps them.
        self.objective_order = ["cost"] + [objective_name(p) for p in self.soft_objective_names]

        n_var = len(self.pipe_ids)
        n_obj = len(self.objective_order)
        n_constr = max(len(constraints.hard), 1)

        super().__init__(
            n_var=n_var,
            n_obj=n_obj,
            n_ieq_constr=n_constr,
            xl=np.zeros(n_var),
            xu=np.full(n_var, len(self.diameters) - 1),
            vtype=int,
        )

    def decode(self, x: np.ndarray) -> dict[str, float]:
        indices = np.round(np.asarray(x)).astype(int)
        return {pipe_id: self.diameters[i] for pipe_id, i in zip(self.pipe_ids, indices)}

    def _evaluate(self, x, out, *args, **kwargs):
        decision_variables = self.decode(x)
        objectives, margins, _violations, _sim = evaluate(
            decision_variables, self.constraints, self.pipe_lengths, self.soft_objective_names
        )

        out["F"] = np.array([objectives[name] for name in self.objective_order], dtype=float)
        out["G"] = np.array(margins if margins else [-1.0], dtype=float)


def _integer_operators() -> tuple:
    """Shared sampling/crossover/mutation for the integer (catalog-index) problem."""

    sampling = IntegerRandomSampling()
    crossover = SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair())
    mutation = PM(prob=0.1, eta=20, vtype=float, repair=RoundingRepair())
    return sampling, crossover, mutation


def corner_samples(problem: PipeSizingProblem) -> np.ndarray:
    """The two extreme candidates as catalog indices, one row each:

    - all-smallest diameters  -> cheapest, most under-pressured corner
    - all-largest diameters   -> most expensive, most over-pressured corner

    Seeding these into the initial population means the optimiser starts from
    both ends of the cost/pressure trade-off instead of having to rediscover
    them by chance.
    """

    n_var = problem.n_var
    last = len(problem.diameters) - 1
    return np.array([np.zeros(n_var, dtype=int), np.full(n_var, last, dtype=int)])


def seeded_sampling(problem: PipeSizingProblem, pop_size: int) -> np.ndarray:
    """Initial population of `pop_size` integer genomes with the two corner
    candidates (see `corner_samples`) seeded in and the remainder drawn by
    random integer sampling. Trimmed to `pop_size` when it is smaller than the
    number of seeds (e.g. tiny test populations)."""

    corners = corner_samples(problem)
    n_random = max(0, pop_size - len(corners))
    if n_random:
        random_x = IntegerRandomSampling().do(problem, n_random).get("X")
        pop = np.vstack([corners, random_x])
    else:
        pop = corners
    return pop[:pop_size]


def build_nsga2(pop_size: int, sampling=None) -> NSGA2:
    default_sampling, crossover, mutation = _integer_operators()
    return NSGA2(
        pop_size=pop_size,
        sampling=default_sampling if sampling is None else sampling,
        crossover=crossover,
        mutation=mutation,
    )


def build_ga(pop_size: int, sampling=None) -> GA:
    """Single-objective GA (used when there is only one objective; NSGA-II's
    non-dominated sorting / crowding distance are dead weight in that case)."""

    default_sampling, crossover, mutation = _integer_operators()
    return GA(
        pop_size=pop_size,
        sampling=default_sampling if sampling is None else sampling,
        crossover=crossover,
        mutation=mutation,
        eliminate_duplicates=True,
    )


def build_algorithm(n_obj: int, pop_size: int, sampling=None) -> tuple[Algorithm, str]:
    """Pick the algorithm deterministically from the number of objectives.

    1 objective  -> single-objective GA
    >= 2          -> NSGA-II

    (NSGA-II degenerates with 1 objective and degrades past ~3; the 2-3 range is
    its sweet spot. Many-objective NSGA-III is intentionally not included yet.)
    `sampling` overrides the default random initial population (used to seed the
    two corner candidates). Returns (algorithm, name) so the agent can record
    which one ran.
    """

    if n_obj <= 1:
        return build_ga(pop_size, sampling), "GA"
    return build_nsga2(pop_size, sampling), "NSGA-II"


def _reference_point(all_F: np.ndarray, prev_nadir: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A fixed hypervolume reference point just beyond the nadir (per-objective
    worst). Carries the worst-ever nadir across batches (`prev_nadir`) so the
    hypervolume series stays comparable from one chunk to the next."""

    nadir = all_F.max(axis=0)
    if prev_nadir is not None:
        nadir = np.maximum(nadir, prev_nadir)
    ideal = all_F.min(axis=0)
    span = nadir - ideal
    span = np.where(span > 0, span, np.abs(nadir) + 1.0)  # avoid a zero-width reference
    return nadir + 0.01 * span, nadir


def _hypervolume(F: np.ndarray, ref_point: np.ndarray) -> float:
    """Hypervolume dominated by front F (minimize-form) under ref_point. Points
    are clipped into the reference box so a stray point beyond it can't make the
    indicator misbehave."""

    return float(HV(ref_point=ref_point)(np.minimum(F, ref_point)))


def run_generations(
    algorithm: Algorithm,
    problem: PipeSizingProblem,
    n_gen: int,
    description: str = "Optimising",
    hv_nadir: np.ndarray | None = None,
) -> tuple[list[dict[str, float]], np.ndarray | None]:
    """Advance `algorithm` by n_gen generations (in place).

    Returns (history, hv_nadir). Each history entry holds the per-generation best
    value of each objective in problem.objective_order. For MULTI-objective runs
    it also carries `hypervolume` (front quality - the real convergence signal,
    since the per-objective extremes are pinned by the seeded corner solutions)
    and `n_nondominated`. `hv_nadir` is threaded back in so the hypervolume scale
    is consistent across successive batches.

    Displays a progress bar (one tick per generation)."""

    multi = problem.n_obj > 1
    history: list[dict[str, float]] = []
    per_gen_F: list[np.ndarray] = []

    for _ in tqdm(range(n_gen), desc=description, unit="gen"):
        algorithm.next()
        F = algorithm.opt.get("F")
        entry = {name: float(F[:, i].min()) for i, name in enumerate(problem.objective_order)}
        if multi:
            entry["n_nondominated"] = int(F.shape[0])
            per_gen_F.append(F)
        history.append(entry)

    if multi and per_gen_F:
        ref_point, hv_nadir = _reference_point(np.vstack(per_gen_F), hv_nadir)
        for entry, F in zip(history, per_gen_F):
            entry["hypervolume"] = _hypervolume(F, ref_point)

    return history, hv_nadir


def front_from_algorithm(algorithm: Algorithm, problem: PipeSizingProblem, constraints: ConstraintObject) -> list[Solution]:
    """Build the list of Solutions from the algorithm's current population.

    `algorithm.opt` collapses to a single individual whenever no feasible
    solution has been found yet (pymoo ranks by constraint violation first in
    that case), which would leave the Decision Agent with nothing to choose
    between. Instead, take the non-dominated front (by objectives) of the
    feasible individuals in the current population, or of the whole
    population if none are feasible yet.
    """

    pop = algorithm.pop
    F = pop.get("F")
    cv = pop.get("CV").flatten()
    feasible_mask = cv <= 0

    candidate_idx = np.where(feasible_mask)[0] if feasible_mask.any() else np.arange(len(pop))
    front_idx = NonDominatedSorting().do(F[candidate_idx], only_non_dominated_front=True)
    selected_idx = candidate_idx[front_idx]

    solutions: list[Solution] = []
    for x in np.atleast_2d(pop.get("X")[selected_idx]):
        decision_variables = problem.decode(x)
        objectives, margins, violations, _sim = evaluate(
            decision_variables, constraints, problem.pipe_lengths, problem.soft_objective_names
        )
        feasible = all(m <= 0 for m in margins) if margins else True
        solutions.append(
            Solution(
                decision_variables=decision_variables,
                objectives=objectives,
                constraint_violations=violations,
                feasible=feasible,
            )
        )
    return solutions
