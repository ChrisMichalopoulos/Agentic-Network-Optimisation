"""Global configuration and thresholds for the multi-agent hydraulic optimization system."""

import os
from dotenv import load_dotenv

from networks import resolve_network

load_dotenv()

# --- OpenRouter (single multi-provider gateway) ---
# Used by the Explainability Agent, so its narration model can be swapped across
# providers (OpenAI / Anthropic / Google / ...) by changing one env var. Without
# OPENROUTER_API_KEY the agent returns its deterministic Markdown summary instead.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# --- Network selection ---
# Pick the active network by name (must be a key in networks.NETWORKS),
# or supply a direct path to a .inp file.
NETWORK = "hanoi" 
NETWORK_FILE = resolve_network(NETWORK)

# --- LLM ---
LLM_MAX_TOKENS = 1000

# --- DeepSeek (reasoning model, used by Translation + Optimisation Agents) ---
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
TRANSLATION_LLM_MODEL = "deepseek-reasoner"
OPTIMISATION_LLM_MODEL = "deepseek-reasoner"
# The optimisation decision reasons over a whole batch's convergence history (up to
# ~50 generations of hypervolume + non-dominated counts). deepseek-reasoner spends
# max_tokens on its reasoning_content BEFORE emitting the tool call, and that
# reasoning runs right up against the shared 1000-token cap for a large batch - so
# the response truncates before the tool call and the agent silently terminates.
# Give it its own, generous budget.
OPTIMISATION_MAX_TOKENS = 4000
# The option comparison narrates every suggested design (objectives + hydraulics +
# per-pipe diffs), so it needs a larger output budget than the default 1000.
EXPLAINABILITY_MAX_TOKENS = 4000
# The Explainability Agent narrates the option comparison (and, when maps exist,
# looks at them) with a single VISION-capable model, routed through OpenRouter -
# so you can swap providers by pointing EXPLAINABILITY_VISION_MODEL at any
# OpenRouter slug (e.g. "anthropic/claude-sonnet-5", "google/gemini-3.1-pro-preview",
# "openai/gpt-5.5"). The model must be vision-capable (it also handles the
# text-only path when no maps are generated).
EXPLAINABILITY_VISION_MODEL = os.getenv("EXPLAINABILITY_VISION_MODEL", "anthropic/claude-sonnet-5")

# --- Orchestrator ---
# "agentic": Main Agent routing is an LLM-driven LangGraph (relax / adjust / accept).
# "fixed":   the original deterministic for/if retry loop (used for ablation).
ORCHESTRATOR_MODE = "agentic"
ROUTER_LLM_MODEL = "deepseek-reasoner"
RELAXATION_LLM_MODEL = "deepseek-reasoner"
MAX_RELAX_FRACTION = 0.5        # a reasoned relaxation may loosen a bound by at most this fraction
# A relaxation must clear the OBSERVED violation margin, times this safety factor.
# Loosening by less than the margin provably cannot restore feasibility - the best
# design found still misses the bound by that much - so a sequence of timid
# relaxations converges to a value that is STILL infeasible (observed on Hanoi:
# 55 -> 52.23 -> 51.27 -> 50.92 -> 50.76, asymptoting above the 49.62 m the network
# can physically deliver). The margin sets a deterministic floor under the step; the
# LLM still chooses WHICH constraint to loosen, and justifies it.
RELAX_MARGIN_SAFETY = 1.05

# --- Problem framing ---
# A hard "pressure >= X" bound with NO soft pressure target leaves cost as the only
# objective. That is a legitimate problem - it is the classic least-cost benchmark
# formulation - but it is degenerate as decision support: a single objective has ONE
# optimum, so the run returns one design, sitting exactly on the constraint boundary
# because any spare pressure is spare money. There is then nothing for the
# Explainability, Preference or Decision agents to work with (one option, one map),
# and the design has zero headroom, so it fails validation by construction.
#
# With this enabled, a run that states a hard pressure bound and no pressure target
# gets a soft target mirroring that bound, which makes the problem bi-objective
# (cost vs pressure deficit) and produces a real trade-off front.
#
# Measured on Hanoi, hard bound >= 30 m in both cases:
#     no soft target : GA,       1 design,  pick 6,838,487, min pressure 30.02 m, robustness 0.55
#     soft at 30 m   : NSGA-II, 60 designs, pick 8,182,872, min pressure 37.78 m, robustness 0.99
# The selected design gains ~7.8 m of headroom, which is what robustness is made of.
#
# NB the target is set EQUAL to the hard bound, not above it. Offsetting it upward
# does nothing measurable: the deficit objective scores deviation from whatever
# target is set, so moving the target re-centres that axis without changing the
# front's shape, and TOPSIS picks a similar RELATIVE position either way (measured:
# a 35 m target gave min pressure 35.79 m and robustness 0.98 - slightly down, within
# search noise). Headroom is governed by WHERE ON THE FRONT selection lands, not by
# the objective's reference point.
#
# Set False to restore the single-objective behaviour (needed to demonstrate that
# cost-optimal designs cannot survive plausible ageing).
ENSURE_SOFT_PRESSURE_TARGET = True

# --- Thresholds ---
ROBUSTNESS_THRESHOLD = 0.80     # fraction of scenarios that must pass
MAX_ITERATIONS = 5              # max retry loops in Main Agent
MAX_TRANSLATION_RETRIES = 3     # max LLM retries in Translation Agent
MAX_TRANSLATION_CLARIFICATIONS = 2  # max clarifying questions to the user
MAX_TRANSLATION_TURNS = 12      # max turns in the conversational translation loop (cost safety net)
MAX_PREFERENCE_TURNS = 8        # max turns in the post-optimisation preference (AHP) elicitation

# --- Validation scenarios ---
# The Validation Agent stress-tests the selected design under uncertain future
# conditions: each scenario applies a NEGATIVE perturbation to the design's pipe
# diameters (a half-normal fractional decrease, modelling aging / tuberculation /
# manufacturing under-tolerance), re-simulates, and passes the scenario only if
# every hard constraint (principally the minimum service pressure at each demand
# node) still holds. Robustness = fraction of scenarios passed.
N_VALIDATION_SCENARIOS = 100
# Half-normal calibration: a VALIDATION_DIAMETER_DROP fractional decrease is the
# VALIDATION_DROP_PERCENTILE quantile of the perturbation (e.g. a 3.5% drop is the
# 95th percentile). The scale is derived from these in scenario_generator; the pair
# gives mean loss = sigma*sqrt(2/pi) and stdev = sigma*sqrt(1-2/pi), so severity and
# spread cannot be set independently - a half-normal has ONE parameter.
#
# CALIBRATION, AND WHY THIS IS 0.035 AND NOT 0.10
# Head loss goes roughly as D^-4.87, so a small diameter cut is a large pressure
# cut, and the parameter must be judged in PRESSURE terms rather than diameter
# terms. Measured on Hanoi (cheapest design on a 30 m front, nominal min 30.03 m):
#     -0.5% -> 28.30 m    -1% -> 26.52 m    -2% -> 22.80 m    -4% -> 17.35 m
# The previous 0.10 means a 4.07% MEAN loss, i.e. ~12.9 m of pressure against a
# VALIDATION_PRESSURE_MARGIN of 5 m. Only the dearest ~third of a front could then
# reach ROBUSTNESS_THRESHOLD, and a cost-optimal design scored ~0 NECESSARILY - it
# sits on the constraint boundary by construction, so it has no headroom to lose.
# Single-objective runs, whose only design IS the cost optimum, could therefore
# never pass, and the orchestration loop burned its whole iteration budget on a gate
# no available action could satisfy.
# 0.035 gives a 1.42% mean loss, ~5 m on that design - centred on the margin, so the
# test straddles the decision boundary and separates designs by cost instead of
# failing nearly all of them.
#
# CAVEAT TO STATE IN THE PAPER: this is calibrated for DISCRIMINATION against
# measured pressure response, not derived from a cited tuberculation rate over a
# stated design horizon. It is an experimental setting. The physically grounded
# alternative is to fix a horizon, cite an ageing rate, and derive the number - or to
# model ageing as Hazen-Williams roughness decline, which is the conventional
# approach and far gentler in pressure terms than shrinking bore.
VALIDATION_DIAMETER_DROP = 0.035
VALIDATION_DROP_PERCENTILE = 0.95
VALIDATION_SEED = 1             # fixed so a design's robustness score is reproducible
# Validation checks pressure against a DEGRADED-service (contingency) floor, not the
# exact design pressure: it would be unfair to fail a cost-optimal design - sized
# with little headroom - the instant a diameter shrinks. The floor is the run's
# pressure requirement (hard bound or soft target) minus this margin, clamped >= 0.
# So a design may dip up to this many metres below the design pressure under stress
# and still pass; set to 0.0 to validate against the exact design pressure.
VALIDATION_PRESSURE_MARGIN = 5.0  # metres
# How far BELOW what the network can actually deliver a relaxed bound is placed
# (above, for a "<=" bound). Defaults to VALIDATION_PRESSURE_MARGIN, which is not a
# coincidence: validation checks the design against `bound - margin` after
# degradation, so a bound set one margin inside the achievable limit is the tightest
# one for which a design can both satisfy the requirement AND survive the robustness
# test.
#
# WHY NOT JUST THE MINIMUM
# Sized to the bare minimum, a relaxation admits exactly the one design that
# prompted it, sitting precisely ON the new bound with no headroom - so the next
# iteration fails validation and nothing has been gained. Observed: a 50 m
# requirement on Hanoi relaxed to 49.95 m (0.05 m), and a 55 m requirement relaxed
# to 49.36 m, leaving 0.26 m of slack and robustness 0.00. With the headroom the
# same 50 m case relaxes to about 44.96 m, which a design can actually meet with
# room to degrade.
#
# This is a LARGER liberty with the user's stated requirement, so a run that relaxes
# must say so in its output, not only in the audit trail. Set to 0.0 to restore the
# minimal-relaxation behaviour.
RELAX_HEADROOM = VALIDATION_PRESSURE_MARGIN
# A relaxation steps the bound down (up, for "<=") by this fraction of its current
# value: a 50 m requirement becomes 45 m. Simple, proportional, and easy to state in
# a report - "your requirement was loosened by 10%" - which matters because a
# relaxation is a liberty taken with what the user asked for.
#
# It REPLACES sizing the step to the bare shortfall. The shortfall is often tiny
# (0.04 m on a 50 m Hanoi bound) and a step that size admits exactly the design that
# prompted it, with no slack to degrade, so the next iteration fails validation and
# nothing is gained. A proportional step is both larger and predictable.
#
# RELAX_HEADROOM still acts as a FLOOR: if 10% does not clear what the network can
# actually deliver plus that headroom, the step is widened until it does. Without
# that floor a strongly infeasible problem needs several rounds to converge, each
# costing a full optimise pass - the behaviour the deterministic sizing was added to
# end. Either way MAX_RELAX_FRACTION caps the total.
RELAX_STEP_FRACTION = 0.10

# --- Optimization defaults ---
DEFAULT_POP_SIZE = 100
DEFAULT_N_GEN = 200
MAX_PARETO_SOLUTIONS = 50        # cap before passing to Decision Agent

# --- Decision Agent: how many options to present ---
# The suggested set = N_COMPROMISE_ZONES clustered compromise zones PLUS the
# objective corners (2 on a bi-objective front), merged/deduplicated. So the option
# count is up to N_COMPROMISE_ZONES + n_objective_corners (e.g. 4 + 2 = up to 6).
N_COMPROMISE_ZONES = 4

# --- Region-of-interest bounds on the pressure objective ---
# The pressure objective saturates (soft clip) outside an "acceptable" band around
# the target, so NSGA-II concentrates its population near the target instead of
# mapping decision-irrelevant extremes - huge shortfalls or pointless over-design.
# Both are per-node MEAN deviation, in metres (same scale as the objective). Set
# very high to disable (e.g. for a full-front ablation).
MAX_PRESSURE_DEFICIT = 30     # generous: keeps the feasibility gradient over most of the search
MAX_PRESSURE_SURPLUS = 30     # headroom beyond this adds no value (avoids over-design)

# --- Optimisation Agent ReAct loop ---
OPTIMISATION_GEN_CHUNK = 20             # generations run per ReAct step
OPTIMISATION_REACT_MAX_ITERATIONS = 12  # max LLM decision points (must be large enough that
                                        # initial + iters*gen_chunk can reach MAX_TOTAL_GENERATIONS)
OPTIMISATION_MAX_TOTAL_GENERATIONS = 400  # hard cap, all chunks/restarts combined
# --- Deterministic terminate guard -----------------------------------------
# Stops the agent abandoning a search that is still improving. A deliberate early
# terminate (problem-SIZED runs only) is honoured once the search has plateaued for
# OPTIMISATION_PLATEAU_BATCHES CONSECUTIVE batches - "plateaued" meaning the
# relative gain across a batch is <= OPTIMISATION_HV_PLATEAU_TOL, measured by
# hypervolume for multi-objective runs and by best objective value for
# single-objective ones. Otherwise the terminate is vetoed and the run continues
# (still bounded by max_iterations / MAX_TOTAL_GENERATIONS).
#
# WHY CONSECUTIVE BATCHES, AND NOT A FRACTION OF THE BUDGET
# This guard used to also require OPTIMISATION_MIN_GEN_FRACTION (0.6) of the budget
# to be spent before any terminate was honoured. That was removed because:
#   * it is a PROXY for "still improving", while the plateau check measures the
#     thing directly - and the two can disagree;
#   * it is scale-dependent in the wrong direction. On 34-pipe Hanoi it forced ~70
#     generations past a GA that had already converged (the agent repeatedly said
#     terminate and was repeatedly vetoed, which reads as a convergence failure);
#     on a problem that genuinely needs its whole budget, stopping at 60% is just
#     as arbitrary;
#   * its original motivation had evaporated. It was added when Balerma scored
#     hv_ratio ~= 0.04, but the real cause was truncated reasoning producing no
#     tool call, which the agent read as intent to stop. That is fixed at source
#     (OPTIMISATION_MAX_TOKENS) and single-objective runs now have a real plateau
#     signal, so the floor was residual scaffolding.
#
# The streak accumulates on EVERY iteration, not only when a terminate is proposed,
# so a genuinely converged run is honoured at its first terminate request after two
# flat batches rather than paying a fixed penalty.
#
# TUNING, IF THIS MISBEHAVES LATER
#   Premature stops (a front that is clearly still improving)  -> raise
#     OPTIMISATION_PLATEAU_BATCHES to 3, or lower the TOL (a smaller tolerance makes
#     "plateaued" harder to claim).
#   Runs dragging on well past convergence                     -> raise the TOL, or
#     drop PLATEAU_BATCHES to 1 (single-batch evidence; noisier).
#   Disable the guard entirely                                 -> PLATEAU_BATCHES = 0.
#   Note one batch is OPTIMISATION_GEN_CHUNK generations (20-50 after sizing), so 2
#   batches is 40-100 generations of evidence. On a restart the streak resets: the
#   population is new, so earlier plateau evidence no longer applies.
OPTIMISATION_PLATEAU_BATCHES = 2        # consecutive flat batches before a stop is believed
# Restarts allowed while the front holds NO feasible solution. Past this the agent is
# forced to terminate, handing the problem back to the orchestrator - which is the only
# component that can relax a constraint.
#
# WHY THIS EXISTS
# An over-constrained problem has no feasible solution at ANY population size, so
# "no feasible solutions" is not evidence that the search was too small. The agent's
# rubric used to prescribe restart in exactly that situation and exclude terminate from
# it, which left no exit: observed behaviour was restart after restart with an ever
# larger population, consuming the whole generation budget on a requirement no design
# could meet. The rubric now says to terminate instead; this cap makes the behaviour
# bounded even when the model does not follow it.
#
# Set to 0 to forbid restarting on an infeasible front outright; raise it to give a
# genuinely under-sized search more than one second chance.
OPTIMISATION_MAX_INFEASIBLE_RESTARTS = 1
OPTIMISATION_HV_PLATEAU_TOL = 0.01      # <=1% gain over a batch counts as flat

# --- Initial NSGA-II parameter heuristic (scaling rules from problem size) ---
# When the Optimisation Agent is created without explicit pop_size/generations,
# it sizes them from the problem (n_pipes = n decision vars, n objectives) via
# optimisation.sizing.recommend_parameters. Tune the scaling here.
POP_SIZE_PER_VAR = 4              # pop_size grows ~this * number of pipes
POP_SIZE_PER_OBJECTIVE = 10       # + this * (n_objectives - 1)
POP_SIZE_BOUNDS = (40, 600)       # clamp
GENS_PER_VAR = 6                  # total generations grow ~this * number of pipes
GENS_BOUNDS = (50, 400)           # clamp
GEN_CHUNK_FRACTION = 6            # first/per-step chunk = total_gens // this
GEN_CHUNK_BOUNDS = (20, 50)       # clamp

