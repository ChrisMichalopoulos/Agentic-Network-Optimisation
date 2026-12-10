"""Scoring for the per-agent case suites.

Translation: compares the extracted constraints against gold, as sets of typed
items, and reports precision / recall / F1. Cost is always an objective in the
pipeline, so cost constraints are ignored in the comparison (their presence does
not change behaviour). Float values are matched within a small tolerance.

Preference: compares the elicited criteria-weight ordering against a gold ordering
(which criterion the user prioritised), since exact weights depend on the intensity
the model infers whereas the ordering is the decision-relevant signal.
"""

import re

import numpy as np

from config import MAX_PARETO_SOLUTIONS
from optimisation.algorithms import _hypervolume, _reference_point
from optimisation.pareto import cap_front
from schemas.constraint import ConstraintObject, PreferenceModel
from schemas.solution import ParetoFront

_TOL = 0.51  # values within this are considered equal (e.g. 30 vs 30.0, minor rounding)


def _hard_key(c: dict) -> tuple:
    return (c["parameter"], c["operator"], round(float(c["value"])), c.get("node_or_pipe"))


def _soft_key(c: dict) -> tuple:
    return (c["parameter"], round(float(c["target"])), c.get("node_or_pipe"))


def _hard_items(hard: list[dict]) -> set[tuple]:
    return {_hard_key(c) for c in hard if c["parameter"] != "cost"}


def _soft_items(soft: list[dict]) -> set[tuple]:
    return {_soft_key(c) for c in soft if c["parameter"] != "cost"}


def _match(pred: set[tuple], gold: set[tuple], is_hard: bool) -> tuple[int, int, int]:
    """True/false positives/negatives, tolerating small numeric differences."""

    remaining = list(gold)
    tp = 0
    for p in pred:
        for i, g in enumerate(remaining):
            same_labels = p[0] == g[0] and (p[1] == g[1] if is_hard else True) and p[-1] == g[-1]
            value_close = abs(p[2] - g[2]) <= _TOL if is_hard else abs(p[1] - g[1]) <= _TOL
            if same_labels and value_close:
                tp += 1
                remaining.pop(i)
                break
    fp = len(pred) - tp
    fn = len(remaining)
    return tp, fp, fn


def score_translation(predicted: ConstraintObject, gold: dict) -> dict:
    """Per-case constraint-extraction score plus the network-selection check."""

    pred = predicted.model_dump()
    tp_h, fp_h, fn_h = _match(_hard_items(pred["hard"]), _hard_items(gold.get("hard", [])), is_hard=True)
    tp_s, fp_s, fn_s = _match(_soft_items(pred["soft"]), _soft_items(gold.get("soft", [])), is_hard=False)
    tp, fp, fn = tp_h + tp_s, fp_h + fp_s, fn_h + fn_s

    from networks import resolve_network

    gold_net = gold.get("network")
    network_ok = gold_net is None or predicted.network_file == resolve_network(gold_net)

    return {"tp": tp, "fp": fp, "fn": fn, "network_ok": network_ok}


def prf(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def score_preference(pref: PreferenceModel | None, gold_order: list[str]) -> bool:
    """True when the elicited weight ordering matches the gold priority ordering.
    `gold_order` lists criteria most-important first; ties (equal weights) match a
    gold_order of a single element '=' meaning 'no preference'."""

    if gold_order == ["="]:
        return pref is None or len(set(pref.weights.values())) <= 1
    if pref is None or not pref.weights:
        return False
    ranked = [c for c, _ in sorted(pref.weights.items(), key=lambda kv: kv[1], reverse=True)]
    return ranked[: len(gold_order)] == gold_order


def _pref_weights(pref: PreferenceModel | None, criteria: list[str]) -> dict[str, float]:
    """The elicited weights, or equal weights when no preference was elicited."""

    if pref is not None and pref.weights:
        return pref.weights
    return {c: 1.0 / len(criteria) for c in criteria}


def score_preference_range(pref: PreferenceModel | None, gold_weights: dict[str, list[float]]) -> bool:
    """True when every criterion's elicited weight falls inside its gold band.
    This tests the STRENGTH of the preference (Saaty intensity), not just the order;
    non-overlapping bands also imply the correct ordering. A None preference is
    treated as equal weights (so it only passes 'equally important' cases)."""

    weights = _pref_weights(pref, list(gold_weights))
    return all(lo <= weights.get(c, -1.0) <= hi for c, (lo, hi) in gold_weights.items())


def preference_band_error(pref: PreferenceModel | None, gold_weights: dict[str, list[float]]) -> float:
    """Mean absolute distance of each elicited weight from its gold band centre -
    a finer, continuous companion to the pass/fail band check (0.0 = dead centre)."""

    weights = _pref_weights(pref, list(gold_weights))
    errors = [abs(weights.get(c, 0.0) - (lo + hi) / 2) for c, (lo, hi) in gold_weights.items()]
    return round(sum(errors) / len(errors), 3) if errors else 0.0


# --------------------------------------------------------------------------- #
# Optimisation: front quality vs a long deterministic reference (+ published optima)
# --------------------------------------------------------------------------- #
HV_CONVERGED = 0.95   # multi-objective: agent HV within 5% of the reference -> converged
COST_CONVERGED = 1.02  # single-objective: agent best cost within 2% of the reference -> converged


def _obj_matrix(front: ParetoFront, keys: list[str]) -> np.ndarray:
    return np.array([[s.objectives[k] for k in keys] for s in front.solutions], dtype=float)


def _best_feasible_cost(front: ParetoFront) -> float | None:
    feasible = [s.objectives["cost"] for s in front.solutions if s.feasible and "cost" in s.objectives]
    return min(feasible) if feasible else None


def score_optimisation(
    agent_front: ParetoFront, reference_front: ParetoFront, published_optimum: float | None = None
) -> dict:
    """How good is the agent's front vs a long deterministic reference run.

    Multi-objective: hypervolume ratio HV(agent)/HV(reference), both scored against
    a common reference point (1.0 = matched the best achievable). Single-objective:
    the ratio of best feasible cost. `converged` flags whether the agent reached the
    reference's quality. When `published_optimum` is given, also reports the best
    feasible cost relative to the known benchmark optimum.

    BOTH fronts are capped to MAX_PARETO_SOLUTIONS before the hypervolume is taken,
    because hypervolume grows with the NUMBER of points as well as their quality. The
    agent is capped at MAX_PARETO_SOLUTIONS by design (optimisation_agent calls
    cap_front before returning), while a reference run keeps everything it finds -
    200 solutions in the Hanoi fixtures - so an uncapped comparison charges the agent
    for a limit the system imposes on it. Measured size of that penalty: scoring a
    reference front against ITSELF after capping gives 0.9797, not 1.0, so ~2 points
    of every ratio were point-count rather than quality. It mattered: o1_hanoi_multi
    scored 0.9408 and was marked not-converged against a 0.95 threshold, where
    like-for-like it is ~0.96.

    Capping the reference to the AGENT's actual count would overcorrect - a degenerate
    1-solution agent front would then be compared against a 1-solution reference and
    score ~1.0, hiding a total failure. The agent is allowed up to
    MAX_PARETO_SOLUTIONS, so that allowance is what the reference is held to.
    """

    if not agent_front.solutions or not reference_front.solutions:
        return {"error": "empty front", "converged": False}

    keys = list(agent_front.solutions[0].objectives.keys())
    res: dict = {
        "n_obj": len(keys),
        "n_agent": len(agent_front.solutions),
        "n_reference": len(reference_front.solutions),
    }

    if len(keys) > 1:
        # Size-match the fronts (see the docstring): the agent cannot exceed
        # MAX_PARETO_SOLUTIONS, so neither may the reference it is scored against.
        agent_scored = cap_front(agent_front, MAX_PARETO_SOLUTIONS, keys)
        reference_scored = cap_front(reference_front, MAX_PARETO_SOLUTIONS, keys)
        res["n_reference_scored"] = len(reference_scored.solutions)
        A, R = _obj_matrix(agent_scored, keys), _obj_matrix(reference_scored, keys)
        ref_point, _ = _reference_point(np.vstack([A, R]))
        hv_a, hv_r = _hypervolume(A, ref_point), _hypervolume(R, ref_point)
        ratio = hv_a / hv_r if hv_r > 0 else None
        res.update({"hv_agent": round(hv_a, 3), "hv_reference": round(hv_r, 3),
                    "hv_ratio": round(ratio, 4) if ratio is not None else None})
        res["converged"] = bool(ratio is not None and ratio >= HV_CONVERGED)
    else:
        ca, cr = _best_feasible_cost(agent_front), _best_feasible_cost(reference_front)
        ratio = ca / cr if (ca and cr) else None
        res.update({"best_cost_agent": ca, "best_cost_reference": cr,
                    "cost_ratio_vs_reference": round(ratio, 4) if ratio is not None else None})
        res["converged"] = bool(ratio is not None and ratio <= COST_CONVERGED)

    if published_optimum:
        ca = _best_feasible_cost(agent_front)
        res["published_optimum"] = published_optimum
        res["cost_ratio_vs_optimum"] = round(ca / published_optimum, 4) if ca else None
    return res


# --------------------------------------------------------------------------- #
# Explainability: gold-free groundedness of the narrative vs the deterministic facts
# --------------------------------------------------------------------------- #
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_REQUIRED_SECTIONS = ["choose this if", "how the designs relate", "bottom line"]


def _extract_numbers(text: str) -> list[float]:
    out: list[float] = []
    for tok in _NUM_RE.findall(text or ""):
        try:
            out.append(float(tok.replace(",", "")))
        except ValueError:
            pass
    return out


def _facts_numbers(obj) -> set[float]:
    """Every numeric value anywhere in the fact sheet (the allowed 'ground truth')."""

    if isinstance(obj, bool):
        return set()
    if isinstance(obj, (int, float)):
        return {float(obj)}
    if isinstance(obj, dict):
        return set().union(*(_facts_numbers(v) for v in obj.values())) if obj else set()
    if isinstance(obj, (list, tuple)):
        return set().union(*(_facts_numbers(v) for v in obj)) if obj else set()
    return set()


def _is_grounded(n: float, allowed: set[float]) -> bool:
    """A narrative number is grounded if it matches a fact value within tolerance
    (absolute 0.5 for small ints, 2% relative for large figures like cost)."""

    return any(abs(n - a) <= max(0.5, 0.02 * abs(a)) for a in allowed)


def score_explainability(narrative: str, facts: dict) -> dict:
    """Gold-free metrics for one narrative against its fact sheet.

    - groundedness: fraction of the narrative's numbers that trace back to a fact
      value (within tolerance). Low => the model invented figures. This is the core
      'the LLM only narrates' check.
    - structure: fraction of the required decision sections present.
    - region_mentions: how many 'Region N' references (a spatial-grounding proxy).
    NOTE: number matching is APPROXIMATE (legitimate rounding or 'X million'
    phrasing can misflag); inspect `ungrounded_numbers` to see what was flagged.
    """

    text = narrative or ""
    allowed = _facts_numbers(facts) | {float(i) for i in range(1, 12)}  # + option/region indices

    nums = _extract_numbers(text)
    ungrounded = [n for n in nums if not _is_grounded(n, allowed)]
    groundedness = 1.0 - len(ungrounded) / len(nums) if nums else 1.0

    low = text.lower()
    missing = [s for s in _REQUIRED_SECTIONS if s not in low]

    return {
        "n_numbers": len(nums),
        "groundedness": round(groundedness, 3),
        "n_ungrounded": len(ungrounded),
        "ungrounded_numbers": sorted({round(n, 2) for n in ungrounded})[:20],
        "structure": round(1.0 - len(missing) / len(_REQUIRED_SECTIONS), 3),
        "missing_sections": missing,
        "region_mentions": len(re.findall(r"region\s+\d+", low)),
        "word_count": len(text.split()),
    }


# --------------------------------------------------------------------------- #
# Explainability: typed grounding (replaces the loose number match above for
# reporting; score_explainability is kept so stored scores stay reproducible)
# --------------------------------------------------------------------------- #
# A number token with an optional k/M scale word. A hyphen glued to a word
# ("node-419") is not a minus sign, so the sign is resolved separately.
_TOKEN_RE = re.compile(r"(?<![\w.])(-|−)?(\d[\d,]*(?:\.\d+)?)(?:\s?(k|K|M|million|bn)\b)?")
_SCALE = {"k": 1e3, "K": 1e3, "M": 1e6, "million": 1e6, "bn": 1e9}
# The number names a network element, option or region ("node 257", "pipes 101, 105 and 107",
# "Regions 1-4", "Option 3", "zone 1/2"), not a quantity.
_ID_CONTEXT = re.compile(
    r"(?:node|pipe|region|option|zone|junction|link|tier)s?[:\s]*"
    r"(?:[#`*(\s]*\d+[`*)]*\s*(?:,|and|or|/|–|-|&|to)?\s*)*[#`*(\s]*$"
)
_LIST_NUMBER = re.compile(r"^\s*(?:#+\s*|\*\*|\*\s|-\s)*\d+[.)]")   # "1." / "### 4)" list numbering
_APPROX = re.compile(r"(~|≈|about|around|roughly|approximately|nearly|almost|over|under|just)\s*\$?\s*$")


def _fact_leaves(obj, key: str = "") -> list[tuple[str, float]]:
    """(leaf key, value) for every numeric value in the fact sheet."""

    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [(key, float(obj))]
    if isinstance(obj, dict):
        return [leaf for k, v in obj.items() for leaf in _fact_leaves(v, str(k))]
    if isinstance(obj, (list, tuple)):
        return [leaf for v in obj for leaf in _fact_leaves(v, key)]
    return []


def _fact_ids(obj, out: set[float]) -> set[float]:
    """Numbers inside the fact sheet's TEXT values: pipe/node IDs, region names, option labels."""

    if isinstance(obj, dict):
        for k, v in obj.items():
            _fact_ids(k, out)
            _fact_ids(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _fact_ids(v, out)
    elif isinstance(obj, str):
        out.update(float(x) for x in re.findall(r"\d+(?:\.\d+)?", obj))
    return out


def _ulp(digits: str, scale: float) -> float:
    """One unit in the last place the narrative wrote ("5.92" -> 0.01, "$600k" -> 100k)."""

    if "." in digits:
        unit = 10.0 ** -len(digits.split(".")[1])
    else:
        bare = digits.replace(",", "")
        unit = 10.0 ** (len(bare) - len(bare.rstrip("0"))) if bare.strip("0") else 1.0
    return unit * scale


def _same_number(n: float, v: float, ulp: float) -> bool:
    """n is v as written: rounded to the narrative's precision, or truncated to it
    ("$3,853,837" for 3,853,837.998). Sign-insensitive: "a deficit of 5.92 m" = -5.92."""

    n, v = abs(n), abs(v)
    return abs(n - v) <= 0.5 * ulp + 1e-9 or 0 <= v - n < ulp


def score_explainability_typed(narrative: str, facts: dict) -> dict:
    """Classify every number in a narrative against its fact sheet.

    - grounded_value: matches a numeric fact at the precision written (k/M expanded,
      sign optional because narratives often say "a deficit of 5.92 m").
    - grounded_id: an element/option/region identifier that exists in the fact sheet.
    - derived: not a fact, but the difference (or % difference) between two facts of
      the SAME kind (e.g. two option costs) - arithmetic the narrator did itself.
    - unsupported: none of the above (an ID absent from the facts counts here too).
    List numbering ("1.", "### 4)") is structure, not a claim, and is not counted.

    Reported shares: groundedness = (value + id) / counted; traceability adds derived.
    """

    text = narrative or ""
    leaves = _fact_leaves(facts)
    values = [v for _, v in leaves]
    ids = _fact_ids(facts, set())
    n_options = len(facts.get("options", [])) if isinstance(facts, dict) else 0
    ids.update(float(i) for i in range(1, n_options + 1))

    by_key: dict[str, list[float]] = {}
    for k, v in leaves:
        by_key.setdefault(k, []).append(v)
    diffs, pcts = [], []
    for vs in by_key.values():
        vs = sorted(set(vs))
        for i, a in enumerate(vs):
            for b in vs[i + 1:]:
                diffs.append(b - a)
                if a:
                    pcts.append(100 * (b - a) / abs(a))
                if b:
                    pcts.append(100 * (b - a) / abs(b))

    counts = {"grounded_value": 0, "grounded_id": 0, "derived": 0, "unsupported": 0}
    unsupported: list[str] = []
    for line in text.splitlines():
        lead = _LIST_NUMBER.match(line)
        for m in _TOKEN_RE.finditer(line):
            if lead and m.start(2) < lead.end():
                continue  # list numbering
            sign, digits, unit = m.group(1), m.group(2), m.group(3)
            n = float(digits.replace(",", "")) * (_SCALE[unit] if unit else 1.0)
            if sign and m.start() > 0 and line[m.start() - 1].isalnum():
                sign = None  # "node-419"
            before = line[:m.start()].lower()
            after = line[m.end():m.end() + 3]
            ulp = _ulp(digits, _SCALE[unit] if unit else 1.0)
            is_value = any(_same_number(n, v, ulp) for v in values)
            plain_int = not unit and "." not in digits and not before.rstrip().endswith("$") \
                and not after.lstrip().startswith("%")
            # An identifier: a plain integer that names an element/option/region in the facts.
            # Explicit context ("node 257", "pipes 101, 105") decides it; without context
            # ("notably 329, 131", "on top of 349/338") it counts as an ID only when it is
            # not also a fact value, so a quantity is never credited as an ID by accident.
            if plain_int and n in ids and (_ID_CONTEXT.search(before[-80:]) or not is_value):
                cat = "grounded_id"
            else:
                if _APPROX.search(before[-15:]):  # "~$941k", "about 4 m": allow 5%
                    is_value = any(abs(abs(n) - abs(v)) <= max(0.5 * ulp, 0.05 * abs(n)) for v in values)
                if is_value:
                    cat = "grounded_value"
                elif after.lstrip().startswith("%") and any(abs(n - p) <= max(0.5 * ulp, 0.05) for p in pcts):
                    cat = "derived"
                elif any(_same_number(n, d, ulp) or abs(n - d) <= 0.005 * abs(n) for d in diffs):
                    cat = "derived"
                else:
                    cat = "unsupported"
            counts[cat] += 1
            if cat == "unsupported":
                unsupported.append(f"[{m.group().strip()}] " + line[max(0, m.start() - 40):m.end() + 15].strip())

    counted = sum(counts.values())
    share = (lambda k: round(counts[k] / counted, 3) if counted else None)
    return {
        "n_counted": counted,
        **counts,
        "groundedness": round((counts["grounded_value"] + counts["grounded_id"]) / counted, 3) if counted else 1.0,
        "traceability": round(1 - counts["unsupported"] / counted, 3) if counted else 1.0,
        "derived_share": share("derived"),
        "unsupported_share": share("unsupported"),
        "unsupported_examples": unsupported[:15],
    }


def explainability_divergence(text_a: str, text_b: str) -> dict:
    """How much two narratives differ (e.g. text-only vs text+image for one model).
    Jaccard DISTANCE of their number sets and word sets: 0 = identical, 1 = disjoint.
    A near-0 number_divergence means the image barely changed what was said."""

    def jaccard_distance(sa: set, sb: set) -> float:
        if not sa and not sb:
            return 0.0
        return round(1.0 - len(sa & sb) / len(sa | sb), 3)

    na = {round(n, 2) for n in _extract_numbers(text_a)}
    nb = {round(n, 2) for n in _extract_numbers(text_b)}
    return {
        "number_divergence": jaccard_distance(na, nb),
        "word_divergence": jaccard_distance(set((text_a or "").lower().split()), set((text_b or "").lower().split())),
    }
