"""Per-run LLM usage tracking: which model handled each call and how many tokens.

A lightweight, thread-safe module-level accumulator. The orchestrator calls
`reset()` at the start of a run; each agent's LLM call records one row via
`record(...)`; the AuditLogger reads `snapshot()` (every call) and `summary()`
(per-model + grand-total rollup) into the AuditTrail. Recording is best-effort and
never raises - a call whose response carries no usable usage just logs zero tokens,
so instrumentation can't break a run.
"""

import threading

_RECORDS: list[dict] = []
_LOCK = threading.Lock()


def reset() -> None:
    """Clear the accumulator (call once at the start of a pipeline run)."""

    with _LOCK:
        _RECORDS.clear()


def _int(value) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def record(agent: str, model: str, usage, latency_s: float) -> None:
    """Log one LLM call. `usage` is the OpenAI-style usage object/dict (or None);
    token fields are read defensively so a Mock/None can't raise."""

    get = usage.get if isinstance(usage, dict) else (lambda k: getattr(usage, k, None))
    prompt = _int(get("prompt_tokens")) if usage is not None else 0
    completion = _int(get("completion_tokens")) if usage is not None else 0
    total = _int(get("total_tokens")) if usage is not None else 0
    if not total:
        total = prompt + completion

    with _LOCK:
        _RECORDS.append({
            "agent": agent,
            "model": model,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
            "latency_s": round(float(latency_s), 2),
        })


def snapshot() -> list[dict]:
    """Every recorded call, in order (one 'listing' per LLM call)."""

    with _LOCK:
        return [dict(r) for r in _RECORDS]


def summary() -> dict:
    """Per-model rollup (calls, tokens, latency) plus a grand total."""

    with _LOCK:
        records = [dict(r) for r in _RECORDS]

    per_model: dict[str, dict] = {}
    for r in records:
        m = per_model.setdefault(
            r["model"], {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "latency_s": 0.0}
        )
        m["calls"] += 1
        for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
            m[k] += r[k]
        m["latency_s"] = round(m["latency_s"] + r["latency_s"], 2)

    total = {
        "calls": len(records),
        "prompt_tokens": sum(r["prompt_tokens"] for r in records),
        "completion_tokens": sum(r["completion_tokens"] for r in records),
        "total_tokens": sum(r["total_tokens"] for r in records),
        "latency_s": round(sum(r["latency_s"] for r in records), 2),
    }
    return {"per_model": per_model, "total": total}
