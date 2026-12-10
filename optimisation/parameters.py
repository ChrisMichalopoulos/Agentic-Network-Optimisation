"""Central registry of optimization parameters.

Single source of truth for which parameters (pressure, velocity, cost, ...)
can appear in hard/soft constraints, what their default
unit and scope are, and which direction "better" points for use as an
objective. To add a new constraint/objective type, add one entry here -
schemas, agents, and objective functions all read from this registry instead
of hardcoding parameter names.
"""

from typing import Literal

from pydantic import BaseModel

Scope = Literal["node", "pipe", "network"]
Direction = Literal["minimize", "maximize"]


class ParameterSpec(BaseModel):
    name: str
    unit: str
    scope: Scope
    direction: Direction
    description: str = ""


PARAMETER_REGISTRY: dict[str, ParameterSpec] = {
    "pressure": ParameterSpec(
        name="pressure",
        unit="m",
        scope="node",
        direction="maximize",
        description="Hydraulic pressure at a node.",
    ),
    "velocity": ParameterSpec(
        name="velocity",
        unit="m/s",
        scope="pipe",
        direction="minimize",
        description="Flow velocity in a pipe.",
    ),
    "cost": ParameterSpec(
        name="cost",
        unit="EURO",
        scope="network",
        direction="minimize",
        description="Total network cost (capital + operational).",
    ),
}


def get_parameter(name: str) -> ParameterSpec:
    """Look up a parameter's spec, raising a clear error if it is unknown."""

    try:
        return PARAMETER_REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(PARAMETER_REGISTRY))
        raise ValueError(f"Unknown parameter '{name}'. Available parameters: {available}") from None


def is_known_parameter(name: str) -> bool:
    return name in PARAMETER_REGISTRY


def known_parameters() -> list[str]:
    return sorted(PARAMETER_REGISTRY)
