"""EPyT wrapper for running EPANET hydraulic simulations.

Decision variables represent pipe diameters (mm), keyed by pipe ID. All
EPANET calls are wrapped in try/except: solver failures must
be treated as constraint violations rather than raised to the caller as
unhandled exceptions.

Networks may be steady-state (.inp Duration = 0, a single hydraulic solve) or
an extended-period simulation (Duration > 0, many timesteps under a demand
pattern). Either way, `run_simulation` reports a SINGLE coherent snapshot: the
timestep at which the network's worst (lowest) nodal pressure is at its
minimum across the period - the network's worst bottleneck moment - rather
than only the final timestep, so a peak-demand hour mid-pattern cannot be
missed just because it isn't the last one computed. Every reported quantity
(pressure, head, velocity, flow) comes from that same timestep, so the
snapshot stays physically consistent (not an independent per-node envelope).
For a steady-state network this collapses to the single timestep, unchanged.
"""

import os
import warnings
from contextlib import redirect_stdout

import numpy as np
from epyt import epanet


class SimulationError(Exception):
    """Raised when EPANET fails to load the network or solve hydraulics."""


def _open(network_file: str):
    """Load a network, turning a parse/open failure into a readable SimulationError.

    When EPANET can't parse the .inp it still builds an empty project, and epyt's
    constructor then dies deep inside its own init with a bare
    `IndexError: list index out of range` (zero links) that says nothing about the
    real problem. EPANET's actual diagnosis went to the report file it writes
    beside the .inp, so surface that instead.
    """

    try:
        return epanet(network_file, display_msg=False)
    except Exception as exc:
        report = os.path.splitext(network_file)[0] + ".txt"
        detail = ""
        try:
            with open(report, encoding="utf-8", errors="replace") as fh:
                errors = [ln.strip() for ln in fh if "Error" in ln]
            detail = " " + " / ".join(errors) if errors else ""
        except OSError:
            pass
        raise SimulationError(f"EPANET could not load '{network_file}':{detail or f' {exc}'}") from exc


def _unload_quietly(d) -> None:
    """d.unload() deletes EPANET's per-network temp files (Windows-only cleanup).
    Under NSGA-II, every candidate evaluation shares the same network_file, so
    back-to-back load/unload cycles can race on the same temp filename; epyt
    already catches that failure internally, but prints "Could not delete ..."
    on every occurrence - up to tens of thousands of times over a GA run.
    Harmless (results are already computed and returned before this runs), so
    the print is swallowed here rather than left to flood the console."""

    with open(os.devnull, "w", encoding="utf-8") as devnull, redirect_stdout(devnull):
        d.unload()


class SimulationResult:
    """Hydraulic results at the network's worst timestep, keyed by node/pipe ID."""

    def __init__(
        self,
        junction_ids: list[str],
        pipe_ids: list[str],
        pressures: dict[str, float],
        heads: dict[str, float],
        velocities: dict[str, float],
        flows: dict[str, float],
        network_file: str | None = None,
    ):
        # Kept so consumers can resolve per-network settings (notably the nodes
        # excluded from network-wide constraints). Optional: tests build results
        # directly, and a result with no network simply has no exclusions.
        self.network_file = network_file
        self.junction_ids = junction_ids
        self.pipe_ids = pipe_ids
        self.pressures = pressures
        self.heads = heads
        self.velocities = velocities
        self.flows = flows


def run_simulation(network_file: str, decision_variables: dict[str, float] | None = None) -> SimulationResult:
    """Apply pipe diameters (mm) and run the hydraulic simulation.

    Returns the network's worst-timestep snapshot (see module docstring).

    Raises SimulationError if the network fails to load, an unknown pipe ID
    is given, or the EPANET solver fails.
    """

    d = None
    try:
        d = _open(network_file)

        # epyt (2.3.5.0) indexes its pump-status table by (status_code + 1);
        # EPANET's XFLOW status is code 5 -> index 6, but the table only has 6
        # entries (0-5), so any pump unable to supply enough flow crashes
        # getComputedHydraulicTimeSeries() with an IndexError. We never read
        # the status strings, so padding the table is a safe workaround that
        # doesn't require pinning a different epyt version.
        if len(d.TYPEPUMPSTATE) < 8:
            d.TYPEPUMPSTATE = list(d.TYPEPUMPSTATE) + [""] * (8 - len(d.TYPEPUMPSTATE))

        if decision_variables:
            for pipe_id, diameter_mm in decision_variables.items():
                idx = d.getLinkIndex(pipe_id)
                if idx == 0:
                    raise SimulationError(f"Unknown pipe ID '{pipe_id}'")
                d.setLinkDiameter(idx, diameter_mm)

        # EPANET reports solver-level conditions (e.g. "Pumps cannot deliver
        # enough flow or head") as a UserWarning per solve. During a GA search
        # this fires on almost every infeasible candidate - expected, and
        # already handled as data (feasibility margin / violation message), so
        # it's suppressed here rather than flooding the console.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            results = d.getComputedHydraulicTimeSeries()

        node_ids = d.getNodeNameID()
        junction_ids = [node_ids[i - 1] for i in d.getNodeJunctionIndex()]
        pipe_ids = d.getLinkPipeNameID()
        pipe_indices = [d.getLinkIndex(p) - 1 for p in pipe_ids]

        # The network's worst moment: the timestep where its lowest nodal
        # pressure is at its minimum across the whole simulated period. A
        # steady-state network (Duration=0) has exactly one timestep, so this
        # is a no-op there.
        pressure_ts = np.asarray(results.Pressure)  # (n_timesteps, n_nodes)
        worst_t = int(np.argmin(pressure_ts.min(axis=1)))

        head_ts = np.asarray(results.Head)
        velocity_ts = np.abs(np.asarray(results.Velocity))
        flow_ts = np.abs(np.asarray(results.Flow))

        pressures = dict(zip(node_ids, pressure_ts[worst_t, :].tolist()))
        heads = dict(zip(node_ids, head_ts[worst_t, :].tolist()))
        velocities = dict(zip(pipe_ids, velocity_ts[worst_t, pipe_indices].tolist()))
        flows = dict(zip(pipe_ids, flow_ts[worst_t, pipe_indices].tolist()))

        return SimulationResult(
            junction_ids=junction_ids,
            pipe_ids=pipe_ids,
            pressures=pressures,
            heads=heads,
            velocities=velocities,
            flows=flows,
            network_file=network_file,
        )
    except SimulationError:
        raise
    except Exception as exc:
        raise SimulationError(str(exc)) from exc
    finally:
        if d is not None:
            _unload_quietly(d)


def get_pipe_ids(network_file: str) -> list[str]:
    d = _open(network_file)
    try:
        return d.getLinkPipeNameID()
    except Exception as exc:
        raise SimulationError(str(exc)) from exc
    finally:
        _unload_quietly(d)


def get_pipe_lengths(network_file: str) -> dict[str, float]:
    d = _open(network_file)
    try:
        pipe_ids = d.getLinkPipeNameID()
        pipe_indices = [d.getLinkIndex(p) - 1 for p in pipe_ids]
        lengths = d.getLinkLength()
        return {pipe_id: float(lengths[idx]) for pipe_id, idx in zip(pipe_ids, pipe_indices)}
    except Exception as exc:
        raise SimulationError(str(exc)) from exc
    finally:
        _unload_quietly(d)


def get_pipe_diameters(network_file: str) -> dict[str, float]:
    """Each pipe's diameter (mm) as defined in the .inp - the value an excluded
    (frozen) pipe keeps, since the optimiser never resizes it."""

    d = _open(network_file)
    try:
        pipe_ids = d.getLinkPipeNameID()
        pipe_indices = [d.getLinkIndex(p) - 1 for p in pipe_ids]
        diameters = d.getLinkDiameter()
        return {pipe_id: float(diameters[idx]) for pipe_id, idx in zip(pipe_ids, pipe_indices)}
    except Exception as exc:
        raise SimulationError(str(exc)) from exc
    finally:
        _unload_quietly(d)


def get_network_geometry(network_file: str) -> dict:
    """Static layout of the network, for spatial explanation and map rendering:

      {"coords":    {node_id: (x, y)},          # every node with a real coordinate
       "endpoints": {pipe_id: (from_id, to_id)},
       "sources":   [node_id, ...]}             # reservoirs + tanks

    `coords` is empty when the .inp carries no (or degenerate) [COORDINATES],
    which callers treat as "no map available" rather than an error.
    """

    d = _open(network_file)
    try:
        node_ids = d.getNodeNameID()
        c = d.getNodeCoordinates()
        cx, cy = c["x"], c["y"]  # keyed by 1-based node index

        coords: dict[str, tuple[float, float]] = {}
        for i, name in enumerate(node_ids):
            x, y = cx.get(i + 1), cy.get(i + 1)
            if x is None or y is None:
                continue
            coords[name] = (float(x), float(y))
        # A network with no [COORDINATES] reports every node at the same point;
        # treat that as "no geometry" so we don't draw a meaningless map.
        if len(set(coords.values())) <= 1:
            coords = {}

        pipe_ids = d.getLinkPipeNameID()
        connecting = d.getNodesConnectingLinksID()  # ndarray [n_links, 2] of node names
        endpoints = {
            pipe_id: (str(connecting[d.getLinkIndex(pipe_id) - 1][0]), str(connecting[d.getLinkIndex(pipe_id) - 1][1]))
            for pipe_id in pipe_ids
        }

        source_idx = list(d.getNodeReservoirIndex() or []) + list(d.getNodeTankIndex() or [])
        sources = [node_ids[i - 1] for i in source_idx]

        return {"coords": coords, "endpoints": endpoints, "sources": sources}
    except Exception as exc:
        raise SimulationError(str(exc)) from exc
    finally:
        _unload_quietly(d)
