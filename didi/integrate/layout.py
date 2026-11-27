"""Arc layout from the trajectory: where to change the central body, and how many steps each arc needs.

    prop, info = auto_propagator(eph, x0, t_start, t_end, srp_coeff=0.02)      # Earth-centred near the Earth, Sun-centred beyond its sphere of influence
    prop(x0, 0.02, no_burns, t_out=...)

`auto_propagator` propagates a coarse pilot of the nominal state in the near body's frame, finds the first time it leaves the sphere of influence
(`events`), builds arcs of geometrically growing length on each side of it (the central body changes there), and tunes the number of steps of every
arc to the error tolerance (`Propagator.tune`). Only the first outward crossing is handled: a trajectory that comes back (a flyby, a return) needs
arcs chosen by hand. Impulses may be placed at any arc boundary; `extra_edges` adds boundaries (e.g. manoeuvre epochs)."""
from __future__ import annotations

import math

import numpy as np

from ..ephemeris import Ephemeris, body_gm
from ..forces import ForceModel
from .kprop import KernelPropagator as Propagator
from .propagator import Arc, nominal_step


def sphere_of_influence(eph: Ephemeris, near: str, far: str, t: float) -> float:
    """Laplace radius a (GM_near / GM_far)^(2/5) [km] at the epoch `t`, a the distance of the two bodies."""
    a = float(np.linalg.norm(np.asarray(eph.position(near, t) - eph.position(far, t))))
    return a * (body_gm(near) / body_gm(far)) ** 0.4


def geometric_edges(t0: float, t1: float, first: float, growth: float = 2.0, longest: float = 30 * 86400.0, extra=()) -> np.ndarray:
    """Arc boundaries t0 = e_0 < ... < e_n = t1 with lengths first, first * growth, ... (at most `longest`); `extra` epochs are added as boundaries."""
    e, L = [t0], first
    while e[-1] + L < t1 - 1e-6:
        e.append(e[-1] + L)
        L = min(L * growth, longest)
    e.append(t1)
    e = np.unique(np.r_[e, [x for x in extra if t0 < x < t1]])
    return e[np.r_[True, np.diff(e) > 1.0]]


def default_models(near: str = "earth", far: str = "sun"):
    third_near = tuple(b for b in (far, "moon") if b != near)
    third_far = tuple(b for b in (near, "moon") if b != far)
    return (ForceModel(near, third_near, None, True, tuple(b for b in (near, "moon"))),
            ForceModel(far, third_far, None, True, tuple(b for b in (near, "moon"))))


def auto_propagator(eph: Ephemeris, x0, t_start: float, t_end: float, srp_coeff: float = 0.0, near: str = "earth", far: str = "sun", near_model=None,
                    far_model=None, switch_km: float | None = None, first_arc: float = 1800.0, growth: float = 2.0, longest: float = 30 * 86400.0,
                    extra_edges=(), tol_pos: float = 1e-3, tol_vel: float = 1e-6, output_frame: str | None = "near", verbose: bool = False):
    """(propagator, info): the propagator has the arcs described above, tuned on the state `x0` (relative to `near`, at `t_start`). `info` has the
    epoch of the change of central body `t_switch` (None if the trajectory stays inside `switch_km`, default the sphere of influence), the radius, and
    the final `report` of `Propagator.check`. The state output is in `output_frame` (a body, "near" for the near body, None for each arc's own)."""
    near_m, far_m = default_models(near, far)
    near_model, far_model = near_model or near_m, far_model or far_m
    x0 = np.asarray(x0, float)
    frame = near if output_frame == "near" else output_frame
    r_sw = switch_km if switch_km is not None else sphere_of_influence(eph, near, far, t_start)

    # pilot: the whole span in the near frame, coarse; only the first crossing of the switch radius is used
    pe = geometric_edges(t_start, t_end, first_arc, growth, longest)
    pilot_frame = Propagator([Arc(near_model, a, b, step=(b - a) / 60) for a, b in zip(pe[:-1], pe[1:])], eph, near)       # 60 steps per arc: only the crossing is needed
    grid = np.unique(np.r_[pe, np.linspace(t_start, t_end, 400)])
    g = lambda y, t: (y[..., :3] ** 2).sum(-1) ** 0.5 - r_sw
    ev = pilot_frame.events(x0, srp_coeff, [], g, grid, direction=+1, tol=1.0)
    t_sw = float(ev.t) if bool(ev.found) else None
    if verbose:
        print(f"switch radius {r_sw:.4g} km; change of central body at {t_sw}")
    if t_sw is None or t_sw - t_start < first_arc or t_end - t_sw < first_arc:
        spec_edges = geometric_edges(t_start, t_end, first_arc, growth, longest, extra_edges)
        spec = [(near_model, a, b) for a, b in zip(spec_edges[:-1], spec_edges[1:])] if t_sw is None else [(far_model if (t_end - t_sw < first_arc) else near_model, a, b) for a, b in zip(spec_edges[:-1], spec_edges[1:])]
    else:
        e1 = geometric_edges(t_start, t_sw, first_arc, growth, longest, extra_edges)
        e2 = geometric_edges(t_sw, t_end, max(first_arc * 4, 6 * 3600.0), growth, longest, extra_edges)
        spec = [(near_model, a, b) for a, b in zip(e1[:-1], e1[1:])] + [(far_model, a, b) for a, b in zip(e2[:-1], e2[1:])]
    # first guess of the steps from the orbital rate at the pilot's distance (the tuning then corrects it in a few iterations)
    starts = np.array([a for _, a, _ in spec])
    r_pilot = np.linalg.norm(np.asarray(pilot_frame(x0, srp_coeff, [], t_out=np.minimum(starts, t_end - 1.0)))[:, :3], axis=1)
    a_nf = float(np.linalg.norm(np.asarray(eph.position(near, t_start) - eph.position(far, t_start))))
    guess = [max(1.0, math.ceil((b - a) / nominal_step(m.central, (a_nf if m.central == far else max(r, 1.0)), 0.1))) for (m, a, b), r in zip(spec, r_pilot)]
    arcs = [Arc(m, a, b, step=(b - a) / n) for (m, a, b), n in zip(spec, guess)]
    prop, rep = Propagator(arcs, eph, near if frame is None else frame).tune(x0, srp_coeff, tol_pos=tol_pos, tol_vel=tol_vel, verbose=verbose)
    return prop, {"t_switch": t_sw, "switch_km": r_sw, "report": rep}
