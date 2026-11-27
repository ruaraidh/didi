"""The hoisted ephemeris table: body positions (and body-fixed rotations) at every stage time of a fixed-step integration.

The bodies do not depend on the spacecraft, so they are evaluated once for the whole step grid and read by index inside the integrator's scan; every
sample of an ensemble reads the same table (all samples share the start epoch: case A of PLAN.md).

    table = build_table(eph, bodies=("sun", "earth", "moon"), t_start=0.0, h=600.0, n_steps=1000, c=stage_fractions,
                        orientation=("earth", "moon"))
    table.positions[k, s]      # (n_bodies, 3): bodies at t_start + (k + c[s]) h
    table.rotations[k, s]      # (n_oriented, 3, 3): ICRF -> body-fixed
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..orientation import iau_model
from .chebyshev import Ephemeris


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class EphemerisTable:
    """`times` (n_steps, n_stages) [s past J2000 TDB]; `positions` (n_steps, n_stages, n_bodies, 3) [km]; `rotations` (n_steps, n_stages, n_oriented, 3, 3)
    or None. The names are static."""
    times: jnp.ndarray
    positions: jnp.ndarray
    rotations: jnp.ndarray | None
    bodies: tuple
    oriented: tuple

    def tree_flatten(self):
        return (self.times, self.positions, self.rotations), (self.bodies, self.oriented)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, *aux)

    def index(self, name: str) -> int:
        return self.bodies.index(name)

    def oriented_index(self, name: str) -> int:
        return self.oriented.index(name)


def stage_times(t_start: float, h: float, n_steps: int, c=(0.0, 1.0)) -> np.ndarray:
    """(n_steps, n_stages): t_start + (k + c_s) h."""
    c = np.asarray(c, float)
    return t_start + (np.arange(n_steps)[:, None] + c[None, :]) * h


def rows_at(eph: Ephemeris, bodies, orientation, times):
    """Positions (..., n_bodies, 3) and rotations (..., n_oriented, 3, 3) (None without oriented bodies) at the epochs `times` (any shape); traceable."""
    pos = eph.positions(tuple(bodies), times)
    rot = jnp.stack([iau_model(b).rotation(times) for b in orientation], axis=-3) if orientation else None
    return pos, rot


def build_table(eph: Ephemeris, bodies, t_start: float, h: float, n_steps: int, c=(0.0, 1.0), orientation=()) -> EphemerisTable:
    """Evaluate `bodies` (and the rotations of the `orientation` bodies) at the stage times of `n_steps` steps of length `h` from `t_start`.
    `c`: the stage fractions of the integrator's steps (the node times within a step). Raises if the grid leaves the extracted window."""
    t = stage_times(t_start, h, n_steps, c)
    eph.check_range(float(t.min()), float(t.max()))
    tj = jnp.asarray(t)
    pos, rot = rows_at(eph, bodies, orientation, tj)
    return EphemerisTable(tj, pos, rot, tuple(bodies), tuple(orientation))


def build_rate_table(eph: Ephemeris, bodies, t_start: float, h: float, n_steps: int, c=(0.0, 1.0), orientation=()) -> EphemerisTable:
    """The time derivatives of `build_table` (body velocities [km/s] and rotation rates [1/s]) at the same stage times, by forward-mode AD of the
    ephemeris: with them, `positions + shift * rates` is the first-order table of an ephemeris time shifted by `shift` seconds (exact as a derivative)."""
    tj = jnp.asarray(stage_times(t_start, h, n_steps, c))
    (_, _), (dpos, drot) = jax.jvp(lambda t: rows_at(eph, bodies, orientation, t), (tj,), (jnp.ones_like(tj),))
    return EphemerisTable(tj, dpos, drot, tuple(bodies), tuple(orientation))
