"""The fixed-step Runge-Kutta 8 step and the scan over one arc.

The right-hand side is the force model's acceleration, evaluated with the ephemeris rows of the stage times: stage `s` of step `k` reads
`positions[k, s]` and `rotations[k, s]` from the hoisted table (the same rows for every sample). The step is unrolled over the 12 stages at trace time."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .dop853 import A, B, C, E3, E5

N_STAGES = 12
STAGE_FRACTIONS = tuple(float(c) for c in C)


_A = jnp.asarray(A)
_B = jnp.asarray(B)
_E5 = jnp.asarray(E5[:N_STAGES])      # the 13th coefficient of the embedded estimate is zero (checked in the tests), so the 12 stages are enough
_E3 = jnp.asarray(E3[:N_STAGES])


def rk8_step(acc, y, h, positions, rotations, srp_coeff, unroll: int = 1, with_error: bool = False):
    """One step of length `h` from the state `y` = (r, v) (6,). `positions` (12, n_bodies, 3) and `rotations` (12, n_oriented, 3, 3) or None
    are the table rows of the 12 stage times; `acc(r, positions_s, rotations_s, srp_coeff)` is the bound force model.

    The stages run in a `lax.scan` over a (12, 6) array of stage derivatives (row s is zero until stage s is done, and row s of the
    coefficient matrix has zeros from column s on), so the force model is traced once, not twelve times: the compile time of the force model
    and of its derivatives is divided by about 12 for a few percent more run time. `unroll=12` unrolls the stages again."""
    def stage(K, s):
        ys = y + h * (_A[s] @ K)
        a = acc(ys[:3], positions[s], None if rotations is None else rotations[s], srp_coeff)
        return K.at[s].set(jnp.concatenate([ys[3:], a])), None
    K, _ = jax.lax.scan(stage, jnp.zeros((N_STAGES, 6)), jnp.arange(N_STAGES), unroll=unroll)
    y_new = y + h * (_B @ K)
    if not with_error:
        return y_new
    return y_new, step_error(K, h)


def step_error(K, h):
    """Local error estimate of a step, from the embedded 5th and 3rd order formulas (Hairer, Norsett, Wanner, DOP853): (position [km], velocity [km/s]).
    For a block b: |h| |d5|^2 / sqrt(|d5|^2 + 0.01 |d3|^2) with d5 = E5 K, d3 = E3 K. Same stages as the step, so no extra force evaluations."""
    d5, d3 = _E5 @ K, _E3 @ K
    out = []
    for sl in (slice(0, 3), slice(3, 6)):
        n5, n3 = jnp.sum(d5[sl] ** 2), jnp.sum(d3[sl] ** 2)
        out.append(jnp.abs(h) * n5 / jnp.sqrt(jnp.maximum(n5 + 0.01 * n3, 1e-300)))
    return jnp.stack(out)


def scan_arc(acc, table, y0, h, srp_coeff, unroll: int = 1):
    """States (n_steps + 1, 6) at the nodes t_start + k h of an arc, from `y0` at its start, through the arc's hoisted table."""
    def body(y, rows):
        yn = rk8_step(acc, y, h, rows[0], rows[1], srp_coeff, unroll)
        return yn, yn
    _, ys = jax.lax.scan(body, y0, (table.positions, table.rotations))
    return jnp.concatenate([y0[None], ys], axis=0)


def scan_arc_error(acc, table, y0, h, srp_coeff, unroll: int = 1):
    """Like `scan_arc`, and the local error estimates (n_steps, 2) of the steps: position [km] and velocity [km/s]."""
    def body(y, rows):
        yn, err = rk8_step(acc, y, h, rows[0], rows[1], srp_coeff, unroll, with_error=True)
        return yn, (yn, err)
    _, (ys, errs) = jax.lax.scan(body, y0, (table.positions, table.rotations))
    return jnp.concatenate([y0[None], ys], axis=0), errs
