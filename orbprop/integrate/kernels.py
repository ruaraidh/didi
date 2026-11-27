"""The compile-once engine: small kernels shared by every arc, driven by a host loop.

The "universe" (the ephemeris, the gravity fields, the constants, the force-model structure) is fixed in a few compiled kernels, each of a fixed shape:

    table_chunk   the ephemeris rows of K consecutive steps (the epoch and the step are arguments)
    advance       K masked RK8 steps of all samples (the step, the table rows and the number of valid steps are arguments)
    advance_err   the same with the local error estimates;   advance_tan: the same with the tangent (derivatives) of P columns
    partial_*     one RK8 step from a node to an output epoch (a shared grid of epochs, or one epoch per sample)

so a new epoch, a new layout, a new step count, a new number of arcs, impulses or outputs never compiles again: only a new force-model structure,
a new number of samples (use `chunk`) or a new set of derivative columns does. The kernels are shared by all
propagators (module-level registry), and the persistent XLA cache (`orbprop.enable_cache()`) keeps them across sessions."""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

from ..ephemeris import EphemerisTable, rows_at
from .rk8 import STAGE_FRACTIONS, rk8_step

M_OUT = 16                                     # outputs per partial-step kernel call (shorter groups are padded, longer ones are sliced)
K_CHUNK = 32                                   # steps per kernel call (the last chunk of an arc is masked)
_C = jnp.asarray(STAGE_FRACTIONS)



class ModelKernels:
    """The kernels of one force-model structure."""

    def __init__(self, model, unroll: int = 1):
        self.model, self.unroll = model, unroll
        self.bodies, self.oriented = model.needs()
        self.acc = model.bind(EphemerisTable(None, None, None, self.bodies, self.oriented))
        self._cache = {}

    # -------------------------------------------------------------------------------------------------------------------------- helpers
    def _step(self, h, p, R):
        """vmap over samples of one RK8 step against the shared rows (p, R)."""
        return jax.vmap(lambda y, s: rk8_step(self.acc, y, h, p, R, s, self.unroll))

    def _get(self, key, build):
        if key not in self._cache:
            self._cache[key] = build()
        return self._cache[key]

    # -------------------------------------------------------------------------------------------------------------------------- the table
    def table_chunk(self, rates: bool = False):
        """fn(eph, t0, h) -> (pos (K, 12, nb, 3), rot (K, 12, no, 3, 3) | None) [and the time derivatives of both with rates=True]."""
        def build():
            def rows(eph, t0, h, shift=0.0):
                times = t0 + (jnp.arange(K_CHUNK)[:, None] + _C[None, :]) * h + shift
                return rows_at(eph, self.bodies, self.oriented, times)
            if not rates:
                return jax.jit(lambda eph, t0, h: rows(eph, t0, h))
            def fn(eph, t0, h):
                (pos, rot), (dpos, drot) = jax.jvp(lambda s: rows(eph, t0, h, s), (jnp.zeros(()),), (jnp.ones(()),))
                return pos, rot, dpos, drot
            return jax.jit(fn)
        return self._get(("table", rates), build)

    # -------------------------------------------------------------------------------------------------------------------------- advance
    def advance(self, errors: bool = False):
        """fn(y (N, 6), srp (N,), h, pos, rot, nvalid) -> (y_end (N, 6), states at the start of each step (K, N, 6)[, errors (K, N, 2)])."""
        def build():
            def fn(y, srp, h, pos, rot, nvalid):
                def step(y, k):
                    r = None if rot is None else rot[k]
                    if errors:
                        yn, err = jax.vmap(lambda y1, s1: rk8_step(self.acc, y1, h, pos[k], r, s1, self.unroll, with_error=True))(y, srp)
                        return yn, (y, err)
                    return self._step(h, pos[k], r)(y, srp), y
                def skip(y, k):
                    return y, ((y, jnp.zeros(y.shape[:1] + (2,))) if errors else y)
                body = lambda y, k: jax.lax.cond(k < nvalid, step, skip, y, k)           # a real conditional: the unused steps of the last chunk cost nothing
                y_end, out = jax.lax.scan(body, y, jnp.arange(K_CHUNK))
                return (y_end,) + tuple(out if errors else (out,))
            return jax.jit(fn)
        return self._get(("adv", errors), build)

    def advance_tan(self, has_epoch: bool):
        """fn(y, S (N, 6, P), srp, dsrp (P,), h, pos, rot, dpos, drot, deps (P,), nvalid) -> (y_end, S_end, y at the starts (K, N, 6), S at the starts (K, N, 6, P)).
        The column j of S is the tangent of the state for the parameter j; `dsrp[j]` and `deps[j]` are the tangents of the SRP coefficient and of the ephemeris
        time shift for that parameter (the rows `dpos`, `drot` are their time derivatives, used only with has_epoch)."""
        def build():
            def fn(y, S, srp, dsrp, h, pos, rot, dpos, drot, deps, nvalid):
                def step(carry, k):
                    y, S = carry
                    def F(yy, ss, ee):
                        p = pos[k] + ee * dpos[k] if has_epoch else pos[k]
                        r = None if rot is None else (rot[k] + ee * drot[k] if has_epoch else rot[k])
                        return self._step(h, p, r)(yy, ss)
                    one = lambda ty, ds, de: jax.jvp(F, (y, srp, jnp.zeros(())), (ty, jnp.full_like(srp, ds), de))
                    yn, tn = jax.vmap(one, in_axes=(2, 0, 0), out_axes=(None, 2))(S, dsrp, deps)
                    return (yn, tn), (y, S)
                skip = lambda carry, k: (carry, carry)
                body = lambda carry, k: jax.lax.cond(k < nvalid, step, skip, carry, k)
                (y_end, S_end), (ys, Ss) = jax.lax.scan(body, (y, S), jnp.arange(K_CHUNK))
                return y_end, S_end, ys, Ss
            return jax.jit(fn)
        return self._get(("advtan", has_epoch), build)

    # -------------------------------------------------------------------------------------------------------------------------- output (partial) steps
    def _out_state(self, eph, yk, tau, times, srp, t, frame, shift):
        """State (N, m, 6) at the epochs `t` (m,): one RK8 step of length `tau` (m,) from the node states `yk` (N, m, 6); `times` (m, 12) are the stage epochs
        (shifted by `shift`, the ephemeris time shift, in the rows and in the frame change); `frame` is None or (central, output frame)."""
        pos, rot = rows_at(eph, self.bodies, self.oriented, times + shift)
        if rot is None:
            f = jax.vmap(lambda yy, tt, p, s: rk8_step(self.acc, yy, tt, p, None, s, self.unroll), in_axes=(0, 0, 0, None))
            yo = jax.vmap(f, in_axes=(0, None, None, 0))(yk, tau, pos, srp)
        else:
            f = jax.vmap(lambda yy, tt, p, R, s: rk8_step(self.acc, yy, tt, p, R, s, self.unroll), in_axes=(0, 0, 0, 0, None))
            yo = jax.vmap(f, in_axes=(0, None, None, None, 0))(yk, tau, pos, rot, srp)
        if frame is not None:
            yo = yo + jax.vmap(lambda tt: eph.state(frame[0], tt) - eph.state(frame[1], tt))(t + shift)[None]
        return yo

    def partial_shared(self, frame, tan: bool, has_epoch: bool = False):
        """fn(eph, ys (K, N, 6), [Ss (K, N, 6, P)], j (m,) int, tau (m,), times (m, 12), srp (N,), t (m,), [dsrp (P,), deps (P,)]) -> yo (N, m, 6) [, So (N, m, 6, P)];
        the node states of the outputs are `ys[j]` (the states at the start of the steps of a chunk)."""
        def build():
            if not tan:
                return jax.jit(lambda eph, ys, j, tau, times, srp, t: self._out_state(eph, ys[j].transpose(1, 0, 2), tau, times, srp, t, frame, 0.0))
            def fn(eph, ys, Ss, j, tau, times, srp, t, dsrp, deps):
                yk, Sk = ys[j].transpose(1, 0, 2), Ss[j].transpose(1, 0, 2, 3)
                F = lambda yy, ss, ee: self._out_state(eph, yy, tau, times, ss, t, frame, ee if has_epoch else 0.0)
                one = lambda ty, ds, de: jax.jvp(F, (yk, srp, jnp.zeros(())), (ty, jnp.full_like(srp, ds), de))
                return jax.vmap(one, in_axes=(3, 0, 0), out_axes=(None, 3))(Sk, dsrp, deps)
            return jax.jit(fn)
        return self._get(("pshared", frame, tan, has_epoch), build)

    def _out_state_each(self, eph, yk, tau, times, srp, t, frame, shift):
        """As `_out_state` with one epoch per sample: yk (N, 6), tau (N,), times (N, 12), t (N,): returns (N, 6)."""
        pos, rot = rows_at(eph, self.bodies, self.oriented, times + shift)
        if rot is None:
            yo = jax.vmap(lambda yy, tt, p, s: rk8_step(self.acc, yy, tt, p, None, s, self.unroll))(yk, tau, pos, srp)
        else:
            yo = jax.vmap(lambda yy, tt, p, R, s: rk8_step(self.acc, yy, tt, p, R, s, self.unroll))(yk, tau, pos, rot, srp)
        if frame is not None:
            yo = yo + jax.vmap(lambda tt: eph.state(frame[0], tt) - eph.state(frame[1], tt))(t + shift)
        return yo

    def partial_each(self, frame, tan: bool):
        """fn(eph, Y (N, n + 1, 6), [S (N, n + 1, 6, P)], kk (N,) int, tau (N,), times (N, 12), srp, t (N,), [dsrp (P,)]) -> (N, 6) [, (N, 6, P)] (no epoch column);
        the node state of sample i is `Y[i, kk[i]]`."""
        def build():
            ar = lambda Y: jnp.arange(Y.shape[0])
            if not tan:
                return jax.jit(lambda eph, Y, kk, tau, times, srp, t: self._out_state_each(eph, Y[ar(Y), kk], tau, times, srp, t, frame, 0.0))
            def fn(eph, Y, S, kk, tau, times, srp, t, dsrp):
                yk, Sk = Y[ar(Y), kk], S[ar(Y), kk]
                F = lambda yy, ss: self._out_state_each(eph, yy, tau, times, ss, t, frame, 0.0)
                one = lambda ty, ds: jax.jvp(F, (yk, srp), (ty, jnp.full_like(srp, ds)))
                return jax.vmap(one, in_axes=(2, 0), out_axes=(None, 2))(Sk, dsrp)
            return jax.jit(fn)
        return self._get(("peach", frame, tan), build)


_REGISTRY: dict = {}


def kernels_for(model, unroll: int = 1) -> ModelKernels:
    """The shared kernels of a force-model structure (the same structure from different `ForceModel` objects shares them; harmonic fields by identity)."""
    key = (model.central, model.third_bodies, id(model.harmonics), model.srp, model.occulters, model.sun, model.gm_central, unroll)
    if key not in _REGISTRY:
        _REGISTRY[key] = (ModelKernels(model, unroll), model.harmonics)         # the field is kept alive so that its id stays unique
    return _REGISTRY[key][0]


_SHIFT: dict = {}


def shift_kernels(frm: str, to: str):
    """(value, derivative with respect to the ephemeris time) of the state shift `state(frm, t) - state(to, t)`, jitted with the epoch as an argument."""
    if (frm, to) not in _SHIFT:
        f = lambda eph, t: eph.state(frm, t) - eph.state(to, t)
        df = lambda eph, t: jax.jvp(lambda tt: f(eph, tt), (t,), (jnp.ones_like(t),))[1]
        _SHIFT[(frm, to)] = (jax.jit(f), jax.jit(df))
    return _SHIFT[(frm, to)]


_BOUNDARY: dict = {}


def boundary_kernel(frm, to, tan: bool):
    """fn(eph, y (N, 6), dv (N, 3), t) -> y after the change of central body `frm` -> `to` (None: no change) and the impulse; with tan:
    fn(eph, y, S (N, 6, P), dv, t, A (6, P), tau_mask (P,), deps (P,)) -> (y, S): the tangent gets the seeds of the impulse columns (A), of the impulse-time
    columns (-dv on the position rows, `tau_mask`) and of the epoch (the derivative of the frame shift, `deps`)."""
    key = (frm, to, tan)
    if key not in _BOUNDARY:
        def val(eph, y, dv, t):
            if frm is not None:
                y = y + eph.state(frm, t) - eph.state(to, t)
            return y + jnp.concatenate([jnp.zeros_like(dv), dv], axis=1)
        if not tan:
            _BOUNDARY[key] = jax.jit(val)
        else:
            def fn(eph, y, S, dv, t, A, tau_mask, deps):
                if frm is not None:
                    dsh = jax.jvp(lambda tt: eph.state(frm, tt) - eph.state(to, tt), (t,), (jnp.ones_like(t),))[1]
                    S = S + dsh[None, :, None] * deps[None, None, :]
                S = S + A[None]
                S = S.at[:, :3, :].add(-dv[:, :, None] * tau_mask[None, None, :])
                return val(eph, y, dv, t), S
            _BOUNDARY[key] = jax.jit(fn)
    return _BOUNDARY[key]
