"""Events: the epoch, state and derivatives at which a function of the state crosses zero (closest approach, a sphere or plane crossing, ...).

    g = prop.event_distance("moon", 66000.0)                     # g(y, t) = |r - r_moon(t)| - 66000 km, in the frame of the output
    ev = prop.events(x0, srp, dv, g, t_grid, direction=-1)       # the first downward crossing of each sample, found on the shared grid `t_grid`
    ev.t, ev.y, ev.found                                         # per-sample epoch (N,), state (N, 6), flag
    ev = prop.events(..., columns=("dv1", "tau1"))               # + ev.dt_dp (N, P), ev.dy_dp (N, 6, P): derivatives of the event epoch and state

The grid only brackets the crossing; the crossing itself is found per sample, at its own epoch, by an Illinois iteration on the stored node states of the
propagation (one partial RK8 step per sample and iteration; no re-propagation). The derivatives follow from the implicit function theorem,
dt/dp = - (dg/dx . dx/dp) / (dg/dt along the trajectory),  dx_event/dp = dx/dp + f(x) dt/dp,  from the sensitivities at the event epoch.
"""
from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from ..ephemeris import rows_at
from .rk8 import STAGE_FRACTIONS, rk8_step, scan_arc


@dataclass
class EventResult:
    t: np.ndarray                      # (N,) epoch of the event [s past J2000], NaN where there is none on the grid
    y: np.ndarray                      # (N, 6) state at the event, in the output frame
    found: np.ndarray                  # (N,) bool
    dt_dp: np.ndarray | None = None    # (N, P) derivative of the event epoch with respect to the requested columns
    dy_dp: np.ndarray | None = None    # (N, 6, P) derivative of the state at the event (including the shift of the epoch)
    columns: tuple = ()


class EventMixin:
    # ------------------------------------------------------------------------------------------------------------------ compiled parts
    def _nodes(self, eph, tables, x0, srp, dvs, amax, taus=None):
        """Node states of the arcs 0 ... amax: a tuple of (N, n_steps + 1, 6) arrays (the impulses and frame changes as in `_run`)."""
        y = x0
        Ys = []
        for i in range(amax + 1):
            arc = self.arcs[i]
            if i > 0:
                prev = self.arcs[i - 1]
                if prev.model.central != arc.model.central:
                    y = y + self._shift(eph, arc.t_start, prev.model.central, arc.model.central)
                dpos = jnp.zeros((y.shape[0], 3)) if taus is None else -dvs[i - 1] * taus[:, i - 1:i]
                y = y + jnp.concatenate([dpos, dvs[i - 1]], axis=1)
            acc, table, h = self.acc[i], tables[i], self.h[i]
            Y = jax.vmap(lambda y0, k: scan_arc(acc, table, y0, h, k, self.stage_unroll))(y, srp)
            Ys.append(Y)
            y = Y[:, -1]
        return tuple(Ys)

    def _eval_arc(self, i, eph, Y, srp, t):
        """State (N, 6) at the per-sample epochs `t` (N,), inside arc i, from its node states `Y`: one RK8 step of the remaining length."""
        arc, h, n, acc = self.arcs[i], self.h[i], self.n_steps[i], self.acc[i]
        N = t.shape[0]
        kk = jnp.clip(jnp.floor((t - arc.t_start) / h), 0, n - 1)
        tau = t - (arc.t_start + kk * h)
        times = (arc.t_start + kk * h)[:, None] + tau[:, None] * jnp.asarray(STAGE_FRACTIONS)[None, :]              # (N, 12)
        bodies, oriented = arc.model.needs()
        pos, rot = rows_at(eph, bodies, oriented, times)
        yk = Y[jnp.arange(N), kk.astype(int)]
        if rot is None:
            yo = jax.vmap(lambda yy, tt, p, k: rk8_step(acc, yy, tt, p, None, k, self.stage_unroll))(yk, tau, pos, srp)
        else:
            yo = jax.vmap(lambda yy, tt, p, R, k: rk8_step(acc, yy, tt, p, R, k, self.stage_unroll))(yk, tau, pos, rot, srp)
        if self.output_frame is not None and self.output_frame != arc.model.central:
            yo = yo + jax.vmap(lambda tt: self._shift(eph, tt, arc.model.central, self.output_frame))(t)
        return yo

    def _eval_at(self, eph, Ys, srp, t, ids):
        """State (N, 6) at the per-sample epochs `t`, each inside one of the arcs `ids` (a static tuple)."""
        out = jnp.zeros((t.shape[0], 6))
        for i in ids:
            arc = self.arcs[i]
            last = i == len(self.arcs) - 1
            m = (t >= arc.t_start) & ((t <= arc.t_end) if last else (t < arc.t_end))
            out = jnp.where(m[:, None], self._eval_arc(i, eph, Ys[i], srp, t), out)
        return out

    def _arc_of(self, t):
        return np.clip(np.searchsorted(self._starts, t, side="right") - 1, 0, len(self.arcs) - 1)

    def _ev_nodes(self, X, srp, dvs, amax):
        return self._jit_nodes(amax)(self.eph, self.tables, X, srp, dvs)

    def _ev_eval(self, Ys, srp, t, ids):
        return np.asarray(self._jit_eval(ids)(self.eph, Ys, srp, jnp.asarray(t)))

    def _ev_jac(self, idx, X, srp, dvs, te, ids, amax):
        return np.asarray(self._jit_event_sens(idx, amax, ids)(self.eph, self.tables, X, srp, dvs, jnp.asarray(te)))

    def _jit_nodes(self, amax):
        key = ("nodes", amax)
        if key not in self._ev_cache:
            self._ev_cache[key] = jax.jit(lambda eph, tables, x0, srp, dvs: self._nodes(eph, tables, x0, srp, dvs, amax))
        return self._ev_cache[key]

    def _jit_eval(self, ids):
        key = ("eval", ids)
        if key not in self._ev_cache:
            self._ev_cache[key] = jax.jit(lambda eph, Ys, srp, t: self._eval_at(eph, Ys, srp, t, ids))
        return self._ev_cache[key]

    def _jit_event_sens(self, idx, amax, ids):
        key = ("sens", idx, amax, ids)
        if key not in self._ev_cache:
            k = len(self.arcs) - 1
            sel = jnp.asarray(idx)
            use_tau = any(7 + 3 * k <= c < 7 + 4 * k for c in idx)

            def fn(eph, tables, x0, srp, dvs, te):
                def one(q, p0, t1):
                    p = p0.at[sel].set(q)
                    taus = p[7 + 3 * k:7 + 4 * k][None] if use_tau else None
                    Ys = self._nodes(eph, tables, p[None, :6], p[None, 6], tuple(p[7 + 3 * i:10 + 3 * i][None] for i in range(k)), amax, taus)
                    return self._eval_at(eph, Ys, p[None, 6], t1[None], ids)[0]
                N = x0.shape[0]
                p = jnp.concatenate([x0, srp[:, None]] + list(dvs) + [jnp.zeros((N, k + 1))], axis=1)
                return jax.vmap(lambda p0, t1: jax.jacfwd(one)(p0[sel], p0, t1))(p, te)
            self._ev_cache[key] = jax.jit(fn)
        return self._ev_cache[key]

    # ------------------------------------------------------------------------------------------------------------------ event functions
    def event_distance(self, body: str, radius_km: float):
        """g(y, t) = |r - r_body(t)| - radius, with r and the body in the frame of the output (`output_frame` must be set)."""
        frame = self._frame()
        return lambda y, t: jnp.linalg.norm(y[..., :3] - self._rel_body(body, frame, t), axis=-1) - radius_km

    def event_closest_approach(self, body: str):
        """g(y, t) = (r - r_body) . (v - v_body), the range rate: it crosses zero upwards at a closest approach (use direction=+1)."""
        frame = self._frame()
        def g(y, t):
            rb, vb = self._rel_body(body, frame, t), self._rel_body_vel(body, frame, t)
            return jnp.sum((y[..., :3] - rb) * (y[..., 3:] - vb), axis=-1)
        return g

    def event_plane(self, normal, offset_km: float = 0.0):
        """g(y, t) = n . r - offset, with n a fixed unit vector (ICRF axes) and r in the frame of the output."""
        n = jnp.asarray(normal, float) / np.linalg.norm(normal)
        return lambda y, t: y[..., :3] @ n - offset_km

    def _frame(self):
        if self.output_frame is None:
            raise ValueError("this event function needs `output_frame` (the frame the state is given in)")
        return self.output_frame

    def _rel_body(self, body, frame, t):
        pos = self.eph.positions((body, frame), t)
        return pos[..., 0, :] - pos[..., 1, :]

    def _rel_body_vel(self, body, frame, t):
        _, d = jax.jvp(lambda tt: self._rel_body(body, frame, tt), (t,), (jnp.ones_like(t),))
        return d

    # ------------------------------------------------------------------------------------------------------------------ the search
    def events(self, x0, srp_coeff=0.0, dv=(), g=None, t_grid=None, direction: int = 0, tol: float = 1e-4, max_iter: int = 60, columns=None, step: float = 5.0):
        """First zero of `g(y, t)` (y (..., 6) in the output frame, t (...) epochs; returns (...); differentiable with jnp) of each sample.

        The crossing is looked for between the epochs of `t_grid` (shared, increasing: use a grid fine enough not to skip a double crossing). `direction`:
        -1 downward, +1 upward, 0 either. `tol` [s]: bracket width at which the iteration stops. With `columns` (as in `sensitivities`, without "epoch")
        the result also has `dt_dp` and `dy_dp`; `step` [s] is the finite-difference step for the state derivative at the event."""
        if g is None or t_grid is None:
            raise ValueError("g and t_grid are required")
        t_grid = np.asarray(t_grid, float)
        if t_grid.ndim != 1 or t_grid.size < 2 or np.any(np.diff(t_grid) <= 0):
            raise ValueError("t_grid must be a 1-D increasing array of at least two epochs")
        single, X, srp, dvs, _, _ = self._prepare(x0, srp_coeff, dv, t_grid)
        N = X.shape[0]
        states = np.asarray(self(X, srp, dv, t_out=t_grid))
        gv = np.asarray(g(jnp.asarray(states), jnp.asarray(t_grid)[None, :]))
        a, b = gv[:, :-1], gv[:, 1:]
        cross = {-1: (a > 0) & (b <= 0), 1: (a < 0) & (b >= 0), 0: ((a > 0) & (b <= 0)) | ((a < 0) & (b >= 0))}[direction]
        found = cross.any(axis=1)
        j = np.where(found, cross.argmax(axis=1), 0)
        ta, tb = t_grid[j], t_grid[j + 1]
        fa, fb = gv[np.arange(N), j], gv[np.arange(N), j + 1]
        t_ev = np.full(N, np.nan); y_ev = np.full((N, 6), np.nan)
        if found.any():
            ids = tuple(sorted(set(self._arc_of(ta[found]).tolist()) | set(self._arc_of(tb[found]).tolist())))
            amax = max(ids)
            Ys = self._ev_nodes(X, srp, dvs, amax)
            a_, b_, fa_, fb_ = ta.copy(), tb.copy(), fa.copy(), fb.copy()
            t_prev = np.full(N, np.inf)
            for _ in range(max_iter):
                with np.errstate(all="ignore"):
                    tn = np.where(fb_ != fa_, b_ - fb_ * (b_ - a_) / (fb_ - fa_), 0.5 * (a_ + b_))
                tn = np.clip(tn, np.minimum(a_, b_), np.maximum(a_, b_))
                yn = self._ev_eval(Ys, srp, tn, ids)
                fn = np.asarray(g(jnp.asarray(yn), jnp.asarray(tn)))
                opposite = np.sign(fn) * np.sign(fb_) < 0                   # Illinois: the root is between b and the new point
                a_ = np.where(opposite, b_, a_); fa_ = np.where(opposite, fb_, 0.5 * fa_)
                b_, fb_ = tn, fn
                t_ev, y_ev = np.where(found, tn, np.nan), yn
                if np.all(~found | (np.abs(tn - t_prev) < tol) | (fn == 0)):
                    break
                t_prev = tn
            y_ev = np.where(found[:, None], y_ev, np.nan)
        res = EventResult(t=t_ev, y=y_ev, found=found)
        if columns is not None and found.any():
            idx = self._columns(columns)
            if 7 + 4 * (len(self.arcs) - 1) in idx:
                raise ValueError("events: the derivative with respect to the epoch is not supported")
            te = jnp.asarray(np.where(found, t_ev, ta))
            J = self._ev_jac(idx, X, srp, dvs, np.asarray(te), ids, amax)        # (N, 6, P)
            yp = self._ev_eval(Ys, srp, np.asarray(te) + step, ids); ym = self._ev_eval(Ys, srp, np.asarray(te) - step, ids)
            f = np.concatenate([y_ev[:, 3:], (yp[:, 3:] - ym[:, 3:]) / (2 * step)], axis=1)
            gy = np.asarray(jax.vmap(jax.grad(lambda yy, tt: g(yy[None], tt[None])[0]))(jnp.asarray(np.where(found[:, None], y_ev, 0.0)), te))
            gdot = (np.asarray(g(jnp.asarray(yp), te + step)) - np.asarray(g(jnp.asarray(ym), te - step))) / (2 * step)
            dt = -np.einsum("ni,nip->np", gy, J) / gdot[:, None]
            res.dt_dp = np.where(found[:, None], dt, np.nan)
            res.dy_dp = np.where(found[:, None, None], J + f[:, :, None] * dt[:, None, :], np.nan)
            res.columns = tuple(self.sensitivity_columns[i] for i in idx)
        if single:
            res = EventResult(t=res.t[0], y=res.y[0], found=res.found[0], dt_dp=None if res.dt_dp is None else res.dt_dp[0],
                              dy_dp=None if res.dy_dp is None else res.dy_dp[0], columns=res.columns)
        return res
