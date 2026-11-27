"""Arcs, impulses and output: the propagator.

    arcs = (Arc(model_earth, t0, t1, nominal_radius_km=42164.0),        # a force model, a time span and a step per arc
            Arc(model_moon,  t1, t2, step=300.0))                       # the central body (hence the frame) may change at a boundary
    prop = Propagator(arcs, output_frame="earth")        # builds the hoisted tables once (state independent, shared by all samples)
    states = prop(x0, srp_coeff=0.02, dv=[dv1], t_out=times)      # (N, T, 6) or (T, 6) for one sample

* All samples share the epochs (case A of PLAN.md): arc boundaries, impulse times and output times are the same for every sample; the
  initial states, the SRP coefficient and the impulse vectors are per sample.
* State: (r, v) in km and km/s, ICRF axes, relative to the central body of the arc the sample is in. `output_frame` gives the frame of the output
  (a body name; None keeps each arc's own central body). At a change of central body the state is shifted by the ephemeris state difference.
* An impulse `dv[i]` (km/s, ICRF axes, shape (3,) or (N, 3)) is applied at the end of arc `i` / start of arc `i + 1`; an output time equal to a boundary
  returns the state after the impulse.
* Output at arbitrary times: the integrator keeps the node states (`t_start + k h`) of each arc and takes one more RK8 step, of the remaining length,
  from the node before the output time. That is as accurate as the nodes, needs no interpolation formula, and is differentiable.
* `chunk=` bounds the memory of large ensembles (samples per compiled call, the last chunk padded so nothing recompiles).
* `sensitivities(...)` returns the states and their derivatives with respect to the initial state, the SRP coefficient and the impulses (forward-mode AD
  through the integrator).
* This is `JitPropagator`, the fully jitted engine (one program per layout: a new epoch or layout compiles again). The default `Propagator` is the compile-once engine of `kprop.py`.
* What can change between calls without recompiling: the initial states (same number of samples, or the same `chunk`), the SRP coefficients, the impulse vectors, and the values of the output epochs
  (the same number of them in each arc). See docs/integrate.md.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from ..ephemeris import Ephemeris, EphemerisTable, body_gm, build_rate_table, build_table, rows_at
from ..forces import ForceModel
from .events import EventMixin, EventResult
from .rk8 import STAGE_FRACTIONS, rk8_step, scan_arc, scan_arc_error


def nominal_step(central: str, radius_km: float, factor: float = 0.05) -> float:
    """Step [s] from the orbital rate at `radius_km`: factor * sqrt(R^3 / GM), i.e. `factor` radians of mean motion. RK8 error per step ~ (factor)^9."""
    return factor * math.sqrt(radius_km ** 3 / body_gm(central))


@dataclass(frozen=True)
class Arc:
    """A span [t_start, t_end] (TDB seconds past J2000) integrated with one force model. The step is `step` [s], or from `nominal_radius_km`
    and `step_factor` (see `nominal_step`; use the smallest radius of the arc, e.g. the pericentre). The span is divided into equal steps."""
    model: ForceModel
    t_start: float
    t_end: float
    step: float | None = None
    step_factor: float = 0.05
    nominal_radius_km: float | None = None
    srp_scale: float = 1.0                    # multiplies the SRP coefficient in this arc (e.g. m_0 / m after a burn: the mass changes Cr A / m)


class Propagator(EventMixin):
    def __init__(self, arcs, eph: Ephemeris | None = None, output_frame: str | None = None, stage_unroll: int = 1):
        self.arcs = tuple(arcs)
        if not self.arcs:
            raise ValueError("at least one arc is needed")
        if any(a.srp_scale != 1.0 for a in self.arcs):
            raise NotImplementedError("Arc.srp_scale is supported by the default Propagator, not by JitPropagator")
        self.eph = eph if eph is not None else Ephemeris.load()
        self.output_frame = output_frame
        self.stage_unroll = stage_unroll          # 1: the 12 RK stages in a scan (fast compile); 12: unrolled (faster run, ~5x slower compile)
        for a, b in zip(self.arcs[:-1], self.arcs[1:]):
            if abs(a.t_end - b.t_start) > 1e-6:
                raise ValueError(f"the arcs are not contiguous: one ends at {a.t_end} s and the next starts at {b.t_start} s")
        self.n_steps, self.h, self.tables, self.acc = [], [], [], []
        for i, a in enumerate(self.arcs):
            if not a.t_end > a.t_start:
                raise ValueError(f"arc {i}: t_end must be after t_start")
            if a.step is not None:
                step = a.step
            elif a.nominal_radius_km is not None:
                step = nominal_step(a.model.central, a.nominal_radius_km, a.step_factor)
            else:
                raise ValueError(f"arc {i}: give `step` [s] or `nominal_radius_km` (smallest radius of the arc, for the step from the orbital rate)")
            n = max(1, math.ceil((a.t_end - a.t_start) / step - 1e-9))
            h = (a.t_end - a.t_start) / n
            bodies, oriented = a.model.needs()
            table = build_table(self.eph, bodies, a.t_start, h, n, STAGE_FRACTIONS, oriented)
            self.n_steps.append(n); self.h.append(h); self.tables.append(table); self.acc.append(a.model.bind(table))
        self.tables = tuple(self.tables)
        self._jit = jax.jit(self._run)
        self._jit_err = jax.jit(self._run_errors)
        self._refined = None
        self._rates = None
        self._ev_cache = {}
        self._sens_cache = {}
        self._starts = np.array([a.t_start for a in self.arcs])

    # ------------------------------------------------------------------------------------------------------------------ compiled part
    def _rate_tables(self):
        """The time derivatives of the hoisted tables, built on first use (needed only for the derivative with respect to the epoch)."""
        if self._rates is None:
            rates = []
            for a, h, n in zip(self.arcs, self.h, self.n_steps):
                bodies, oriented = a.model.needs()
                rates.append(build_rate_table(self.eph, bodies, a.t_start, h, n, STAGE_FRACTIONS, oriented))
            self._rates = tuple(rates)
        return self._rates

    def _shift(self, eph, t, from_body, to_body):
        """State (6,) to add to a state relative to `from_body` to make it relative to `to_body`, at the epoch `t`."""
        return eph.state(from_body, t) - eph.state(to_body, t)

    def _run(self, eph, tables, x0, srp, dvs, touts, inv, taus=None, epoch=None, rates=None):
        """`taus` (N, k) [s]: shifts of the impulse times and `epoch` [s]: shift of the ephemeris time, both only to be differentiated (their value is
        used at 0; `epoch` needs the `rates` tables). `taus` moves the impulse by -dv * tau in position (the exact first-order effect of moving it)."""
        y = x0
        outs = []
        t_eph = 0.0 if epoch is None else epoch
        for i, arc in enumerate(self.arcs):
            if i > 0:
                prev = self.arcs[i - 1]
                if prev.model.central != arc.model.central:
                    y = y + self._shift(eph, arc.t_start + t_eph, prev.model.central, arc.model.central)
                dpos = jnp.zeros((y.shape[0], 3)) if taus is None else -dvs[i - 1] * taus[:, i - 1:i]
                y = y + jnp.concatenate([dpos, dvs[i - 1]], axis=1)
            acc, table, h, n = self.acc[i], tables[i], self.h[i], self.n_steps[i]
            if rates is not None:
                rt = rates[i]
                table = EphemerisTable(table.times, table.positions + epoch * rt.positions,
                                       None if table.rotations is None else table.rotations + epoch * rt.rotations, table.bodies, table.oriented)
            Y = jax.vmap(lambda y0, k: scan_arc(acc, table, y0, h, k, self.stage_unroll))(y, srp)                    # (N, n + 1, 6)
            y = Y[:, -1]
            t = touts[i]
            if t.shape[0] == 0:
                continue
            kk = jnp.clip(jnp.floor((t - arc.t_start) / h), 0, n - 1)
            tau = t - (arc.t_start + kk * h)
            times = (arc.t_start + kk * h)[:, None] + tau[:, None] * jnp.asarray(STAGE_FRACTIONS)[None, :]          # (m, 12)
            bodies, oriented = arc.model.needs()
            pos, rot = rows_at(eph, bodies, oriented, times + t_eph)
            yk = Y[:, kk.astype(int)]                                                              # (N, m, 6)
            if rot is None:
                inner = jax.vmap(lambda yy, tt, p, k: rk8_step(acc, yy, tt, p, None, k, self.stage_unroll), in_axes=(0, 0, 0, None))
                yo = jax.vmap(inner, in_axes=(0, None, None, 0))(yk, tau, pos, srp)
            else:
                inner = jax.vmap(lambda yy, tt, p, R, k: rk8_step(acc, yy, tt, p, R, k, self.stage_unroll), in_axes=(0, 0, 0, 0, None))
                yo = jax.vmap(inner, in_axes=(0, None, None, None, 0))(yk, tau, pos, rot, srp)
            if self.output_frame is not None and self.output_frame != arc.model.central:
                yo = yo + jax.vmap(lambda tt: self._shift(eph, tt + t_eph, arc.model.central, self.output_frame))(t)[None]
            outs.append(yo)
        return jnp.concatenate(outs, axis=1)[:, inv]

    def _run_errors(self, eph, tables, x0, srp, dvs, touts, inv):
        """The local error estimates of every step of every arc: a tuple (one per arc) of (N, n_steps, 2) arrays [km, km/s]. `touts`, `inv` are unused."""
        y = x0
        errs = []
        for i, arc in enumerate(self.arcs):
            if i > 0:
                prev = self.arcs[i - 1]
                if prev.model.central != arc.model.central:
                    y = y + self._shift(eph, arc.t_start, prev.model.central, arc.model.central)
                y = y + jnp.concatenate([jnp.zeros((y.shape[0], 3)), dvs[i - 1]], axis=1)
            acc, table, h = self.acc[i], tables[i], self.h[i]
            Y, E = jax.vmap(lambda y0, k: scan_arc_error(acc, table, y0, h, k, self.stage_unroll))(y, srp)
            y = Y[:, -1]
            errs.append(jax.lax.stop_gradient(E))
        return tuple(errs)

    def _sens(self, idx, eph, tables, x0, srp, dvs, touts, inv):
        """States (N, T, 6) and derivatives (N, T, 6, len(idx)) with respect to the columns `idx` (a static tuple) of
        p = [x0 (6), srp_coeff, dv_1 (3), ..., dv_k (3), tau_1 ... tau_k, epoch] of each sample (`sensitivity_columns`)."""
        k = len(dvs)
        sel = jnp.asarray(idx)
        epoch_col = 7 + 4 * k
        use_epoch = epoch_col in idx
        if use_epoch:
            tables, rates = tables
        else:
            rates = None
        use_tau = any(7 + 3 * k <= c < epoch_col for c in idx)

        def one(q, p0):
            p = p0.at[sel].set(q)
            taus = p[7 + 3 * k:7 + 4 * k][None] if use_tau else None
            epoch = p[epoch_col] if use_epoch else None
            out = self._run(eph, tables, p[None, :6], p[None, 6], tuple(p[7 + 3 * i:10 + 3 * i][None] for i in range(k)), touts, inv, taus, epoch, rates)[0]
            return out, out
        N = x0.shape[0]
        p = jnp.concatenate([x0, srp[:, None]] + list(dvs) + [jnp.zeros((N, k + 1))], axis=1)
        jac, out = jax.vmap(lambda p0: jax.jacfwd(one, has_aux=True)(p0[sel], p0))(p)
        return out, jac

    # ------------------------------------------------------------------------------------------------------------------ call
    def _prepare(self, x0, srp_coeff, dv, t_out):
        x0 = jnp.asarray(x0, float)
        single = x0.ndim == 1
        x0 = x0[None] if single else x0
        if x0.ndim != 2 or x0.shape[1] != 6:
            raise ValueError(f"x0 must have shape (6,) or (N, 6), not {x0.shape}")
        N = x0.shape[0]
        srp = jnp.broadcast_to(jnp.asarray(srp_coeff, float), (N,))
        dv = list(dv)
        if len(dv) not in (0, len(self.arcs) - 1):
            raise ValueError(f"{len(self.arcs) - 1} impulse(s) expected (one per arc boundary), got {len(dv)}")
        dvs = tuple(jnp.broadcast_to(jnp.asarray(d, float), (N, 3)) for d in dv) or tuple(jnp.zeros((N, 3)) for _ in range(len(self.arcs) - 1))
        if t_out is None:
            raise ValueError("t_out: the output epochs are required")
        t_out = np.atleast_1d(np.asarray(t_out, float))
        if t_out.ndim != 1 or t_out.size == 0:
            raise ValueError("t_out must be a non-empty 1-D array of epochs")
        lo, hi = self.arcs[0].t_start, self.arcs[-1].t_end
        if t_out.min() < lo or t_out.max() > hi:
            raise ValueError(f"output epochs {t_out.min():.0f} to {t_out.max():.0f} s are outside the arcs ({lo:.0f} to {hi:.0f} s)")
        which = np.clip(np.searchsorted(self._starts, t_out, side="right") - 1, 0, len(self.arcs) - 1)
        groups = [np.where(which == i)[0] for i in range(len(self.arcs))]
        inv = np.argsort(np.concatenate(groups))
        touts = tuple(jnp.asarray(t_out[g]) for g in groups)
        return single, x0, srp, dvs, touts, jnp.asarray(inv)

    def _apply(self, fn, x0, srp, dvs, touts, inv, chunk, tables=None):
        """Run the compiled `fn` over the samples, `chunk` at a time (the last chunk padded by repeating its final sample: one compiled shape)."""
        N = x0.shape[0]
        tables = self.tables if tables is None else tables
        if chunk is None or chunk >= N:
            return fn(self.eph, tables, x0, srp, dvs, touts, inv)
        if chunk < 1:
            raise ValueError("chunk must be a positive number of samples")
        pieces = []
        for a in range(0, N, chunk):
            idx = np.minimum(np.arange(a, a + chunk), N - 1)
            res = fn(self.eph, tables, x0[idx], srp[idx], tuple(d[idx] for d in dvs), touts, inv)
            pieces.append(jax.tree_util.tree_map(lambda r: r[:min(chunk, N - a)], res))
        return jax.tree_util.tree_map(lambda *r: jnp.concatenate(r, axis=0), *pieces)

    def __call__(self, x0, srp_coeff=0.0, dv=(), t_out=None, chunk=None):
        """States at `t_out` (1-D, TDB seconds past J2000, any order, inside the arcs): (N, T, 6), or (T, 6) when `x0` is a single state (6,).
        `chunk`: samples per compiled call (memory); None runs them all at once."""
        single, x0, srp, dvs, touts, inv = self._prepare(x0, srp_coeff, dv, t_out)
        out = self._apply(self._jit, x0, srp, dvs, touts, inv, chunk)
        return out[0] if single else out

    @property
    def sensitivity_columns(self) -> tuple:
        """Names of the columns of the derivatives returned by `sensitivities`."""
        k = len(self.arcs) - 1
        return (("x", "y", "z", "vx", "vy", "vz", "srp_coeff") + tuple(f"dv{i + 1}_{c}" for i in range(k) for c in "xyz")
                + tuple(f"tau{i + 1}" for i in range(k)) + ("epoch",))

    def _columns(self, columns):
        names = self.sensitivity_columns
        if columns is None:                                    # the state, the SRP coefficient and the impulse vectors (not the times and the epoch: ask for them)
            return tuple(range(7 + 3 * (len(self.arcs) - 1)))
        groups = {"state": range(0, 6), "srp": range(6, 7), "srp_coeff": range(6, 7)}
        for i in range(len(self.arcs) - 1):
            groups[f"dv{i + 1}"] = range(7 + 3 * i, 10 + 3 * i)
        k = len(self.arcs) - 1
        groups["taus"] = range(7 + 3 * k, 7 + 4 * k)
        groups["all"] = range(len(names))
        idx = []
        for c in ([columns] if isinstance(columns, str) else columns):
            if c in groups:
                idx += list(groups[c])
            elif c in names:
                idx.append(names.index(c))
            else:
                raise ValueError(f"unknown column {c!r}; names {names} or groups {sorted(groups)}")
        return tuple(idx)

    def sensitivities(self, x0, srp_coeff=0.0, dv=(), t_out=None, chunk=None, columns=None):
        """States and their derivatives: `(states (N, T, 6), jac (N, T, 6, P))` (or without the N axis for a single state), by forward-mode AD
        through the integrator. Columns (`sensitivity_columns`): the initial state (6, the state transition matrix), the SRP coefficient, then the
        impulse vectors dv_1 ... dv_k (3 each, ICRF axes); on request also `tau1 ... tauk` (times of the impulses, s) and `epoch` (s), see docs/integrate.md. The default is the first three groups. The derivative of a later state with respect to an impulse is taken after the impulse.
        `columns`: only some of them (cost is proportional to their number): names, or the groups "state", "srp", "dv1", "dv2", ...;
        the result has them in the order given."""
        idx = self._columns(columns)
        if idx not in self._sens_cache:
            self._sens_cache[idx] = jax.jit(lambda *a: self._sens(idx, *a))
        single, x0, srp, dvs, touts, inv = self._prepare(x0, srp_coeff, dv, t_out)
        tabs = (self.tables, self._rate_tables()) if (7 + 4 * (len(self.arcs) - 1)) in idx else None
        out, jac = self._apply(self._sens_cache[idx], x0, srp, dvs, touts, inv, chunk, tables=tabs)
        return (out[0], jac[0]) if single else (out, jac)

    # ------------------------------------------------------------------------------------------------------------------ step-size checks
    def step_errors(self, x0, srp_coeff=0.0, dv=(), chunk=None):
        """The local error estimate of every step (embedded 5th/3rd order formulas of DOP853, from the stages of the step itself): a list, one
        entry per arc, of arrays (N, n_steps, 2) = (position [km], velocity [km/s])."""
        single, x0, srp, dvs, touts, inv = self._prepare(x0, srp_coeff, dv, self.arcs[0].t_start)
        errs = self._apply(self._jit_err, x0, srp, dvs, touts, inv, chunk)
        return [np.asarray(e) for e in errs]

    def refined(self, factor: int = 2) -> "Propagator":
        """The same arcs with every step divided by `factor` (cached for factor 2)."""
        if factor == 2 and self._refined is not None:
            return self._refined
        arcs = [replace(a, step=h / factor) for a, h in zip(self.arcs, self.h)]
        r = Propagator(arcs, self.eph, self.output_frame, self.stage_unroll)
        if factor == 2:
            self._refined = r
        return r

    def check(self, x0, srp_coeff=0.0, dv=(), t_out=None, tol_pos=1e-3, tol_vel=1e-6, half_step=True, chunk=None) -> "StepReport":
        """Is the step small enough? Two tests on the samples `x0` (6,) or (N, 6):

        * the local error estimate of every step against `tol_pos` [km] and `tol_vel` [km/s] (ratio > 1: too coarse; this is a local error, the global
          error can be larger where the dynamics amplify it: a flyby, an unstable region);
        * the global test: the same run with every step halved, compared at `t_out` (default: the end of each arc). The difference is about
          (1 - 2^-8)^-1 times the error of this run, i.e. the error itself."""
        ests = self.step_errors(x0, srp_coeff, dv, chunk)
        A = len(self.arcs)
        N = ests[0].shape[0]
        ep, ev, ratio, tworst = np.zeros((N, A)), np.zeros((N, A)), np.zeros((N, A)), np.zeros((N, A))
        for i, e in enumerate(ests):
            r = np.maximum(e[..., 0] / tol_pos, e[..., 1] / tol_vel)                      # (N, n_steps)
            k = r.argmax(axis=1)
            ratio[:, i] = r.max(axis=1); ep[:, i] = e[..., 0].max(axis=1); ev[:, i] = e[..., 1].max(axis=1)
            tworst[:, i] = self.arcs[i].t_start + (k + 0.5) * self.h[i]
        rep = StepReport(est_pos=ep, est_vel=ev, ratio=ratio, t_worst=tworst, n_steps=tuple(self.n_steps), tol_pos=tol_pos, tol_vel=tol_vel)
        if half_step:
            t_chk = np.array([a.t_end for a in self.arcs]) if t_out is None else np.atleast_1d(np.asarray(t_out, float))
            a = np.asarray(self(x0, srp_coeff, dv, t_out=t_chk, chunk=chunk)); b = np.asarray(self.refined(2)(x0, srp_coeff, dv, t_out=t_chk, chunk=chunk))
            if a.ndim == 2:
                a, b = a[None], b[None]
            rep.t_check = t_chk
            rep.half_pos = np.linalg.norm(a[..., :3] - b[..., :3], axis=-1)
            rep.half_vel = np.linalg.norm(a[..., 3:] - b[..., 3:], axis=-1)
        return rep

    def tune(self, x0, srp_coeff=0.0, dv=(), tol_pos=1e-3, tol_vel=1e-6, target=0.5, max_iter=8, max_factor=4.0, chunk=None, verbose=False):
        """A propagator whose steps meet the tolerances on the samples `x0`: the number of steps of each arc is refined where the worst local error
        estimate (over all steps and samples) exceeds the tolerance, and coarsened where it is below `target` / 20 (never by more than `max_factor`
        at a time), until nothing changes. The arc boundaries, the models and the impulses stay as they are: the layout is the same for every sample,
        so one compiled shape. An arc dominated by one close approach gets many steps for it: split the arc there (`StepReport.t_worst`).
        Returns (propagator, report of the final layout)."""
        prop = self
        for it in range(max_iter):
            rep = prop.check(x0, srp_coeff, dv, tol_pos=tol_pos, tol_vel=tol_vel, half_step=False, chunk=chunk)
            r = rep.ratio.max(axis=0)
            new = []
            for n, ri in zip(prop.n_steps, r):
                if ri > 1.0 or ri < target / 20.0:
                    f = float(np.clip((max(ri, 1e-30) / target) ** (1.0 / 8.0), 1.0 / max_factor, max_factor))          # the estimate scales ~ h^8 (Hairer's combination)
                    new.append(max(1, math.ceil(n * f)))
                else:
                    new.append(n)
            if verbose:
                print(f"tune {it}: worst ratio {r.max():.3g}, steps {sum(prop.n_steps)} -> {sum(new)}")
            if tuple(new) == tuple(prop.n_steps):
                break
            arcs = [replace(a, step=(a.t_end - a.t_start) / n) for a, n in zip(prop.arcs, new)]
            prop = type(prop)(arcs, prop.eph, prop.output_frame, prop.stage_unroll)
        return prop, rep


@dataclass
class StepReport:
    """Result of `Propagator.check`. Arrays are (N samples, A arcs) unless stated."""
    est_pos: np.ndarray          # worst local position error estimate of the steps of the arc [km]
    est_vel: np.ndarray          # same for the velocity [km/s]
    ratio: np.ndarray            # max(est_pos / tol_pos, est_vel / tol_vel): above 1 the arc's step is too coarse
    t_worst: np.ndarray          # epoch of the worst step [s past J2000]
    n_steps: tuple
    tol_pos: float
    tol_vel: float
    t_check: np.ndarray | None = None
    half_pos: np.ndarray | None = None      # (N, T) |position(step) - position(step / 2)| at t_check [km]
    half_vel: np.ndarray | None = None      # (N, T) velocity [km/s]

    @property
    def ok(self) -> bool:
        return bool(self.ratio.max() <= 1.0)

    def summary(self) -> str:
        r = self.ratio.max(axis=0)
        lines = [f"local error estimate against tol_pos {self.tol_pos:g} km, tol_vel {self.tol_vel:g} km/s: worst ratio {r.max():.3g}" + ("" if self.ok else "  <-- step too coarse")]
        for i in np.argsort(r)[::-1][:5]:
            if r[i] > 0:
                lines.append(f"  arc {i}: ratio {r[i]:.3g} ({self.n_steps[i]} steps, worst sample {int(self.ratio[:, i].argmax())}, worst step at t = {self.t_worst[self.ratio[:, i].argmax(), i]:.0f} s)")
        if self.half_pos is not None:
            lines.append(f"step vs half step: max position difference {self.half_pos.max():.3g} km, velocity {self.half_vel.max():.3g} km/s (over {self.half_pos.shape[0]} samples, {self.half_pos.shape[1]} epochs)")
        return "\n".join(lines)
