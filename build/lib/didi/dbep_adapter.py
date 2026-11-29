"""didi as a DBE-P back-end (MIGRATION.md step 1): one force model, stepped from (z, u, t, dt, p) with every Jacobian block.

    from didi.dbep_adapter import Adapter
    backend = Adapter(ForceModel("earth", ("sun", "moon"), srp=True), step_s=600.0, acc_intervals=4)
    res = backend.step(z, {"dv": dv}, t, dt, {"cr_a_m": 1e-8})        # res.z, res.J["z"], res.J["t"], res.J["p"]["gm:EARTH"], ...

What a step is. Fixed-step RK8 (the DOP853 tableau of `integrate.rk8`) over [t, t + dt] in `n = round(|dt| / step_s)` equal steps (rounded up to a
multiple of `acc_intervals`). Unlike `Propagator`, which hoists the ephemeris into tables for fixed arc epochs, the ephemeris is evaluated at the
stage epochs inside the step, so the step is a pure function of `t` and `dt` and the time blocks `J["t"]` (explicit time dependence: ephemerides,
orientation of the central body) and `J["dt"]` (the flow at the end) come from automatic differentiation like every other block. `n` must be known
when the step is traced: from a concrete `dt`, or fixed with `n_steps=` (needed when `dt` itself is traced). It is chosen by rounding so that a small
change of `dt` does not change it, which keeps the step differentiable in `dt`.

Coordinates (DBE-P section 8). The state is z = (r [km], v [km/s]) of the spacecraft relative to the force model's central body, ICRF axes. A
`StateRequest` for those coordinates is accepted; any other centre, axes or unit is refused at construction (`DBEPUnsupported`). Other frames
come from `make_backend` (`dbep.Converted` over this adapter, with its environment). Names are DBE-P's (`dbep_environment.dbep_name`): the
Mars system and the outer planets are the barycentres didi's ephemeris has, BARY:MARS, BARY:JUPITER, ...

Environment (DBE-P 0.9, section 8.7). `environment()` is the `DidiEnvironment` of the adapter's ephemeris (DE440 and the IAU orientation of
EARTH, MOON, MARS); its id is the descriptor's `ephemeris`.

Controls (profile orbital/1).
  dv   (3,)  km/s     impulse at the start of the step, before propagation; `dv_frame` "ICRF" or "RTN" (radial, transverse, normal of the state
                      before the impulse, relative to the central body; J["z"] includes the derivative of that frame). The descriptor
                      declares it (DBE-P 0.7 `Control.frame`): "ICRF" or "RTN:<CENTRAL BODY>"
  acc  (m, 3) km/s^2  known acceleration, ICRF axes, constant on each of `acc_intervals` = m equal sub-intervals of dt (declared only if m > 0); the
                      sub-intervals end on RK8 steps, so no discontinuity falls inside a step

Parameters.
  gm:<BODY>  km^3/s^2  point-mass GM of the central body and of each third body (the harmonics keep the GM of their field); gm:BARY:MARS etc.
                       for the system barycentres
  cr_a_m     km^2/kg   Cr A/m of the cannonball SRP (if the model has SRP); didi's `srp_coeff` is the same quantity in m^2/kg
Which parameters are differentiated is fixed at construction (`differentiate=`; default all), as DBE-P section 6 asks.

Status bits (DBE-P section 10, bit k is the value 1 << k): 3 (8) the step leaves the ephemeris window, 5 (32) a non-finite state. Nothing raises
inside jit.

Dense output (MIGRATION step 2; capability level 2). `res.dense(t_vec, partials)` evaluates epochs inside the step on the step's own grid:
the RK8 node states (t + k h) are recomputed, and each epoch is reached by one partial RK8 step from the node before it, as `Propagator`'s
output does. It is as accurate as the nodes (8th order; no interpolation formula), equals the step at t + dt, and agrees with a half-length
step to rounding (measured 4e-16 relative per Jacobian block; the step's own accuracy by step-size halving is about 1e-15 on the test cases).
With `partials=False` no tangent is propagated: the cost is that of one step without derivatives. With `partials=True` one forward-mode pass
over the inputs (state, controls, t, parameters) carries the node tangents once for all epochs; J["dt"] is the derivative with respect to each
epoch's own offset (the observation time tag) and comes from one extra jvp.
Memory of one dense call: the node states, (n + 1) x 6 floats, and with partials their tangents, (n + 1) x 6 x c with c = 6 + 3 (dv) +
3 m (acc) + the differentiated parameters + 1 (t); n = round(dt / step_s). Example: one day at 600 s with 4 parameters and no acc is
145 x 6 x 14 floats, 97 kB.
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

import dbep
from .dbep_environment import ENVIRONMENT_ID, DidiEnvironment, dbep_name
from .ephemeris import Ephemeris, body_gm, rows_at
from .ephemeris.table import EphemerisTable
from .forces import ForceModel
from .integrate.rk8 import STAGE_FRACTIONS, rk8_step

jax.config.update("jax_enable_x64", True)

EPHEMERIS_ID = ENVIRONMENT_ID
_C = jnp.asarray(STAGE_FRACTIONS)
_UNITS = {"r": "km", "v": "km/s"}


def rtn_matrix(r, v):
    """(3, 3) with columns R (radial), T (transverse), N (orbit normal) in ICRF axes: dv_icrf = M @ dv_rtn."""
    R = r / jnp.linalg.norm(r)
    h = jnp.cross(r, v)
    N = h / jnp.linalg.norm(h)
    return jnp.stack([R, jnp.cross(N, R), N], axis=1)


class Adapter:
    def __init__(self, model: ForceModel, step_s: float, *, eph: Ephemeris | None = None, state: dbep.StateRequest | None = None,
                 differentiate=None, dv_frame: str = "ICRF", acc_intervals: int = 0, n_steps: int | None = None, stage_unroll: int = 1):
        if not step_s > 0:
            raise ValueError("step_s must be positive")
        if dv_frame not in ("ICRF", "RTN"):
            raise ValueError(f"dv_frame is 'ICRF' or 'RTN', not {dv_frame!r}")
        if acc_intervals < 0 or (n_steps is not None and (n_steps < 1 or (acc_intervals and n_steps % acc_intervals))):
            raise ValueError("n_steps must be positive and a multiple of acc_intervals")
        self.model, self.step_s, self.eph = model, float(step_s), eph if eph is not None else Ephemeris.load()
        self.dv_frame, self.acc_intervals, self.n_steps, self.stage_unroll = dv_frame, int(acc_intervals), n_steps, stage_unroll
        centre = dbep_name(model.central)

        # -- the requested coordinates: native only in step 1
        for sr in (state.slices if state else ()):
            if sr.name not in _UNITS:
                raise dbep.DBEPUnsupported(f"no state slice {sr.name!r} (the state is 'r', 'v')")
            if sr.centre and sr.centre != centre:
                raise dbep.DBEPUnsupported(f"slice {sr.name!r}: centre {sr.centre!r} requested, the native centre is {centre!r} "
                                           "(other frames: make_backend, dbep.Converted)")
            if sr.axes and sr.axes != "ICRF":
                raise dbep.DBEPUnsupported(f"slice {sr.name!r}: axes {sr.axes!r} requested, native are 'ICRF' (other frames: make_backend)")
            if sr.unit and sr.unit != _UNITS[sr.name]:
                raise dbep.DBEPUnsupported(f"slice {sr.name!r}: unit {sr.unit!r} requested, native is {_UNITS[sr.name]!r}")

        # -- parameters
        self._gm_bodies = (model.central, *model.third_bodies)
        params = [dbep.Param(f"gm:{dbep_name(b)}", (), self._gm_default(b), "km^3/s^2") for b in self._gm_bodies]
        if model.srp:
            params.append(dbep.Param("cr_a_m", (), 0.0, "km^2/kg"))
        names = [q.name for q in params]
        diff = tuple(names) if differentiate is None else tuple(differentiate)
        unknown = [d for d in diff if d not in names]
        if unknown:
            raise ValueError(f"cannot differentiate {unknown}: the parameters are {names}")
        self._params = tuple(dbep.Param(q.name, q.shape, q.default, q.unit, q.name in diff) for q in params)
        self._diff = diff

        controls = [dbep.Control("dv", (3,), "delta_v", "km/s", "ICRF" if dv_frame == "ICRF" else f"RTN:{centre}")]
        if self.acc_intervals:
            controls.append(dbep.Control("acc", (self.acc_intervals, 3), "acceleration", "km/s^2", "ICRF"))

        self._d = dbep.Descriptor(
            profile="orbital/1", time=dbep.TimeConvention("TDB", "J2000", "s"),
            state=(dbep.Slice("r", 3, "position", "km", "ICRF", centre), dbep.Slice("v", 3, "velocity", "km/s", "ICRF", centre)),
            controls=tuple(controls), params=self._params,
            capabilities=dbep.Capabilities(level=2, dense=True, batch=False, jit=True, reverse=False),
            ephemeris=EPHEMERIS_ID)
        self._meta = self._d.state_meta()

        # -- static pieces of the force model
        self._bodies, self._oriented = model.needs()
        self._stub = EphemerisTable(None, None, None, self._bodies, self._oriented)          # names only: `bind` reads the indices
        cov = [self.eph.coverage(b) for b in self._bodies]
        self._window = (max(c[0] for c in cov), min(c[1] for c in cov))
        self._run = jax.jit(self._flow_and_jac, static_argnums=(2,))
        self._run_dense = jax.jit(self._dense_run, static_argnums=(2, 4))

    def environment(self) -> DidiEnvironment:
        """The models of this adapter's dynamics (DBE-P section 8.7)."""
        if getattr(self, "_env", None) is None:
            self._env = DidiEnvironment(self.eph)
        return self._env

    def _gm_default(self, body):
        if body == self.model.central and self.model.gm_central is not None:
            return float(self.model.gm_central)
        return body_gm(body)

    # ------------------------------------------------------------------------------------------------------------ protocol
    def describe(self) -> dbep.Descriptor:
        return self._d

    def n_for(self, dt) -> int:
        """Number of RK8 steps for a step of duration `dt` (concrete), or `n_steps` when fixed."""
        if self.n_steps is not None:
            return self.n_steps
        try:
            dtf = float(dt)
        except (TypeError, jax.errors.ConcretizationTypeError):
            raise TypeError("dt is traced: build the Adapter with n_steps= so the number of RK8 steps is known when tracing") from None
        n = max(1, round(abs(dtf) / self.step_s))
        m = self.acc_intervals
        return m * math.ceil(n / m) if m else n

    def step(self, z, u, t, dt, p) -> dbep.StepResult:
        n = self.n_for(dt)
        u = {"dv": jnp.zeros(3), **({"acc": jnp.zeros((self.acc_intervals, 3))} if self.acc_intervals else {}), **u}
        pp = {q.name: jnp.asarray(p.get(q.name, q.default), dtype=jnp.float64) for q in self._params}
        f64 = lambda a: jnp.asarray(a, dtype=jnp.float64)
        inp = {"z": f64(z), "u": {k: f64(v) for k, v in u.items()}, "t": f64(t), "dt": f64(dt),
               "p": {k: v for k, v in pp.items() if k in self._diff}}
        fixed = {k: v for k, v in pp.items() if k not in self._diff}
        z1, J = self._run(inp, fixed, n)

        def dense(t_vec, partials=False):
            taus = jnp.atleast_1d(jnp.asarray(t_vec, dtype=jnp.float64)) - inp["t"]
            zs, Js = self._run_dense(inp, fixed, n, taus, bool(partials))
            return dbep.DenseResult(z=zs, meta=self._meta, J=Js)

        return dbep.StepResult(z=z1, J=J, status=self._status(z1, inp["t"], inp["dt"]), meta=self._meta, _dense=dense)

    # ------------------------------------------------------------------------------------------------------------ the map
    def _flow_and_jac(self, inp, fixed, n):
        g = lambda i: self._flow(i, fixed, n)
        return g(inp), jax.jacfwd(g)(inp)

    def _parts(self, inp, fixed, n):
        """(state after the impulse, one(y, k, t_k, length)): one RK8 step of `length` from the state y at the epoch t_k, with the control
        acceleration of the sub-interval of node k. Shared by the step and the dense output."""
        z, u = inp["z"], inp["u"]
        p = {**fixed, **inp["p"]}
        m = self.model
        gm = {b: p[f"gm:{dbep_name(b)}"] for b in self._gm_bodies}
        srp_coeff = p["cr_a_m"] * 1e6 if m.srp else 0.0                       # km^2/kg -> m^2/kg, didi's unit
        force = m.bind(self._stub, gm=gm)
        dv = u["dv"] if self.dv_frame == "ICRF" else rtn_matrix(z[:3], z[3:]) @ u["dv"]
        per = n // self.acc_intervals if self.acc_intervals else n
        acc_u = u.get("acc")

        def one(y, k, t_k, length):
            pos, rot = rows_at(self.eph, self._bodies, self._oriented, t_k + _C * length)      # the 12 stage epochs
            a_ctrl = jnp.zeros(3) if acc_u is None else acc_u[k // per]
            f = lambda r, P, R, s: force(r, P, R, s) + a_ctrl
            return rk8_step(f, y, length, pos, rot, srp_coeff, self.stage_unroll)

        return z.at[3:].add(dv), one

    def _nodes(self, inp, fixed, n, h):
        """(node states (n + 1, 6) at t + k h, the step function): the grid of a step, kept for its dense output."""
        y0, one = self._parts(inp, fixed, n)
        t = inp["t"]

        def body(y, k):
            yn = one(y, k, t + k * h, h)
            return yn, yn
        _, ys = jax.lax.scan(body, y0, jnp.arange(n))
        return jnp.concatenate([y0[None], ys]), one

    def _dense_states(self, inp_wo_dt, fixed, n, h, taus):
        """States at the offsets `taus` from the start: one partial RK8 step from the node before each epoch (as `Propagator` does), on the grid
        of the step (h fixed), so the dense output is as accurate as the nodes and equals the step at its end."""
        Y, one = self._nodes({**inp_wo_dt, "dt": h * n}, fixed, n, h)
        k = jnp.clip(jnp.floor(jax.lax.stop_gradient(taus) / h), 0, n - 1).astype(jnp.int32)
        t = inp_wo_dt["t"]
        return jax.vmap(lambda kk, tau: one(Y[kk], kk, t + kk * h, tau - kk * h))(k, taus)

    def _dense_run(self, inp, fixed, n, taus, partials):
        """(states (m, 6), Jacobian tree with a leading m axis or None). The grid is the step's (h = dt / n, not differentiated). J["dt"] is the
        derivative with respect to each epoch's own offset (the observation time tag, DBE-P section 7), J["t"] the shift of the start at fixed
        offsets; the other blocks are relative to the start of the step. Without `partials` no tangent is propagated."""
        h = jax.lax.stop_gradient(inp["dt"]) / n
        i = {k: v for k, v in inp.items() if k != "dt"}
        f = lambda ii, tt: self._dense_states(ii, fixed, n, h, tt)
        zs = f(i, taus)
        if not partials:
            return zs, None
        J = jax.jacfwd(f, argnums=0)(i, taus)                                     # z, u, t, p: one forward pass shared by all epochs
        J["dt"] = jax.jvp(lambda tt: f(i, tt), (taus,), (jnp.ones_like(taus),))[1]   # z_i depends on tau_i only: one jvp gives every d z_i / d tau_i
        return zs, J

    def _flow(self, inp, fixed, n):
        z, u, t, dt = inp["z"], inp["u"], inp["t"], inp["dt"]
        p = {**fixed, **inp["p"]}
        m = self.model
        gm = {b: p[f"gm:{dbep_name(b)}"] for b in self._gm_bodies}
        srp_coeff = p["cr_a_m"] * 1e6 if m.srp else 0.0                       # km^2/kg -> m^2/kg, didi's unit
        force = m.bind(self._stub, gm=gm)

        dv = u["dv"] if self.dv_frame == "ICRF" else rtn_matrix(z[:3], z[3:]) @ u["dv"]
        y0 = z.at[3:].add(dv)
        h = dt / n
        per = n // self.acc_intervals if self.acc_intervals else n
        acc_u = u.get("acc")

        def body(y, k):
            times = t + (k + _C) * h                                            # the 12 stage epochs of step k
            pos, rot = rows_at(self.eph, self._bodies, self._oriented, times)
            a_ctrl = jnp.zeros(3) if acc_u is None else acc_u[k // per]
            f = lambda r, P, R, s: force(r, P, R, s) + a_ctrl
            return rk8_step(f, y, h, pos, rot, srp_coeff, self.stage_unroll), None

        y, _ = jax.lax.scan(body, y0, jnp.arange(n))
        return y

    def _status(self, z1, t, dt):
        lo, hi = self._window
        t_a, t_b = jnp.minimum(t, t + dt), jnp.maximum(t, t + dt)
        out = jnp.where((t_a < lo) | (t_b > hi), 1 << 3, 0)
        return (out | jnp.where(jnp.all(jnp.isfinite(z1)), 0, 1 << 5)).astype(jnp.int32)


# ------------------------------------------------------------------------------------------------------------ requested frames
def _needs_conversion(model, state):
    centre = dbep_name(model.central)
    return state is not None and any((s.centre and s.centre != centre) or (s.axes and s.axes != "ICRF") for s in state.slices)


def make_backend(model: ForceModel, step_s: float, *, state: dbep.StateRequest | None = None, eph: Ephemeris | None = None,
                 env: DidiEnvironment | None = None, **kw):
    """A DBE-P back-end of one force model that honours `state`. A request for the native frame (the model's central body, ICRF) gives the
    `Adapter` itself; any other frame the environment knows (another centre, ECLIPJ2000, BODY:EARTH/MOON/MARS) wraps it in `dbep.Converted` with
    the adapter's `DidiEnvironment`, so the state, every Jacobian block (with the time terms of moving centres and rotating axes, and the blocks
    of the orientation parameters) and the dense output are those of the requested frame. A frame the environment does not know is refused here
    (`DBEPUnsupported`). `kw` goes to `Adapter`."""
    eph = eph if eph is not None else (env.eph if env is not None else Ephemeris.load())
    if not _needs_conversion(model, state):
        native = Adapter(model, step_s, eph=eph, state=state, **kw)
        if env is not None:
            native._env = env
        return native
    native_req = dbep.StateRequest(tuple(dbep.SliceRequest(s.name, "", "", s.unit) for s in state.slices))
    native = Adapter(model, step_s, eph=eph, state=native_req, **kw)
    if env is not None:
        native._env = env
    return dbep.Converted(native, state, native.environment())
