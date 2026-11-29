"""A spacecraft near an integrated body (MIGRATION.md step 4): the body's state is part of the DBE-P state, integrated together with the
spacecraft, so a consumer can estimate it (DBE-P orbital/1: "everything uncertain is visible").

    eros = IntegratedBody("eros", central="sun", perturbers=("jupiter",), gm=4.46e-4, gm_in="param")
    backend = BodyAdapter(eros, third_bodies=("sun", "jupiter"), srp=True, step_s=600.0)
    res = backend.step(z, {"dv": dv}, t, dt, p)     # z = [r, v (spacecraft relative to EROS), r:EROS, v:EROS (relative to SUN)] (+ gm:EROS)

The native state (ICRF axes, km, km/s):
    r, v              the spacecraft relative to the integrated body (centre EROS)
    r:EROS, v:EROS    the body relative to its own central body (centre SUN, a body of the environment)
    gm:EROS           the body's GM [km^3/s^2], when `gm_in="state"` (a constant of the motion); else the parameter gm:EROS (DBE-P section 12, rule 5:
                      the same numbers either way)

Dynamics. The body: point mass of its central body plus the perturbers (direct and indirect terms), from the environment's ephemeris; no
back-reaction of the spacecraft. The spacecraft: didi's `ForceModel` centred on the body (its GM as the central term), the third bodies of
the ephemeris, and cannonball SRP with the Sun's direction from the body; the positions of the ephemeris bodies relative to the integrated body
use the body's state at each RK8 stage, so the two are integrated as one system. With no back-reaction the native J["z"] is block lower
triangular: the body's rows do not depend on the spacecraft (tested).

The step, the dense output (partial RK8 steps from the nodes), the controls (dv, optionally acc, on the spacecraft) and the status bits are
those of `Adapter`, which this class extends. Other frames (the spacecraft relative to the SUN or the EARTH, any axes) come from `make_body_backend`
(`dbep.Converted` with the environment: the integrated body is an entity of z, so the conversion reads it from z, DBE-P section 8.2 rule 8).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp

import dbep
from .dbep_adapter import Adapter, _C, rtn_matrix
from .dbep_environment import ENVIRONMENT_ID, dbep_name
from .ephemeris import Ephemeris, body_gm, rows_at
from .ephemeris.table import EphemerisTable
from .forces import ForceModel
from .integrate.rk8 import N_STAGES, _A, _B


@dataclass(frozen=True)
class IntegratedBody:
    """A body integrated with the spacecraft: `name` (didi name, lower case; DBE-P name upper case), its `central` body (a body of the
    ephemeris), the `perturbers` of its heliocentric motion, its `gm` [km^3/s^2] and whether that GM is a state slice or a parameter (`gm_in`)."""
    name: str
    central: str = "sun"
    perturbers: tuple = ()
    gm: float = 0.0
    gm_in: str = "param"

    def __post_init__(self):
        if self.gm_in not in ("param", "state"):
            raise ValueError(f"gm_in is 'param' or 'state', not {self.gm_in!r}")
        if self.name in (self.central, *self.perturbers):
            raise ValueError(f"{self.name!r} cannot be its own central body or perturber")


def rk8_step_n(f, y, h):
    """One DOP853-tableau RK8 step of any state size: `f(y_stage, s)` is the derivative at stage s (the caller holds the stage epochs)."""
    def stage(K, s):
        ys = y + h * (_A[s] @ K)
        return K.at[s].set(f(ys, s)), None
    K, _ = jax.lax.scan(stage, jnp.zeros((N_STAGES, y.shape[0])), jnp.arange(N_STAGES))
    return y + h * (_B @ K)


class BodyAdapter(Adapter):
    def __init__(self, body: IntegratedBody, step_s: float, *, third_bodies=("sun",), srp: bool = False, eph: Ephemeris | None = None,
                 differentiate=None, dv_frame: str = "ICRF", acc_intervals: int = 0, n_steps: int | None = None):
        if not step_s > 0:
            raise ValueError("step_s must be positive")
        if dv_frame not in ("ICRF", "RTN"):
            raise ValueError(f"dv_frame is 'ICRF' or 'RTN', not {dv_frame!r}")
        if acc_intervals < 0 or (n_steps is not None and (n_steps < 1 or (acc_intervals and n_steps % acc_intervals))):
            raise ValueError("n_steps must be positive and a multiple of acc_intervals")
        if srp and "sun" not in (*third_bodies, body.central):
            third_bodies = (*third_bodies, "sun")
        self.body, self.step_s, self.eph = body, float(step_s), eph if eph is not None else Ephemeris.load()
        self.dv_frame, self.acc_intervals, self.n_steps, self.stage_unroll = dv_frame, int(acc_intervals), n_steps, 1
        B, C = dbep_name(body.name), dbep_name(body.central)
        self._B = B
        # the spacecraft about the body (a ForceModel whose central body is the integrated one; its position is filled in at each stage)
        self.model = ForceModel(body.name, tuple(third_bodies), None, srp, (), gm_central=body.gm)
        self._body_model = ForceModel(body.central, tuple(body.perturbers))
        eph_bodies = tuple(dict.fromkeys([b for b in (*self.model.needs()[0], *self._body_model.needs()[0]) if b != body.name]))
        self._bodies, self._oriented = eph_bodies, ()
        self._stub_sc = EphemerisTable(None, None, None, (body.name, *eph_bodies), ())
        self._stub_body = EphemerisTable(None, None, None, eph_bodies, ())
        self._gm_bodies = tuple(dict.fromkeys([*third_bodies, body.central, *body.perturbers]))

        # -- parameters (the body's GM is a parameter or a state slice; a GM shared by both models, the Sun's say, is one parameter)
        params = [dbep.Param(f"gm:{dbep_name(b)}", (), body_gm(b), "km^3/s^2") for b in self._gm_bodies]
        if body.gm_in == "param":
            params.insert(0, dbep.Param(f"gm:{B}", (), float(body.gm), "km^3/s^2"))
        if srp:
            params.append(dbep.Param("cr_a_m", (), 0.0, "km^2/kg"))
        names = [q.name for q in params]
        diff = tuple(names) if differentiate is None else tuple(differentiate)
        unknown = [d for d in diff if d not in names]
        if unknown:
            raise ValueError(f"cannot differentiate {unknown}: the parameters are {names}")
        self._params = tuple(dbep.Param(q.name, q.shape, q.default, q.unit, q.name in diff) for q in params)
        self._diff = diff

        state = [dbep.Slice("r", 3, "position", "km", "ICRF", B), dbep.Slice("v", 3, "velocity", "km/s", "ICRF", B),
                 dbep.Slice(f"r:{B}", 3, "position", "km", "ICRF", C), dbep.Slice(f"v:{B}", 3, "velocity", "km/s", "ICRF", C)]
        if body.gm_in == "state":
            state.append(dbep.Slice(f"gm:{B}", 1, "gm", "km^3/s^2"))
        self._n_int = 12
        controls = [dbep.Control("dv", (3,), "delta_v", "km/s", "ICRF" if dv_frame == "ICRF" else f"RTN:{B}")]
        if self.acc_intervals:
            controls.append(dbep.Control("acc", (self.acc_intervals, 3), "acceleration", "km/s^2", "ICRF"))
        self._d = dbep.Descriptor(
            profile="orbital/1", time=dbep.TimeConvention("TDB", "J2000", "s"), state=tuple(state), controls=tuple(controls), params=self._params,
            capabilities=dbep.Capabilities(level=2, dense=True, batch=False, jit=True, reverse=False), ephemeris=ENVIRONMENT_ID)
        self._meta = self._d.state_meta()
        cov = [self.eph.coverage(b) for b in eph_bodies]
        self._window = (max(c[0] for c in cov), min(c[1] for c in cov))
        self._run = jax.jit(self._flow_and_jac, static_argnums=(2,))
        self._run_dense = jax.jit(self._dense_run, static_argnums=(2, 4))

    # -- the coupled step: overrides the single-body pieces of Adapter (the grid, dense output and Jacobians are inherited)
    def _parts(self, inp, fixed, n):
        z, u = inp["z"], inp["u"]
        p = {**fixed, **inp["p"]}
        b = self.body
        gm_body = z[12] if b.gm_in == "state" else p[f"gm:{self._B}"]
        gm = {g: p[f"gm:{dbep_name(g)}"] for g in self._gm_bodies}
        acc_sc = self.model.bind(self._stub_sc, gm={**gm, b.name: gm_body})
        acc_body = self._body_model.bind(self._stub_body, gm=gm)
        srp_coeff = p["cr_a_m"] * 1e6 if self.model.srp else 0.0             # km^2/kg -> m^2/kg, didi's unit
        ic = self._stub_body.index(b.central)
        dv = u["dv"] if self.dv_frame == "ICRF" else rtn_matrix(z[:3], z[3:]) @ u["dv"]
        per = n // self.acc_intervals if self.acc_intervals else n
        acc_u = u.get("acc")

        def one(y, k, t_k, length):
            pos, _ = rows_at(self.eph, self._bodies, (), t_k + _C * length)         # (12, n_bodies, 3), SSB-relative, the 12 stage epochs
            a_ctrl = jnp.zeros(3) if acc_u is None else acc_u[k // per]

            def f(ys, s):
                P = pos[s]
                pa = P[ic] + ys[6:9]                                                   # the integrated body, SSB-relative
                a_s = acc_sc(ys[:3], jnp.concatenate([pa[None], P]), None, srp_coeff) + a_ctrl
                a_b = acc_body(ys[6:9], P, None)
                out = jnp.concatenate([ys[3:6], a_s, ys[9:12], a_b])
                return out if y.shape[0] == 12 else jnp.concatenate([out, jnp.zeros(1)])     # gm:B in the state is constant
            return rk8_step_n(f, y, length)

        return z.at[3:6].add(dv), one

    def _flow(self, inp, fixed, n):
        y0, one = self._parts(inp, fixed, n)
        h = inp["dt"] / n

        def body(y, k):
            return one(y, k, inp["t"] + k * h, h), None
        y, _ = jax.lax.scan(body, y0, jnp.arange(n))
        return y

    def _status(self, z1, t, dt):
        lo, hi = self._window
        t_a, t_b = jnp.minimum(t, t + dt), jnp.maximum(t, t + dt)
        out = jnp.where((t_a < lo) | (t_b > hi), 1 << 3, 0)
        return (out | jnp.where(jnp.all(jnp.isfinite(z1)), 0, 1 << 5)).astype(jnp.int32)


def make_body_backend(body: IntegratedBody, step_s: float, *, state: dbep.StateRequest | None = None, eph: Ephemeris | None = None, **kw):
    """A `BodyAdapter` that honours `state`: native for the spacecraft relative to the body (and the body relative to its central body), else
    `dbep.Converted` with the adapter's environment; the body is an entity of z, so a request relative to the SUN or the EARTH reads it from z."""
    native = BodyAdapter(body, step_s, eph=eph, **kw)
    if state is None:
        return native
    nd = native.describe()
    have = {s.name: s for s in nd.state}
    if all((not s.centre or s.centre == have[s.name].centre) and (not s.axes or s.axes == "ICRF") for s in state.slices if s.name in have):
        dbep.check(dbep.Requires("orbital/1", state=state), nd)
        return native
    return dbep.Converted(native, state, native.environment())
