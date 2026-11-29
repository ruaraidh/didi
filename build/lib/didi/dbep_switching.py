"""One DBE-P back-end whose centre of integration changes at fixed epochs (DBE-P 0.9, section 8.2 rule 10: the centre of integration is
invisible).

    backend = layout_backend([Arc(ForceModel("earth", ("moon", "sun")), t0, t_sw, step=600.0),
                              Arc(ForceModel("moon", ("earth", "sun")), t_sw, t_end, step=300.0)], state=EARTH_ICRF)
    res = backend.step(z, {"dv": dv}, t, dt, p)            # any t, dt: a step across t_sw is integrated about the Earth, then about the Moon

The consumer sees one back-end with one requested frame and steps across the switch epochs as if they were not there. Inside, a step is cut at
the switch epochs that fall in it; each piece runs on the back-end of its arc (`make_backend`, all with the same `StateRequest` and the same
environment), and the pieces' blocks are composed so that the result is the Jacobian tree of the whole step:

    J["z"] = Phi_n ... Phi_1                         J["u"]["dv"] = Phi_n ... Phi_2 J_1["u"]["dv"]     (the impulse acts at the start of the step)
    J["p"] = sum_k Phi_n ... Phi_(k+1) J_k["p"]       (a piece whose model lacks a parameter contributes nothing)
    J["t"] = Phi_n ... Phi_2 (J_1["t"] - J_1["dt"]) + J_n["dt"]       J["dt"] = J_n["dt"]

The switch epochs are fixed when the model is built and are not differentiated: shifting the step moves its ends, not the switches (the first
piece gets shorter, the last one longer). They have no physical meaning: moving one changes the result only at the level of the integration error.

Limits: the split is decided in Python, so `t` and `dt` must be concrete (not traced) and the descriptor declares `jit=False`; a step is forward
(dt > 0) when a switch falls inside it; controls are impulses (`dv`) only.
"""
from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np

import dbep

from .dbep_adapter import make_backend
from .dbep_environment import DidiEnvironment
from .ephemeris import Ephemeris


class SwitchingBackend:
    """`backends`: one DBE-P back-end per span, all honouring the same `StateRequest` with the same environment; `switches`: the epochs between
    consecutive spans [TDB s], increasing, fixed with the model. Span k is used between switches[k-1] and switches[k]."""

    def __init__(self, backends, switches):
        if len(backends) != len(switches) + 1:
            raise ValueError("one back-end per span: len(backends) == len(switches) + 1")
        if any(b <= a for a, b in zip(switches, switches[1:])):
            raise ValueError("switch epochs must increase")
        self.backends, self.switches = tuple(backends), tuple(float(s) for s in switches)
        ds = [b.describe() for b in self.backends]
        first = ds[0]
        for d in ds[1:]:
            if d.state != first.state:
                raise dbep.DBEPUnsupported("every span must give the state in the same frame (one StateRequest for all)")
            if d.ephemeris != first.ephemeris:
                raise dbep.DBEPUnsupported(f"one environment per scenario: {first.ephemeris!r} and {d.ephemeris!r}")
            if {c.name: c for c in d.controls} != {c.name: c for c in first.controls}:
                raise dbep.DBEPUnsupported("every span must declare the same controls")
        if any(c.role != "delta_v" for c in first.controls):
            raise dbep.DBEPUnsupported("a switching back-end supports impulses (dv) only")
        params, seen = [], set()
        for d in ds:                                              # the union of the spans' parameters, by name
            for q in d.params:
                if q.name not in seen:
                    params.append(q)
                    seen.add(q.name)
        self._names = [{q.name for q in d.params} for d in ds]
        self._d = dataclasses.replace(first, params=tuple(params), capabilities=dataclasses.replace(first.capabilities, jit=False))
        self._meta = self._d.state_meta()
        self._pnames = tuple(q.name for q in params if q.differentiated)

    def describe(self) -> dbep.Descriptor:
        return self._d

    def environment(self):
        return self.backends[0].environment()

    def _span(self, a, b):
        return int(np.searchsorted(self.switches, 0.5 * (a + b)))

    def _pieces(self, t, dt):
        """[(span, start, end)] covering [t, t + dt]."""
        inside = [s for s in self.switches if min(t, t + dt) < s < max(t, t + dt)]
        if inside and dt < 0:
            raise NotImplementedError("a backward step across a switch epoch")
        edges = [t] + inside + [t + dt]
        return [(self._span(a, b), a, b) for a, b in zip(edges[:-1], edges[1:])]

    def _p_for(self, k, p):
        return {n: v for n, v in p.items() if n in self._names[k]}

    def _full_p(self, k, Jp, n_z):
        """J["p"] of span k over the union of parameters (zero for a parameter its model lacks)."""
        out = {}
        for q in self._d.params:
            if q.differentiated:
                out[q.name] = jnp.asarray(Jp[q.name]) if q.name in Jp else jnp.zeros((n_z,) + tuple(q.shape))
        return out

    def step(self, z, u, t, dt, p) -> dbep.StepResult:
        try:
            t, dt = float(t), float(dt)
        except TypeError:
            raise TypeError("SwitchingBackend needs a concrete t and dt (the split at the switch epochs is decided in Python)") from None
        n_z = self._meta.n_z
        pieces = self._pieces(t, dt)
        res, x = [], jnp.asarray(z, dtype=jnp.float64)
        zero_u = {c.name: jnp.zeros(c.shape) for c in self._d.controls}
        for m, (k, a, b) in enumerate(pieces):
            r = self.backends[k].step(x, u if m == 0 else zero_u, a, b - a, self._p_for(k, p))
            res.append(r)
            x = jnp.asarray(r.z)
        if len(pieces) == 1:
            J = dict(res[0].J)
            J["p"] = self._full_p(pieces[0][0], res[0].J.get("p", {}), n_z)
            heads = None
        else:
            heads = self._heads(res, pieces)                      # blocks at the start of each piece, relative to the start of the step
            last, Hn = res[-1], heads[-1]
            Phi = jnp.asarray(last.J["z"])
            Jp_last = self._full_p(pieces[-1][0], last.J.get("p", {}), n_z)
            J = {"z": Phi @ Hn["z"], "t": Phi @ Hn["t"] + jnp.asarray(last.J["dt"]), "dt": jnp.asarray(last.J["dt"]),
                 "u": {n: jnp.tensordot(Phi, v, axes=1) for n, v in Hn["u"].items()},
                 "p": {n: jnp.tensordot(Phi, Hn["p"][n], axes=1) + Jp_last[n] for n in self._pnames}}
        status = jnp.bitwise_or.reduce(jnp.stack([jnp.asarray(r.status, jnp.int32) for r in res]))

        def dense(t_vec, partials=False):
            tv = np.atleast_1d(np.asarray(t_vec, float))
            starts = np.array([a for _, a, _ in pieces])
            which = np.clip(np.searchsorted(starts, tv, side="right") - 1, 0, len(pieces) - 1) if len(pieces) > 1 else np.zeros(len(tv), int)
            zs = [None] * len(tv)
            Js = [None] * len(tv)
            for m in sorted(set(which.tolist())):
                idx = np.nonzero(which == m)[0]
                d = res[m].dense(tv[idx], partials)
                for j, i in enumerate(idx):
                    zs[i] = jnp.asarray(d.z[j])
                    if partials:
                        Jd = {key: (v[j] if not isinstance(v, dict) else {n: w[j] for n, w in v.items()}) for key, v in d.J.items()}
                        Js[i] = self._dense_blocks(m, pieces, heads, Jd, n_z)
            Z = jnp.stack(zs)
            if not partials:
                return dbep.DenseResult(z=Z, meta=self._meta, J=None)
            Jt = {key: (jnp.stack([j[key] for j in Js]) if not isinstance(Js[0][key], dict)
                        else {n: jnp.stack([j[key][n] for j in Js]) for n in Js[0][key]}) for key in Js[0]}
            return dbep.DenseResult(z=Z, meta=self._meta, J=Jt)

        return dbep.StepResult(z=x, J=J, status=status, meta=self._meta, _dense=dense)

    def _heads(self, res, pieces):
        """For each piece m >= 1: the blocks of the state at its start (a fixed switch epoch) relative to the inputs of the whole step. The start of
        the step shifts with t while the switch stays: d z(T_1)/dt = J_1["t"] - J_1["dt"]."""
        n_z = self._meta.n_z
        r0 = res[0]
        H = {"z": jnp.asarray(r0.J["z"]), "t": jnp.asarray(r0.J["t"]) - jnp.asarray(r0.J["dt"]),
             "u": {n: jnp.asarray(v) for n, v in r0.J.get("u", {}).items()}, "p": self._full_p(pieces[0][0], r0.J.get("p", {}), n_z)}
        heads = [None, H]
        for m in range(1, len(res) - 1):
            r = res[m]
            Phi = jnp.asarray(r.J["z"])
            Jp = self._full_p(pieces[m][0], r.J.get("p", {}), n_z)
            H = {"z": Phi @ H["z"], "t": Phi @ H["t"], "u": {n: jnp.tensordot(Phi, v, axes=1) for n, v in H["u"].items()},
                 "p": {n: jnp.tensordot(Phi, H["p"][n], axes=1) + Jp[n] for n in self._pnames}}
            heads.append(H)
        return heads

    def _dense_blocks(self, m, pieces, heads, Jd, n_z):
        """Blocks of a dense epoch in piece m relative to the start of the whole step. In piece 0 they are the piece's own. In a later piece the
        epoch's offset from the step's start is fixed for J["t"], so shifting t moves the epoch: J["t"] = Phi H["t"] + Jd["dt"]."""
        if m == 0:
            out = dict(Jd)
            out["p"] = self._full_p(pieces[0][0], Jd.get("p", {}), n_z)
            return out
        H = heads[m]
        Phi = jnp.asarray(Jd["z"])
        Jp = self._full_p(pieces[m][0], Jd.get("p", {}), n_z)
        return {"z": Phi @ H["z"], "t": Phi @ H["t"] + jnp.asarray(Jd["dt"]), "dt": jnp.asarray(Jd["dt"]),
                "u": {n: jnp.tensordot(Phi, v, axes=1) for n, v in H["u"].items()},
                "p": {n: jnp.tensordot(Phi, H["p"][n], axes=1) + Jp[n] for n in self._pnames}}


def layout_backend(arcs, state: dbep.StateRequest, *, eph: Ephemeris | None = None, **kw) -> SwitchingBackend:
    """One back-end for a didi layout (consecutive `integrate.Arc`s), in the frame of `state`: the centre of integration changes at the arcs'
    boundaries, inside a step if need be (DBE-P section 8.2, rule 10). The step size of each arc is its `step`, or the one from its
    `nominal_radius_km` (as `Propagator` chooses it). `kw` goes to every `Adapter`."""
    from .integrate.propagator import nominal_step
    if state is None:
        raise ValueError("a switching back-end needs a StateRequest: its pieces must share one frame")
    arcs = list(arcs)
    for a, b in zip(arcs, arcs[1:]):
        if abs(float(a.t_end) - float(b.t_start)) > 1e-9:
            raise ValueError(f"the arcs are not consecutive: one ends at {float(a.t_end)}, the next starts at {float(b.t_start)}")
    eph = eph if eph is not None else Ephemeris.load()
    env = DidiEnvironment(eph)
    backs = []
    for a in arcs:
        step = a.step if a.step is not None else nominal_step(a.model.central, a.nominal_radius_km, a.step_factor)
        backs.append(make_backend(a.model, step, state=state, eph=eph, env=env, **kw))
    return SwitchingBackend(backs, [float(a.t_start) for a in arcs[1:]])
