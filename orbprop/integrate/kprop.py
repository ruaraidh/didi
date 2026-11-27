"""`KernelPropagator`: the same arcs, impulses, outputs and checks as `Propagator`, run by a host loop over the shared compiled kernels
(`kernels.py`) instead of one jitted program per layout: nothing is compiled per layout, epoch, step count or number of arcs."""
from __future__ import annotations

import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from ..ephemeris import Ephemeris
from .kernels import K_CHUNK, M_OUT, boundary_kernel, kernels_for
from .propagator import Arc, Propagator, nominal_step
from .rk8 import STAGE_FRACTIONS

SF = np.asarray(STAGE_FRACTIONS)


class KernelPropagator(Propagator):
    def __init__(self, arcs, eph: Ephemeris | None = None, output_frame: str | None = None, stage_unroll: int = 1):
        self.arcs = tuple(arcs)
        if not self.arcs:
            raise ValueError("at least one arc is needed")
        self.eph = eph if eph is not None else Ephemeris.load()
        self.output_frame = output_frame
        self.stage_unroll = stage_unroll
        for a, b in zip(self.arcs[:-1], self.arcs[1:]):
            if abs(a.t_end - b.t_start) > 1e-6:
                raise ValueError(f"the arcs are not contiguous: one ends at {a.t_end} s and the next starts at {b.t_start} s")
        self.n_steps, self.h = [], []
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
            self.n_steps.append(n); self.h.append((a.t_end - a.t_start) / n)
        self.kern = [kernels_for(a.model, stage_unroll) for a in self.arcs]
        self._refined = None
        self._starts = np.array([a.t_start for a in self.arcs])

    # ------------------------------------------------------------------------------------------------------------------ host loop
    def _out_frame(self, arc):
        return None if self.output_frame is None or self.output_frame == arc.model.central else (arc.model.central, self.output_frame)

    def _seeds(self, idx, N):
        """Tangent seeds of the columns `idx` (p layout [x0 (6), srp, dv (3k), tau (k), epoch]): the initial matrix (N, 6, P), the SRP tangents (P,), the epoch tangents (P,)."""
        k = len(self.arcs) - 1
        S0, dsrp, deps = np.zeros((N, 6, len(idx))), np.zeros(len(idx)), np.zeros(len(idx))
        for j, c in enumerate(idx):
            if c < 6: S0[:, c, j] = 1.0
            elif c == 6: dsrp[j] = 1.0
            elif c == 7 + 4 * k: deps[j] = 1.0
        return S0, dsrp, deps

    def _walk(self, x0, srp, dvs, t_out, errors=False, idx=None, keep=False, stop=None):
        """One group of samples through the arcs (the first `stop`). `t_out`: tuple (one numpy array per arc) of output epochs, or None.
        Returns (outs, errs, nodes): the outputs per arc with outputs, (N, m, 6) or, with the columns `idx`, ((N, m, 6), (N, m, 6, P)); the error
        estimates per arc (N, n, 2); and with `keep` the node states per arc {i: (Y (N, n + 1, 6), S (N, n + 1, 6, P) | None)}."""
        eph, y, k = self.eph, x0, len(self.arcs) - 1
        N = x0.shape[0]
        tan = idx is not None
        if tan:
            S, dsrp, deps = self._seeds(idx, N)
            has_eps = bool(np.asarray(deps).any())
        outs, errs, nodes = [], [], {}
        for i, arc in enumerate(self.arcs[:stop]):
            if i > 0:
                prev, m = self.arcs[i - 1], i - 1
                frm, to = (prev.model.central, arc.model.central) if prev.model.central != arc.model.central else (None, None)
                bk = boundary_kernel(frm, to, tan)
                if tan:
                    A = np.zeros((6, len(idx))); tmask = np.zeros(len(idx))
                    for j, c in enumerate(idx):
                        if 7 + 3 * m <= c < 10 + 3 * m: A[3 + c - 7 - 3 * m, j] = 1.0
                        if c == 7 + 3 * k + m: tmask[j] = 1.0
                    y, S = bk(eph, y, S, dvs[m], np.float64(arc.t_start), A, tmask, deps)
                else:
                    y = bk(eph, y, dvs[m], np.float64(arc.t_start))
            kern, h, n = self.kern[i], self.h[i], self.n_steps[i]
            srp_a, dsrp_a = srp * arc.srp_scale, (dsrp * arc.srp_scale if tan else None)
            adv = kern.advance_tan(has_eps) if tan else kern.advance(errors)
            tab = kern.table_chunk(tan and has_eps)
            t = None if t_out is None else t_out[i]
            have = t is not None and t.size > 0
            if have:
                kk = np.clip(np.floor((t - arc.t_start) / h), 0, n - 1).astype(int)
                tau = t - (arc.t_start + kk * h)
            arc_out, arc_err, nY, nS = [], [], [], []
            for c in range(math.ceil(n / K_CHUNK)):
                nvalid = min(K_CHUNK, n - c * K_CHUNK)
                hh, nv = np.float64(h), np.int32(nvalid)
                rows = tab(eph, np.float64(arc.t_start + c * K_CHUNK * h), hh)
                if tan:
                    pos, rot, dpos, drot = rows if has_eps else (rows + rows)
                    y, S, ys, Ss = adv(y, S, srp_a, dsrp_a, hh, pos, rot, dpos, drot, deps, nv)
                else:
                    res = adv(y, srp_a, hh, rows[0], rows[1], nv)
                    y, ys = res[0], res[1]
                    if errors: arc_err.append(np.asarray(res[2])[:nvalid])
                if keep:
                    nY.append(np.asarray(ys)[:nvalid])
                    if tan: nS.append(np.asarray(Ss)[:nvalid])
                if have:
                    sel = np.where((kk >= c * K_CHUNK) & (kk < c * K_CHUNK + nvalid))[0]
                    for lo in range(0, sel.size, M_OUT):                                 # a fixed width: one compiled shape for any number of outputs
                        part = sel[lo:lo + M_OUT]
                        pad = np.concatenate([part, np.full(M_OUT - part.size, part[-1])])
                        j = kk[pad] - c * K_CHUNK
                        taup = tau[pad]
                        times = (arc.t_start + kk[pad] * h)[:, None] + taup[:, None] * SF[None, :]
                        args = (eph, ys) + ((Ss,) if tan else ()) + (j, taup, times, srp_a, t[pad])
                        if tan:
                            yo, So = kern.partial_shared(self._out_frame(arc), True, has_eps)(*args, dsrp_a, deps)
                            arc_out.append((part, np.asarray(yo)[:, :part.size], np.asarray(So)[:, :part.size]))
                        else:
                            arc_out.append((part, np.asarray(kern.partial_shared(self._out_frame(arc), False)(*args))[:, :part.size]))
            if have:
                order = np.argsort(np.concatenate([a[0] for a in arc_out]))
                outs.append(tuple(np.concatenate([a[q] for a in arc_out], axis=1)[:, order] for q in range(1, len(arc_out[0]))) if tan
                            else np.concatenate([a[1] for a in arc_out], axis=1)[:, order])
            if errors:
                errs.append(np.concatenate(arc_err, axis=0).transpose(1, 0, 2))
            if keep:
                Y = np.concatenate([np.concatenate(nY, axis=0), np.asarray(y)[None]], axis=0).transpose(1, 0, 2)
                nodes[i] = (jax.device_put(Y), jax.device_put(np.concatenate([np.concatenate(nS, axis=0), np.asarray(S)[None]], axis=0).transpose(1, 0, 2, 3)) if tan else None)
        return outs, errs, nodes

    def _batched(self, x0, srp, dvs, t_out, chunk, errors=False, idx=None):
        N = x0.shape[0]
        step = N if chunk is None or chunk >= N else chunk
        if step < 1:
            raise ValueError("chunk must be a positive number of samples")
        pieces = []
        for a in range(0, N, step):
            sl = np.minimum(np.arange(a, a + step), N - 1)
            outs, errs, _ = self._walk(x0[sl], srp[sl], tuple(d[sl] for d in dvs), t_out, errors, idx)
            keep = min(step, N - a)
            if errors:
                pieces.append([e[:keep] for e in errs])
            elif idx is None:
                pieces.append(np.concatenate(outs, axis=1)[:keep])
            else:
                pieces.append((np.concatenate([o[0] for o in outs], axis=1)[:keep], np.concatenate([o[1] for o in outs], axis=1)[:keep]))
        if errors:
            return [np.concatenate([p[i] for p in pieces], axis=0) for i in range(len(self.arcs))]
        if idx is None:
            return jnp.asarray(np.concatenate(pieces, axis=0))
        return jnp.asarray(np.concatenate([p[0] for p in pieces], axis=0)), jnp.asarray(np.concatenate([p[1] for p in pieces], axis=0))

    # ------------------------------------------------------------------------------------------------------------------ API
    def __call__(self, x0, srp_coeff=0.0, dv=(), t_out=None, chunk=None):
        single, x0, srp, dvs, touts, inv = self._prepare(x0, srp_coeff, dv, t_out)
        out = self._batched(x0, srp, dvs, tuple(np.asarray(t) for t in touts), chunk)[:, inv]
        return out[0] if single else out

    def sensitivities(self, x0, srp_coeff=0.0, dv=(), t_out=None, chunk=None, columns=None):
        idx = self._columns(columns)
        single, x0, srp, dvs, touts, inv = self._prepare(x0, srp_coeff, dv, t_out)
        out, jac = self._batched(x0, srp, dvs, tuple(np.asarray(t) for t in touts), chunk, idx=idx)
        out, jac = out[:, inv], jac[:, inv]
        return (out[0], jac[0]) if single else (out, jac)

    def step_errors(self, x0, srp_coeff=0.0, dv=(), chunk=None):
        single, x0, srp, dvs, touts, inv = self._prepare(x0, srp_coeff, dv, self.arcs[0].t_start)
        return self._batched(x0, srp, dvs, None, chunk, errors=True)

    def refined(self, factor: int = 2):
        if factor == 2 and self._refined is not None:
            return self._refined
        arcs = [replace(a, step=h / factor) for a, h in zip(self.arcs, self.h)]
        r = type(self)(arcs, self.eph, self.output_frame, self.stage_unroll)
        if factor == 2:
            self._refined = r
        return r

    # ------------------------------------------------------------------------------------------------------------------ events (hooks of EventMixin.events)
    def _ev_nodes(self, X, srp, dvs, amax):
        return self._walk(X, srp, dvs, None, keep=True, stop=amax + 1)[2]

    def _ev_eval(self, nodes, srp, t, ids, tan=None):
        """State (N, 6) [and with `tan` = (S nodes dict, dsrp (P,)): tangent (N, 6, P)] at the per-sample epochs `t` (numpy (N,)), each inside one of the arcs `ids`."""
        N = t.shape[0]
        out = np.zeros((N, 6)); tout = None if tan is None else np.zeros((N, 6, tan[1].shape[0]))
        for i in ids:
            arc, h, n = self.arcs[i], self.h[i], self.n_steps[i]
            last = i == len(self.arcs) - 1
            mask = (t >= arc.t_start) & ((t <= arc.t_end) if last else (t < arc.t_end))
            kk = np.clip(np.floor((t - arc.t_start) / h), 0, n - 1).astype(int)
            tau = t - (arc.t_start + kk * h)
            times = (arc.t_start + kk * h)[:, None] + tau[:, None] * SF[None, :]
            args = (self.eph, nodes[i][0]) + (() if tan is None else (nodes[i][1],)) + (kk, tau, times, srp * arc.srp_scale, t)
            if tan is None:
                yo = self.kern[i].partial_each(self._out_frame(arc), False)(*args)
            else:
                yo, to = self.kern[i].partial_each(self._out_frame(arc), True)(*args, tan[1])
                tout = np.where(mask[:, None, None], np.asarray(to), tout)
            out = np.where(mask[:, None], np.asarray(yo), out)
        return out if tan is None else (out, tout)

    def _ev_jac(self, idx, X, srp, dvs, te, ids, amax):
        if (7 + 4 * (len(self.arcs) - 1)) in idx:
            raise ValueError("events: the derivative with respect to the epoch is not supported")
        nodes = self._walk(X, srp, dvs, None, idx=idx, keep=True, stop=amax + 1)[2]
        _, dsrp, _ = self._seeds(idx, X.shape[0])
        return self._ev_eval(nodes, srp, np.asarray(te), ids, tan=(None, dsrp))[1]
