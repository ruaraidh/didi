"""Staged optimisation of a transfer to a bounded Sun-Earth L2 orbit (orbprop).

Scenarios (one code path):
  B  "gto":    a GTO (perigee 6678 km, apogee 42164 km) is delivered by the launcher; the spacecraft burns shortly after perigee (TAU_B).
  A  "launch": the launcher delivers a near-escape orbit with a virtual perigee (C3 up to C3_MAX); the spacecraft makes a correction/boost TAU_A after perigee.
Free parameters of a solution: epoch of the perigee t_p, perigee direction phi (angle from the Sun direction, in the ecliptic), the burn vector dv (ICRF), (A: C3).
Stage 1 (linear, sensitivities): for each epoch minimise |dv| subject to  xi = eta = 0 and unstable-mode amplitude u = 0 at the gate time T_g after the burn
  (xi, eta: position relative to L2 in the Sun-Earth rotating frame; u: the projection on the unstable eigenmode of the linearised motion about L2).
Stage 2 (Monte Carlo, full model): ensembles around the stage-1 optimum, shrinking boxes; objective = smallest |dv| that stays within RHO_MAX of L2 for one L2 orbit (T_STAB).
Units: km, s, km/s; time = TDB seconds past J2000 (UTC treated as TDB); states Earth-centred, ICRF.
"""
import time, datetime as dt
import numpy as np
from scipy.optimize import brentq, minimize

import orbprop
from orbprop import DATA_DIR
from orbprop.ephemeris import Ephemeris, body_gm
from orbprop.forces import ForceModel
from orbprop.gravity import load_shadr
from orbprop.integrate import Arc, Propagator

orbprop.enable_cache()
eph = Ephemeris.load()
MU = body_gm("earth")
AU = 149597870.7
J2000 = dt.datetime(2000, 1, 1, 12)
to_s = lambda d: (d - J2000).total_seconds()
to_dt = lambda s: J2000 + dt.timedelta(seconds=float(s))
SRP = 0.013                                           # Cr A / m [m2/kg]

# ------------------------------------------------------------------------------------------------ scenario definitions (launcher limits are invented placeholders)
RP = 6678.0                                           # perigee radius [km] (300 km altitude)
SCENARIOS = {
    "B": dict(name="GTO + perigee burn", C3=-2 * MU / (RP + 42164.0), C3_range=None, tau=120.0),                   # burn 2 min after perigee
    "A": dict(name="launcher near-escape + correction", C3=-0.6, C3_range=(-1.5, -0.6), tau=1.0 * 86400.0),       # correction 1 day after perigee
}
RHO_MAX = 1.5e6                                       # km: "bounded" = stays within this distance of L2 (a ballistic arrival gives a large Lissajous, ~1e6 km) ... 
T_STAB = 190 * 86400.0                                # ... for one L2 orbit (about 6 months) after the gate time

# ------------------------------------------------------------------------------------------------ Sun-Earth L2: position and the unstable mode
GM_SUN, GM_EMB = body_gm("sun"), body_gm("emb")
M2 = GM_EMB / (GM_SUN + GM_EMB)
X_L2 = brentq(lambda x: (1 - M2) / (x + M2) ** 2 + M2 / (x - 1 + M2) ** 2 - (x + M2), 1 - M2 + 1e-4, 1.1)
GAMMA = X_L2 - (1 - M2)                               # Earth-L2 distance in units of the Sun-Earth distance
R_L2 = GAMMA * AU
CC = M2 / GAMMA ** 3 + (1 - M2) / (1 + GAMMA) ** 3
A0 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1 + 2 * CC, 0, 0, 2], [0, 1 - CC, -2, 0.]])       # in-plane linearised motion, unit length / unit time (n = 1)
_w, _V = np.linalg.eig(A0.T)
_i = int(np.argmax(_w.real))
LAMBDA_U = float(_w[_i].real)                         # unstable growth rate in units of n
W_U = np.real(_V[:, _i] / _V[:, _i][np.argmax(np.abs(_V[:, _i]))])      # left eigenvector of the unstable mode


def frame(t):
    """M (3,3): rows = x (away from the Sun), y, z (orbit normal) of the Sun-Earth frame; n: angular rate [rad/s]; L: Sun-Earth distance [km]."""
    rs = np.asarray(eph.position("earth", t) - eph.position("sun", t)); vs = np.asarray(eph.velocity("earth", t) - eph.velocity("sun", t))
    L = np.linalg.norm(rs); x = rs / L; z = np.cross(rs, vs); n = np.linalg.norm(z) / L ** 2; z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z]), n, L


def l2_measures(t):
    """Returns (g (3,6), g0 (3,)): constraint functions xi, eta, u (km) = g @ state_rel_earth_ICRF + g0 at time t, and the lengths used."""
    M, n, L = frame(t)
    S = np.zeros((4, 6))
    S[0, :3] = M[0]; S[1, :3] = M[1]
    S[2, 3:] = M[0]; S[2, :3] = n * M[1]                 # xi' = (M v)_x + n p_y
    S[3, 3:] = M[1]; S[3, :3] = -n * M[0]                # eta' = (M v)_y - n p_x
    off = np.array([GAMMA * L, 0, 0, 0])
    sc = np.array([1, 1, 1 / n, 1 / n])                  # velocities -> length units (km)
    Sn = (S * sc[:, None]) ; offn = off * sc
    u_row = W_U @ Sn; u0 = -W_U @ offn                   # u in km
    g = np.vstack([S[0], S[1], u_row]); g0 = np.array([-off[0], 0.0, u0])
    return g, g0


def rotating_rel_l2(t_grid, pos):
    """pos (..., T, 3) Earth-centred ICRF -> rotating-frame position relative to L2 (..., T, 3)."""
    Ms = []; offs = []
    for t in t_grid:
        M, n, L = frame(t); Ms.append(M); offs.append(GAMMA * L)
    Ms = np.array(Ms); offs = np.array(offs)
    p = np.einsum("tij,...tj->...ti", Ms, pos); p[..., 0] -= offs
    return p


# ------------------------------------------------------------------------------------------------ propagation setup
earth8 = load_shadr(DATA_DIR / "gravity" / "earth_n80.tab", degree=8, name="earth")
NEAR = ForceModel("earth", ("sun", "moon"), earth8, srp=True, occulters=("earth", "moon"))
FAR = ForceModel("earth", ("sun", "moon"), None, srp=True, occulters=("earth", "moon"))
EDGES = np.array([0, 0.05, 0.2, 0.5, 1, 2, 4, 8, 12, 15, 18, 25, 35, 50, 70, 100, 140, 190, 250, 300]) * 86400.0     # arcs after the burn


def radius_after_burn(seconds):
    return min(1.2e6, max(RP, (4.5 * MU * seconds ** 2) ** (1 / 3)))


def make_prop(t_p, tau, step_factor=0.05):
    """Arc 0: perigee -> burn (tau), then arcs after the burn. The burn is the impulse at the boundary of arc 0 and 1 (dv1)."""
    t_b = t_p + tau
    if tau <= 3600.0 * 2:
        arc0 = [Arc(NEAR, t_p, t_b, nominal_radius_km=RP, step_factor=step_factor)]
    else:                                            # correction later on the outbound leg: several arcs with steps for the radius at their start
        cuts = np.unique(np.concatenate([[0.0, 3600.0 * 2], np.geomspace(3600.0 * 2, tau, 4)])); cuts[-1] = tau
        arc0 = [Arc(NEAR if b <= 0.5 * 86400 else FAR, t_p + a, t_p + b, nominal_radius_km=radius_after_burn(max(a, 3600.0)) if a > 0 else RP, step_factor=step_factor)
                for a, b in zip(cuts[:-1], cuts[1:])]
    arcs = list(arc0)
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        arcs.append(Arc(NEAR if b <= 0.5 * 86400 else FAR, t_b + a, t_b + b, nominal_radius_km=radius_after_burn(a + tau) if (a > 0 or tau > 7200.0) else RP,
                        step_factor=step_factor))
    prop = Propagator(arcs, eph, output_frame="earth")
    return prop, len(arc0)                          # the burn is the impulse number len(arc0)  (1-based boundary index)


def perigee_state(t_p, phi, C3=None, scen="B"):
    """State at perigee: perigee direction at angle phi (rad) from the Sun direction in the ecliptic plane, prograde velocity of the orbit with energy C3."""
    C3 = SCENARIOS[scen]["C3"] if C3 is None else C3
    M, n, L = frame(t_p); s_hat = -M[0]                # direction to the Sun
    nh = M[2]
    p_hat = np.cos(phi) * s_hat + np.sin(phi) * np.cross(nh, s_hat); q_hat = np.cross(nh, p_hat)
    vp = np.sqrt(C3 + 2 * MU / RP)
    return np.concatenate([RP * p_hat, vp * q_hat]), (p_hat, q_hat, vp)


def dstate_dphi_dC3(p_hat, q_hat, vp):
    d_phi = np.concatenate([RP * q_hat, -vp * p_hat])
    d_C3 = np.concatenate([np.zeros(3), q_hat / (2 * vp)])
    return d_phi, d_C3


def impulses(prop, n_before, dv):
    """List of impulses for all boundaries: dv at boundary number n_before (1-based), zero elsewhere. dv: (3,) or (N,3)."""
    nb = len(prop.arcs) - 1
    dv = np.asarray(dv)
    z = np.zeros_like(dv)
    return [dv if k == n_before else z for k in range(1, nb + 1)]


def guess_dv(x_p, t_p, tau, prop, n_b):
    """Prograde first guess: speed at the burn from a two-body ellipse with apogee at the L2 distance (state at the burn from a short propagation)."""
    xb = np.asarray(prop(x_p, SRP, impulses(prop, n_b, np.zeros(3)), t_out=[t_p + tau]))[0]
    r = np.linalg.norm(xb[:3]); v = np.linalg.norm(xb[3:])
    v_need = np.sqrt(2 * MU * R_L2 / (r * (r + R_L2)))
    return xb, (v_need - v) * xb[3:] / v


# ------------------------------------------------------------------------------------------------ stage 1: min |dv| at a given epoch
def solve_epoch(scen, t_p, T_g=45 * 86400.0, phi0=None, dv0=None, iters=60, verbose=False):
    """Minimise |dv| (m/s) subject to xi = eta = u = 0 at the gate time t_p + tau + T_g (T_g is also a variable, starting from the given value).
    Variables z: dv (3, m/s), phi (deg), T_g (days), [C3 for scenarios with a C3 range]. The gate time is a variable because a ballistic outbound leg is a one-parameter family:
    only at the right time do the position and the unstable amplitude vanish together.
    Returns dict(ok, dv (km/s), phi, C3, T_g, res (km), dvnorm (m/s), nit)."""
    from scipy.optimize import least_squares
    sc = SCENARIOS[scen]; tau = sc["tau"]
    prop, nb = make_prop(t_p, tau)
    freeC3 = sc["C3_range"] is not None
    M, n, L = frame(t_p)
    if phi0 is None: phi0 = n * (T_g + tau)
    C30 = sc["C3"] if sc["C3_range"] is None else sc["C3_range"][1]
    x_p, (p_hat, q_hat, vp) = perigee_state(t_p, phi0, C30, scen)
    if dv0 is None: dv0 = guess_dv(x_p, t_p, tau, prop, nb)[1]
    z0 = np.concatenate([dv0 * 1e3, [np.degrees(phi0), T_g / 86400.0], [C30] if freeC3 else []])
    H = 0.25 * 86400.0
    cache = {}
    def eval_(z):
        key = tuple(z)
        if key in cache: return cache[key]
        phi = np.radians(z[3]); t_g = t_p + tau + z[4] * 86400.0; C3 = z[5] if freeC3 else C30
        x_p, (p_hat, q_hat, vp) = perigee_state(t_p, phi, C3, scen)
        dv = z[:3] * 1e-3
        ts = np.array([t_g - H, t_g, t_g + H])
        s, J = prop.sensitivities(x_p, SRP, impulses(prop, nb, dv), t_out=ts, columns=("state", f"dv{nb}"))
        s = np.asarray(s); J = np.asarray(J)                              # (3, 6), (3, 6, 9)
        rs = []; gs = []
        for k, t in enumerate(ts):
            g, g0 = l2_measures(t); gs.append(g); rs.append(g @ s[k] + g0)
        res = rs[1]; dres_dT = (rs[2] - rs[0]) / (2 * H) * 86400.0           # km per day
        d_phi, d_C3 = dstate_dphi_dC3(p_hat, q_hat, vp)
        Jc = J[1]; g = gs[1]
        cols = [g @ Jc[:, 6:9] * 1e-3, (g @ (Jc[:, :6] @ d_phi) * np.radians(1.0))[:, None], dres_dT[:, None]] + ([(g @ (Jc[:, :6] @ d_C3))[:, None]] if freeC3 else [])
        Jr = np.hstack([cols[0], cols[1], cols[2]] + cols[3:])
        out = (res / 1e4, Jr / 1e4, s[1], t_g)
        cache[key] = out; return out
    xs = np.array([0.05, 0.05, 0.05, 0.5, 0.2] + ([0.05] if freeC3 else []))
    lo = np.array([-np.inf] * 3 + [-180.0, 5.0] + ([sc["C3_range"][0]] if freeC3 else [])); hi = np.array([np.inf] * 3 + [180.0, 200.0] + ([sc["C3_range"][1]] if freeC3 else []))
    ls = least_squares(lambda z: eval_(z)[0], z0, jac=lambda z: eval_(z)[1], bounds=(lo, hi), x_scale=xs, method="trf", max_nfev=80, xtol=1e-12, ftol=1e-12, gtol=1e-12)
    if verbose: print("   feasibility: nfev", ls.nfev, "res km", np.round(eval_(ls.x)[0] * 1e4, 1), "z", np.round(ls.x, 3))
    cons = dict(type="eq", fun=lambda z: eval_(z)[0], jac=lambda z: eval_(z)[1])
    wid = [250.0, 250.0, 250.0, 40.0, 10.0] + ([0.3] if freeC3 else [])
    box = [(max(z - w, l), min(z + w, h)) for z, w, l, h in zip(ls.x, wid, lo, hi)]
    fobj = lambda z: float(z[:3] @ z[:3]) / 1e4
    gobj = lambda z: np.concatenate([2 * z[:3] / 1e4, np.zeros(len(z) - 3)])
    r = minimize(fobj, ls.x, jac=gobj, constraints=[cons], bounds=box, method="SLSQP", options=dict(maxiter=iters, ftol=1e-10))
    zf = r.x if (np.isfinite(r.fun) and np.max(np.abs(eval_(r.x)[0])) <= np.max(np.abs(eval_(ls.x)[0])) * 1.5 + 1e-3) else ls.x
    res = eval_(zf)[0] * 1e4; s = eval_(zf)[2]
    ok = bool(np.max(np.abs(res)) < 50.0)
    return dict(ok=ok, dv=zf[:3] * 1e-3, phi=float(np.radians(zf[3])), T_g=float(zf[4]), C3=float(zf[5]) if freeC3 else C30, res=res, dvnorm=float(np.linalg.norm(zf[:3])),
                nit=int(ls.nfev), t_p=t_p, state_g=s)


def rot_about(v, axis, ang):
    axis = axis / np.linalg.norm(axis)
    return v * np.cos(ang) + np.cross(axis, v) * np.sin(ang) + axis * (axis @ v) * (1 - np.cos(ang))


def scan(scen, t_first, n_days, step_days, tau=None, verbose=True):
    """Stage 1: min |dv| for each perigee epoch t_first + k step (warm-started from the previous epoch). Returns a list of result dicts."""
    if tau is not None: SCENARIOS[scen]["tau"] = tau
    out = []; prev = None
    for k in range(int(round(n_days / step_days)) + 1):
        t_p = t_first + k * step_days * 86400.0
        t0 = time.time()
        if prev is not None and prev["ok"]:
            M, n, L = frame(t_p)
            dv0 = rot_about(prev["dv"], M[2], n * step_days * 86400.0)
            r = solve_epoch(scen, t_p, prev["T_g"] * 86400.0, phi0=prev["phi"], dv0=dv0)
        else:
            r = solve_epoch(scen, t_p)
        out.append(r); prev = r
        if verbose: print(f"{scen} {to_dt(t_p):%Y-%m-%d %H:%M} ok {r['ok']} |dv| {r['dvnorm']:8.2f} m/s  phi {np.degrees(r['phi']):6.2f}  T_g {r['T_g']:6.2f} d  C3 {r['C3']:6.3f}  ({time.time()-t0:.1f} s)", flush=True)
    return out


# ------------------------------------------------------------------------------------------------ stage 2: full-model ensembles
class Ensemble:
    """Ensemble evaluator for one scenario and epoch: z samples (N, 4[+1]) = dv (m/s x3), phi (deg), [C3] -> exit time from the L2 region."""
    def __init__(self, scen, t_p, T_end_days=265.0, dt_days=1.0, t_start_days=20.0):
        self.scen, self.t_p = scen, t_p; sc = SCENARIOS[scen]; self.tau = sc["tau"]; self.freeC3 = sc["C3_range"] is not None
        self.prop, self.nb = make_prop(t_p, self.tau)
        self.t_burn = t_p + self.tau
        self.t_grid = self.t_burn + np.arange(t_start_days, T_end_days + 1e-9, dt_days) * 86400.0
        Ms, offs = [], []
        for t in self.t_grid:
            M, n, L = frame(t); Ms.append(M); offs.append(GAMMA * L)
        self.Ms = np.array(Ms); self.offs = np.array(offs)

    def run(self, Z, srp=SRP, chunk=300):
        """Z (N, d): returns pos (N, T, 3) Earth-centred ICRF."""
        Z = np.atleast_2d(Z); N = len(Z)
        C3 = Z[:, 4] if self.freeC3 else np.full(N, SCENARIOS[self.scen]["C3"])
        X = np.array([perigee_state(self.t_p, np.radians(z[3]), c, self.scen)[0] for z, c in zip(Z, C3)])
        out = np.asarray(self.prop(X, srp, impulses(self.prop, self.nb, Z[:, :3] * 1e-3), t_out=self.t_grid, chunk=chunk))
        return out[:, :, :3]

    def rho(self, pos):
        p = np.einsum("tij,ntj->nti", self.Ms, pos); p[..., 0] -= self.offs[None, :]
        return np.linalg.norm(p, axis=2), p

    def exit_time(self, pos, T_g):
        """Days after the gate time T_g (days after the burn) until rho > RHO_MAX or the spacecraft is within 3e5 km of the Earth; capped at the end of the grid."""
        rho, _ = self.rho(pos)
        t_rel = (self.t_grid - self.t_burn) / 86400.0
        late = t_rel >= (T_g - 5.0)                                  # only the part around and after the gate counts
        bad = (rho > RHO_MAX) | (np.linalg.norm(pos, axis=2) < 3e5)
        bad &= late[None, :]
        first = np.where(bad.any(axis=1), bad.argmax(axis=1), len(self.t_grid))
        t_exit = np.where(first < len(self.t_grid), t_rel[np.minimum(first, len(self.t_grid) - 1)], t_rel[-1] + 1.0)
        return t_exit - T_g, rho


class Tube:
    """Rotating-frame position relative to L2 at daily epochs from the gate to the end of one L2 orbit, with sensitivities to z = (dv m/s x3, phi deg, [C3])."""
    def __init__(self, scen, t_p, T_g, horizon_days=190.0, dt_days=2.0):
        self.scen = scen; self.t_p = t_p; sc = SCENARIOS[scen]; self.tau = sc["tau"]; self.freeC3 = sc["C3_range"] is not None
        self.prop, self.nb = make_prop(t_p, self.tau); self.t_b = t_p + self.tau
        self.ts = self.t_b + np.arange(max(25.0, T_g - 5.0), T_g + horizon_days + 1e-9, dt_days) * 86400.0
        Ms, offs = [], []
        for t in self.ts:
            M, n, L = frame(t); Ms.append(M); offs.append(GAMMA * L)
        self.Ms = np.array(Ms); self.offs = np.array(offs); self.cache = {}
        self.lo = np.array([-np.inf] * 3 + [-180.0] + ([sc["C3_range"][0]] if self.freeC3 else []))
        self.hi = np.array([np.inf] * 3 + [180.0] + ([sc["C3_range"][1]] if self.freeC3 else []))
        self.xs = np.array([0.01, 0.01, 0.01, 0.1] + ([0.02] if self.freeC3 else []))

    def eval(self, z):
        key = tuple(z)
        if key in self.cache: return self.cache[key]
        sc = SCENARIOS[self.scen]; phi = np.radians(z[3]); C3 = z[4] if self.freeC3 else sc["C3"]
        x_p, (ph, qh, vp) = perigee_state(self.t_p, phi, C3, self.scen)
        s, J = self.prop.sensitivities(x_p, SRP, impulses(self.prop, self.nb, z[:3] * 1e-3), t_out=self.ts, columns=("state", f"dv{self.nb}"))
        s = np.asarray(s); J = np.asarray(J)
        p = np.einsum("tij,tj->ti", self.Ms, s[:, :3]); p[:, 0] -= self.offs
        d_phi, d_C3 = dstate_dphi_dC3(ph, qh, vp)
        dp = [np.einsum("tij,tjk->tik", self.Ms, J[:, :3, 6:9] * 1e-3), np.einsum("tij,tj->ti", self.Ms, J[:, :3, :6] @ d_phi * np.radians(1.0))[:, :, None]]
        if self.freeC3: dp.append(np.einsum("tij,tj->ti", self.Ms, J[:, :3, :6] @ d_C3)[:, :, None])
        out = (p, np.concatenate(dp, axis=2)); self.cache[key] = out; return out

    def refine_ls(self, z0, max_nfev=40, verbose=False):
        """Least squares on the positions relative to L2 over the horizon (the growing unstable mode dominates, so this nulls it)."""
        from scipy.optimize import least_squares
        f = lambda z: self.eval(z)[0].reshape(-1) / 1e5
        j = lambda z: self.eval(z)[1].reshape(-1, len(z)) / 1e5
        r = least_squares(f, z0, jac=j, bounds=(self.lo, self.hi), x_scale=self.xs, method="trf", max_nfev=max_nfev, xtol=1e-14, ftol=1e-12, gtol=1e-12)
        if verbose: print(f"   LS: nfev {r.nfev}, rms position rel. L2 {np.sqrt(np.mean(r.fun ** 2)) * 1e5:,.0f} km  max {np.abs(r.fun).max() * 1e5:,.0f} km")
        return r.x

    def min_dv(self, z0, rho_lim=8.0e5, box=None, maxiter=60, verbose=False):
        """Smallest |dv| such that the whole horizon stays within rho_lim of L2 (inequalities at the horizon epochs); SLSQP with the sensitivities."""
        con = dict(type="ineq", fun=lambda z: (rho_lim ** 2 - np.sum(self.eval(z)[0] ** 2, axis=1)) / 1e10,
                   jac=lambda z: -2 * np.einsum("ti,tik->tk", self.eval(z)[0], self.eval(z)[1]) / 1e10)
        w = box if box is not None else [3.0, 3.0, 3.0, 5.0] + ([0.2] if self.freeC3 else [])
        bnds = [(max(a - b, l), min(a + b, h)) for a, b, l, h in zip(z0, w, self.lo, self.hi)]
        r = minimize(lambda z: float(z[:3] @ z[:3]) / 1e4, z0, jac=lambda z: np.concatenate([2 * z[:3] / 1e4, np.zeros(len(z) - 3)]), constraints=[con], bounds=bnds,
                     method="SLSQP", options=dict(maxiter=maxiter, ftol=1e-12))
        rho = np.linalg.norm(self.eval(r.x)[0], axis=1)
        if verbose: print(f"   min-dv: |dv| {np.linalg.norm(r.x[:3]):.3f} m/s, max rho {rho.max()/1e3:,.0f}e3 km (limit {rho_lim/1e3:,.0f}e3), nit {r.nit}")
        return r.x, float(rho.max())


def mc_polish(scen, t_p, z_c, T_g, rounds=4, n=500, rho_tol=1.0e5, seed=1, verbose=True):
    """Monte Carlo fine tuning in the full model. Samples z around z_c along the directions the trajectory is least sensitive to (the SVD of the position
    sensitivities over the horizon: a direction with singular value s [km per unit] is moved by about rho_tol / s, capped), propagates the whole ensemble together,
    and keeps the sample with the smallest |dv| that stays within RHO_MAX of L2 for one L2 orbit after the gate. The sampling box shrinks (x0.5) every round that finds no improvement."""
    T = Tube(scen, t_p, T_g); E = Ensemble(scen, t_p); rng = np.random.default_rng(seed)
    best = z_c.copy(); pos = E.run(best[None]); ex, rho = E.exit_time(pos, T_g)
    f_best = np.linalg.norm(best[:3]) if ex[0] >= T_STAB / 86400.0 else np.inf
    history = [(0, f_best, float(ex[0]), float(rho.max()))]; shrink = 1.0
    for rd in range(1, rounds + 1):
        Jp = T.eval(best)[1].reshape(-1, len(best))
        U, sv, Vt = np.linalg.svd(Jp / 1e5 * np.array([1.0] * len(best)) , full_matrices=False)
        sv = sv * 1e5                                                   # km per unit of z (z scaled: m/s, deg)
        amp = np.minimum(rho_tol / sv, np.array([5.0, 5.0, 5.0, 5.0, 0.3][:len(best)]) * 1.0) * shrink
        Z = best + (rng.standard_normal((n, len(best))) * amp) @ Vt
        Z[0] = best
        lo = np.array(T.lo); hi = np.array(T.hi); Z = np.clip(Z, lo, hi)
        pos = E.run(Z); ex, rho = E.exit_time(pos, T_g)
        ok = (ex >= T_STAB / 86400.0) & (rho[:, E.t_grid >= E.t_burn + (T_g - 5) * 86400].max(axis=1) <= RHO_MAX)
        dvn = np.linalg.norm(Z[:, :3], axis=1)
        if ok.any():
            i = int(np.argmin(np.where(ok, dvn, np.inf)))
            if dvn[i] < f_best - 1e-9: best, f_best = Z[i].copy(), float(dvn[i])
            else: shrink *= 0.5
        else:
            shrink *= 0.5
        if verbose: print(f"   MC round {rd}: {int(ok.sum())}/{n} stay bounded one L2 orbit; best |dv| {f_best:.4f} m/s (box x{shrink:.3g})", flush=True)
        history.append((rd, f_best, int(ok.sum()), shrink))
    return best, f_best, history


def tcm_sizing(scen, t_p, z, T_g, n=300, tcm_day=12.0, sig_mag=0.002, sig_point=np.radians(0.2), sig_r=1.0, sig_v=1e-6, sig_srp=0.10, seed=7):
    """Dispersed ensemble (burn magnitude/pointing, initial state, SRP coefficient) and the size of the correction manoeuvre at tcm_day after the burn that returns each
    sample to the nominal path over the horizon (least-squares, from the sensitivities of the nominal): returns |dv_tcm| per sample (m/s) and the exit times without a correction."""
    E = Ensemble(scen, t_p); rng = np.random.default_rng(seed)
    sc = SCENARIOS[scen]; C3 = z[4] if sc["C3_range"] is not None else sc["C3"]
    x_p, _ = perigee_state(t_p, np.radians(z[3]), C3, scen)
    dv = z[:3] * 1e-3; v_hat = dv / np.linalg.norm(dv)
    e1 = np.cross(v_hat, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(v_hat, e1)
    nn = np.linalg.norm(dv)
    dvs = nn * ((1 + sig_mag * rng.standard_normal(n))[:, None] * v_hat + sig_point * rng.standard_normal(n)[:, None] * e1 + sig_point * rng.standard_normal(n)[:, None] * e2)
    X = x_p + rng.standard_normal((n, 6)) * np.array([sig_r] * 3 + [sig_v] * 3)
    srp = SRP * (1 + sig_srp * rng.standard_normal(n))
    nom = np.asarray(E.prop(x_p, SRP, impulses(E.prop, E.nb, dv), t_out=E.t_grid))
    pos = np.asarray(E.prop(X, srp, impulses(E.prop, E.nb, dvs), t_out=E.t_grid, chunk=250))[:, :, :3]
    ex, rho = E.exit_time(pos, T_g)
    # sensitivities of the nominal positions to a correction burn at the arc boundary nearest to tcm_day
    k_t = int(np.argmin([abs(a.t_start - (E.t_burn + tcm_day * 86400.0)) for a in E.prop.arcs[1:]])) + 1
    t_tcm = E.prop.arcs[k_t].t_start
    s, J = E.prop.sensitivities(x_p, SRP, impulses(E.prop, E.nb, dv), t_out=E.t_grid, columns=(f"dv{k_t}",))
    J = np.asarray(J)[:, :3, :]                                                    # (T, 3, 3) km per (km/s)
    late = E.t_grid > t_tcm + 3 * 86400.0
    A = np.einsum("tij,tik->tjk", np.einsum("tij,tjk->tik", E.Ms[late], J[late]), np.zeros((late.sum(), 3, 3))) if False else None
    Jm = np.einsum("tij,tjk->tik", E.Ms[late], J[late]).reshape(-1, 3)             # rotated, stacked
    dpos = (pos[:, late] - nom[None, late, :3]); dpm = np.einsum("tij,ntj->nti", E.Ms[late], dpos).reshape(n, -1)
    # restrict the fit to the first 40 days after the correction (the later part is dominated by the unstable growth that the correction removes)
    t_rel = (E.t_grid[late] - t_tcm) / 86400.0; sel = np.repeat(t_rel <= 40.0, 3)
    sol = np.linalg.lstsq(Jm[sel], -dpm[:, sel].T, rcond=None)[0]                  # (3, n) in km/s
    return np.linalg.norm(sol, axis=0) * 1e3, ex, float(t_tcm - E.t_burn) / 86400.0
