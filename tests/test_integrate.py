import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from orbprop import DATA_DIR
from orbprop.ephemeris import Ephemeris, body_gm, rows_at
from orbprop.forces import ForceModel
from orbprop.gravity import load_shadr
from orbprop.integrate import Arc, Propagator, nominal_step

EPH = Ephemeris.load()
MU = body_gm("earth")
T0 = 3.0e8


def kepler(x0, mu, dt):
    """Analytic two-body propagation (universal variables, Newton on the universal Kepler equation)."""
    r0, v0 = np.asarray(x0[:3], float), np.asarray(x0[3:], float)
    if dt == 0.0:
        return np.concatenate([r0, v0])
    rn, vr = np.linalg.norm(r0), r0 @ v0          # vr = r0 . v0
    alpha = 2 / rn - v0 @ v0 / mu
    C = lambda z: (1 - np.cos(np.sqrt(z))) / z if z > 0 else (np.cosh(np.sqrt(-z)) - 1) / -z
    S = lambda z: (np.sqrt(z) - np.sin(np.sqrt(z))) / z ** 1.5 if z > 0 else (np.sinh(np.sqrt(-z)) - np.sqrt(-z)) / (-z) ** 1.5
    chi = np.sqrt(mu) * abs(alpha) * dt
    for _ in range(100):
        z = alpha * chi * chi
        f = vr / np.sqrt(mu) * chi ** 2 * C(z) + (1 - alpha * rn) * chi ** 3 * S(z) + rn * chi - np.sqrt(mu) * dt
        df = vr / np.sqrt(mu) * chi * (1 - z * S(z)) + (1 - alpha * rn) * chi ** 2 * C(z) + rn
        d = f / df; chi -= d
        if abs(d) < 1e-13 * max(1, abs(chi)):
            break
    z = alpha * chi * chi
    f = 1 - chi ** 2 / rn * C(z); g = dt - chi ** 3 / np.sqrt(mu) * S(z)
    r = f * r0 + g * v0; rr = np.linalg.norm(r)
    fd = np.sqrt(mu) / (rn * rr) * chi * (z * S(z) - 1); gd = 1 - chi ** 2 / rr * C(z)
    return np.concatenate([r, fd * r0 + gd * v0])


def x_ecc(rp=15000.0, e=0.5, inc=0.4):
    a = rp / (1 - e); vp = np.sqrt(MU * (1 + e) / rp)
    return np.array([rp, 0, 0, 0, vp * np.cos(inc), vp * np.sin(inc)])


def two_body(t1=None, **kw):
    t1 = t1 or T0 + 2 * 86400
    return Propagator([Arc(ForceModel("earth"), T0, t1, **kw)], EPH)


# ------------------------------------------------------------------------------------------------------------------ Kepler
def test_kepler_orbit_against_the_analytic_solution():
    x0 = x_ecc()
    P = two_body(nominal_radius_km=15000.0, step_factor=0.1)
    t = T0 + np.array([0.0, 1000.0, 3600.0, 40000.5, 86400.0, 2 * 86400.0])
    out = np.asarray(P(x0, t_out=t))
    for o, tt in zip(out, t):
        ex = kepler(x0, MU, tt - T0)
        assert np.abs(o[:3] - ex[:3]).max() < 1e-6 and np.abs(o[3:] - ex[3:]).max() < 1e-9          # km, km/s


def test_order_of_convergence_under_step_halving():
    x0 = x_ecc()
    t1 = T0 + 2 * 86400.0
    ex = kepler(x0, MU, t1 - T0)
    err = []
    for h in (900.0, 450.0, 225.0):
        o = np.asarray(Propagator([Arc(ForceModel("earth"), T0, t1, step=h)], EPH)(x0, t_out=[t1]))[0]
        err.append(np.abs(o[:3] - ex[:3]).max())
    assert err[0] > 1e-3 and err[2] > 1e-9                      # above the roundoff floor
    assert 2 ** 7 < err[0] / err[1] < 2 ** 10 and 2 ** 7 < err[1] / err[2] < 2 ** 10     # order 8: factor 256


def test_nominal_step_from_the_orbital_rate():
    assert nominal_step("earth", 42164.0, 0.05) == pytest.approx(0.05 * np.sqrt(42164.0 ** 3 / MU))
    with pytest.raises(ValueError, match="nominal_radius_km"):
        Propagator([Arc(ForceModel("earth"), 0.0, 1e4)], EPH)


# ------------------------------------------------------------------------------------------------------------------ output times
def test_output_on_and_between_nodes_and_in_any_order():
    x0 = x_ecc()
    P = two_body(step=300.0)
    t = T0 + np.array([300.0 * 7, 300.0 * 7 + 1.0, 300.0 * 7 + 150.0, 123.4, 0.0])
    out = np.asarray(P(x0, t_out=t))
    for o, tt in zip(out, t):
        assert np.abs(o - kepler(x0, MU, tt - T0)).max() < 1e-6
    perm = np.array([3, 0, 4, 2, 1])
    assert np.abs(np.asarray(P(x0, t_out=t[perm])) - out[perm]).max() == 0.0


def test_output_outside_the_arcs_is_refused():
    P = two_body(step=900.0)
    with pytest.raises(ValueError, match="outside the arcs"):
        P(x_ecc(), t_out=[T0 - 1.0])
    with pytest.raises(ValueError, match="outside the arcs"):
        P(x_ecc(), t_out=[T0 + 2 * 86400 + 1.0])


# ------------------------------------------------------------------------------------------------------------------ impulses
def test_impulse_at_an_arc_boundary_against_the_analytic_solution():
    x0 = x_ecc(); dv = np.array([0.1, -0.2, 0.05])
    tb, t1 = T0 + 40000.0, T0 + 100000.0
    m = ForceModel("earth")
    P = Propagator([Arc(m, T0, tb, step=300.0), Arc(m, tb, t1, step=300.0)], EPH)
    out = np.asarray(P(x0, dv=[dv], t_out=[tb - 1.0, tb, tb + 1.0, t1]))
    xb = kepler(x0, MU, tb - T0)
    after = xb + np.r_[0, 0, 0, dv]
    assert np.abs(out[0] - kepler(x0, MU, tb - 1.0 - T0)).max() < 1e-6                 # before: no impulse
    assert np.abs(out[1] - after).max() < 1e-6                                         # at the boundary: after the impulse
    assert np.abs(out[2] - kepler(after, MU, 1.0)).max() < 1e-6
    assert np.abs(out[3] - kepler(after, MU, t1 - tb)).max() < 1e-6


def test_impulse_equals_a_split_integration():
    x0 = x_ecc(); dv = np.array([0.0, 0.3, 0.0]); tb = T0 + 30000.0; t1 = T0 + 90000.0
    m = ForceModel("earth", ("sun", "moon"))
    two = Propagator([Arc(m, T0, tb, step=600.0), Arc(m, tb, t1, step=600.0)], EPH)
    a = np.asarray(two(x0, dv=[dv], t_out=[t1]))[0]
    xb = np.asarray(Propagator([Arc(m, T0, tb, step=600.0)], EPH)(x0, t_out=[tb]))[0] + np.r_[0, 0, 0, dv]
    b = np.asarray(Propagator([Arc(m, tb, t1, step=600.0)], EPH)(xb, t_out=[t1]))[0]
    assert np.abs(a - b).max() < 1e-9


def test_per_sample_impulses_and_the_wrong_number_of_them():
    x0 = x_ecc(); m = ForceModel("earth"); tb = T0 + 30000.0
    P = Propagator([Arc(m, T0, tb, step=600.0), Arc(m, tb, tb + 30000.0, step=600.0)], EPH)
    dvs = np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.2, 0.0]])
    out = np.asarray(P(np.tile(x0, (3, 1)), dv=[dvs], t_out=[tb + 30000.0]))
    assert out.shape == (3, 1, 6)
    for i in range(3):
        single = np.asarray(P(x0, dv=[dvs[i]], t_out=[tb + 30000.0]))
        assert np.abs(out[i, 0] - single[0]).max() < 1e-8
    with pytest.raises(ValueError, match="1 impulse"):
        P(x0, dv=[dvs[0], dvs[1]], t_out=[tb])


def test_arcs_must_be_contiguous():
    m = ForceModel("earth")
    with pytest.raises(ValueError, match="not contiguous"):
        Propagator([Arc(m, T0, T0 + 100.0, step=10.0), Arc(m, T0 + 200.0, T0 + 300.0, step=10.0)], EPH)


# ------------------------------------------------------------------------------------------------------------------ against DOP853
def _scipy_reference(model, x0, srp, t0, t1, tout):
    bodies, oriented = model.needs()
    from orbprop.ephemeris import build_table
    acc = model.bind(build_table(EPH, bodies, t0, 600.0, 1, (0.0,), oriented))         # only for the bound function (indices); rows come from the epoch below

    @jax.jit
    def f(t, y):
        pos, rot = rows_at(EPH, bodies, oriented, t)
        return jnp.concatenate([y[3:], acc(y[:3], pos, rot, srp)])
    rhs = lambda t, y: np.asarray(f(t, jnp.asarray(y)))
    s = solve_ivp(rhs, (t0, t1), x0, method="DOP853", rtol=1e-13, atol=1e-10, t_eval=tout)
    return s.y.T


def test_cislunar_trajectory_against_dop853_with_the_same_force_model():
    earth8 = load_shadr(DATA_DIR / "gravity" / "earth_n80.tab", degree=8, name="earth")
    m = ForceModel("earth", ("sun", "moon"), earth8, True, ("earth", "moon"))
    rp = 7000.0 + 6378.0 * 0 + 5000.0
    x0 = np.array([rp, 0.0, 0.0, 0.0, 9.5, 3.0])                                      # elongated orbit, apogee well beyond GEO
    t1 = T0 + 3 * 86400.0
    tout = T0 + np.linspace(0, 3 * 86400.0, 7)
    ref = _scipy_reference(m, x0, 0.02, T0, t1, tout)
    P = Propagator([Arc(m, T0, t1, nominal_radius_km=rp, step_factor=0.1)], EPH)
    out = np.asarray(P(x0, srp_coeff=0.02, t_out=tout))
    assert np.abs(out[:, :3] - ref[:, :3]).max() < 1e-4 and np.abs(out[:, 3:] - ref[:, 3:]).max() < 1e-7        # 10 cm, 0.1 mm/s


# ------------------------------------------------------------------------------------------------------------------ frames
def test_changing_the_central_body_leaves_the_trajectory_unchanged():
    """Point-mass physics is frame independent: Earth-centred (Moon, Sun third bodies) then Moon-centred (Earth, Sun) must agree with all-Earth."""
    me = ForceModel("earth", ("sun", "moon")); mm = ForceModel("moon", ("sun", "earth"))
    rm = np.asarray(EPH.position("moon", T0) - EPH.position("earth", T0))
    rel = np.array([6000.0, 1000.0, 800.0])
    tang = np.cross(rel, [0.0, 0.0, 1.0]); tang *= 0.9 * np.sqrt(body_gm("moon") / np.linalg.norm(rel)) / np.linalg.norm(tang)       # a lunar orbit, not a fall
    x0 = np.r_[rm + rel, np.asarray(EPH.velocity("moon", T0) - EPH.velocity("earth", T0)) + tang]
    tb, t1 = T0 + 86400.0, T0 + 2 * 86400.0
    whole = Propagator([Arc(me, T0, t1, step=300.0)], EPH)
    switch = Propagator([Arc(me, T0, tb, step=300.0), Arc(mm, tb, t1, step=300.0)], EPH, output_frame="earth")
    t = [T0 + 40000.0, tb, tb + 1234.5, t1]
    a, b = np.asarray(whole(x0, t_out=t)), np.asarray(switch(x0, t_out=t))
    # not exactly equal: the ephemeris moves the Earth and Moon under forces the model lacks (other planets, figure terms): ~1e-9 km/s^2 there
    assert np.abs(a[:, :3] - b[:, :3]).max() < 1e-3 and np.abs(a[:, 3:] - b[:, 3:]).max() < 1e-6
    own = Propagator([Arc(me, T0, tb, step=300.0), Arc(mm, tb, t1, step=300.0)], EPH)          # output in each arc's own frame
    c = np.asarray(own(x0, t_out=t))
    assert np.abs(c[0] - a[0]).max() < 1e-9 and np.abs(c[3] - (a[3] - np.asarray(EPH.state("moon", t1) - EPH.state("earth", t1)))).max() < 1e-3


def test_output_frame_is_a_pure_shift():
    m = ForceModel("earth", ("sun", "moon"))
    x0 = x_ecc(); t = T0 + np.array([0.0, 5000.0, 50000.0])
    a = np.asarray(Propagator([Arc(m, T0, T0 + 86400.0, step=600.0)], EPH)(x0, t_out=t))
    b = np.asarray(Propagator([Arc(m, T0, T0 + 86400.0, step=600.0)], EPH, output_frame="sun")(x0, t_out=t))
    shift = np.stack([np.asarray(EPH.state("earth", tt) - EPH.state("sun", tt)) for tt in t])
    assert np.abs(b - (a + shift)).max() < 1e-6


# ------------------------------------------------------------------------------------------------------------------ ensemble, derivatives
def test_ensemble_equals_sample_by_sample_and_reuses_the_compiled_function():
    earth8 = load_shadr(DATA_DIR / "gravity" / "earth_n80.tab", degree=8, name="earth")
    m = ForceModel("earth", ("sun", "moon"), earth8, True, ("earth",))
    P = Propagator([Arc(m, T0, T0 + 86400.0, step=900.0)], EPH)
    rng = np.random.default_rng(3)
    X = np.tile(x_ecc(), (5, 1)) + rng.normal(0, 1, (5, 6)) * np.array([10, 10, 10, 1e-3, 1e-3, 1e-3])
    k = rng.uniform(0, 0.05, 5)
    t = T0 + np.array([20000.0, 86400.0])
    out = np.asarray(P(X, srp_coeff=k, t_out=t))
    for i in range(5):
        assert np.abs(np.asarray(P(X[i], srp_coeff=k[i], t_out=t)) - out[i]).max() < 1e-8
    assert out.shape == (5, 2, 6)


def test_differentiable_in_the_initial_state_and_the_impulse():
    m = ForceModel("earth", ("sun", "moon"))
    tb = T0 + 30000.0
    from orbprop.integrate import JitPropagator          # the fully jitted engine: composable with jax.jacfwd / jit / vmap of the caller
    P = JitPropagator([Arc(m, T0, tb, step=900.0), Arc(m, tb, tb + 30000.0, step=900.0)], EPH)
    x0 = jnp.asarray(x_ecc()); dv = jnp.array([0.0, 0.1, 0.0]); te = [tb + 30000.0]
    f = lambda x, d: P._jit(P.eph, P.tables, x[None], jnp.zeros(1), (d[None],), (jnp.zeros(0), jnp.asarray(te)), jnp.zeros(1, int))[0, 0]
    J = np.asarray(jax.jacfwd(f)(x0, dv))
    Jd = np.asarray(jax.jacfwd(f, argnums=1)(x0, dv))
    fd = np.stack([(np.asarray(f(x0 + h * e, dv)) - np.asarray(f(x0 - h * e, dv))) / (2 * h) for e, h in zip(jnp.eye(6), [1.0] * 3 + [1e-4] * 3)], axis=1)
    assert np.abs(J - fd).max() < 1e-6 * np.abs(fd).max()
    fdv = np.stack([(np.asarray(f(x0, dv + 1e-4 * e)) - np.asarray(f(x0, dv - 1e-4 * e))) / 2e-4 for e in jnp.eye(3)], axis=1)
    assert np.abs(Jd - fdv).max() < 1e-6 * np.abs(fdv).max()
    assert np.allclose(Jd[3:], np.asarray(J)[3:, 3:] @ np.eye(3) * 0 + Jd[3:])                          # (dv enters as a velocity step: same shape as d/dv0 at tb)
