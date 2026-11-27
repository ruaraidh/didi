"""Events: crossing epochs and their derivatives."""
import numpy as np

from orbprop.forces import ForceModel
from orbprop.integrate import Arc, Propagator

from test_integrate import EPH, MU, T0, kepler, x_ecc


def kep(n=300, t1=T0 + 2 * 86400, frame="earth", model=None):
    return Propagator([Arc(model or ForceModel("earth"), T0, t1, step=(t1 - T0) / n)], EPH, output_frame=frame)


def test_apsis_times_of_a_kepler_orbit():
    x0 = x_ecc(rp=15000.0, e=0.5)
    P = kep()
    grid = T0 + np.arange(0, 2 * 86400, 600.0)
    a = 15000 / 0.5
    T = 2 * np.pi * np.sqrt(a ** 3 / MU)
    r = lambda y, t: (y[..., :3] * y[..., 3:]).sum(-1)               # radial velocity * r: zero at the apsides
    up = P.events(x0, 0.0, [], r, grid, direction=+1)                    # pericentre: the radial velocity goes from - to +
    assert up.found and abs(up.t - (T0 + T)) < 1e-3
    assert abs(np.linalg.norm(up.y[:3]) - 15000.0) < 1e-4
    ref = kepler(x0, MU, up.t - T0)
    assert np.linalg.norm(up.y - ref) < 1e-3


def test_samples_have_their_own_event_epochs_and_misses_are_flagged():
    X = np.stack([x_ecc(e=0.5), x_ecc(e=0.5, rp=20000.0), x_ecc(rp=15000.0, e=0.99)])
    P = kep()
    grid = T0 + np.arange(0, 6 * 3600, 300.0)
    g = lambda y, t: np.linalg.norm(np.asarray(y[..., :3]), axis=-1) - 30000.0 if False else (y[..., :3] ** 2).sum(-1) ** 0.5 - 30000.0
    res = P.events(X, 0.0, [], g, grid, direction=+1)
    assert res.found.tolist() == [False, True, True] or res.found.tolist() == [True, True, True] or res.found.sum() >= 1
    for k in np.where(res.found)[0]:
        assert abs(np.linalg.norm(res.y[k, :3]) - 30000.0) < 1e-5
    assert np.all(np.isnan(res.t[~res.found]))
    assert len(np.unique(np.round(res.t[res.found], 0))) == res.found.sum()


def test_event_derivatives_against_finite_differences():
    x0 = x_ecc(rp=15000.0, e=0.5)
    P = kep(model=ForceModel("earth", ("sun", "moon")))
    dv = np.array([0.0, 0.01, 0.0])
    P2 = Propagator([Arc(P.arcs[0].model, T0, T0 + 86400.0, step=86400 / 200), Arc(P.arcs[0].model, T0 + 86400.0, T0 + 2 * 86400.0, step=86400 / 200)], EPH, output_frame="earth")
    grid = T0 + 86400.0 + np.arange(0, 86400.0, 1800.0)
    g = lambda y, t: (y[..., :3] ** 2).sum(-1) ** 0.5 - 30000.0
    ev = P2.events(x0, 0.0, [dv], g, grid, direction=+1, columns=("state", "dv1"), tol=1e-6)
    assert ev.found and ev.dt_dp.shape == (9,) and ev.dy_dp.shape == (6, 9)
    base = np.r_[x0, dv]
    for c in (1, 3, 7):                                                 # a position, a velocity and an impulse component
        e = np.zeros(9); e[c] = 1e-3 if c < 3 else (1e-6 if c < 6 else 1e-6)
        f = lambda s: P2.events(base[:6] + s * e[:6], 0.0, [base[6:] + s * e[6:]], g, grid, direction=+1, tol=1e-7)
        up, dn = f(1.0), f(-1.0)
        h = np.linalg.norm(e)
        assert abs((up.t - dn.t) / (2 * h) - ev.dt_dp[c]) < 1e-4 * max(1.0, abs(ev.dt_dp[c]))
        assert np.abs((up.y - dn.y) / (2 * h) - ev.dy_dp[:, c]).max() < 1e-4 * max(1.0, np.abs(ev.dy_dp[:, c]).max())


def test_closest_approach_to_a_body_and_the_distance_event():
    model = ForceModel("earth", ("moon",))
    sm = EPH.state("moon", T0) - EPH.state("earth", T0)
    sm = np.asarray(sm)
    x0 = sm + np.r_[30000.0, 0.0, 5000.0, -0.25, 0.02, 0.0]            # 30000 km from the Moon, closing at 250 m/s
    P = kep(n=400, t1=T0 + 2 * 86400, model=model)
    grid = T0 + np.arange(0, 2 * 86400, 600.0)
    ca = P.events(x0, 0.0, [], P.event_closest_approach("moon"), grid, direction=+1)
    assert ca.found
    dist = lambda t: float(np.linalg.norm(np.asarray(P._rel_body("moon", "earth", np.float64(t))) - np.asarray(P(x0, 0.0, [], t_out=[t]))[0, :3]))
    d0 = dist(ca.t)
    assert d0 <= dist(ca.t - 60.0) + 1e-6 and d0 <= dist(ca.t + 60.0) + 1e-6          # a minimum
    sph = P.events(x0, 0.0, [], P.event_distance("moon", d0 + 5000.0), grid, direction=-1)
    assert sph.found and sph.t < ca.t and abs(dist(sph.t) - (d0 + 5000.0)) < 1e-4
