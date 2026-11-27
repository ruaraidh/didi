"""auto_propagator: the change of central body from the trajectory, tuned steps."""
import numpy as np

from orbprop.integrate import auto_propagator, geometric_edges, sphere_of_influence

from test_integrate import EPH, MU, T0, x_ecc

DAY = 86400.0


def test_geometric_edges():
    e = geometric_edges(0.0, 100.0, 10.0, 2.0, extra=(33.0, 500.0))
    assert e[0] == 0.0 and e[-1] == 100.0 and np.all(np.diff(e) > 0) and 33.0 in e and 500.0 not in e
    assert np.allclose(np.diff(e)[:3], [10, 20, 3.0]) or np.diff(e)[0] == 10.0


def test_sphere_of_influence_of_the_earth():
    assert 9.0e5 < sphere_of_influence(EPH, "earth", "sun", T0) < 9.5e5


def test_escape_trajectory_switches_to_the_sun_and_meets_the_tolerance():
    r0 = 1.0e5
    vE = np.asarray(EPH.velocity("earth", T0) - EPH.velocity("sun", T0)); u = vE / np.linalg.norm(vE)
    x0 = np.r_[r0 * u, np.sqrt(1.0 + 2 * MU / r0) * u]
    P, info = auto_propagator(EPH, x0, T0, T0 + 60 * DAY, 0.01)
    assert info["t_switch"] is not None and 2 * DAY < info["t_switch"] - T0 < 20 * DAY
    centrals = [a.model.central for a in P.arcs]
    assert centrals[0] == "earth" and centrals[-1] == "sun" and centrals.count("sun") >= 1
    assert all(c == "earth" for c in centrals[:centrals.index("sun")])
    assert info["report"].ok
    rep = P.check(x0, 0.01, t_out=T0 + np.array([10, 30, 60]) * DAY)
    assert rep.half_pos.max() < 0.3
    # against a much finer layout of the same kind: the same trajectory
    fine = P.refined(4)
    a = np.asarray(P(x0, 0.01, t_out=T0 + np.array([10, 30, 60]) * DAY)); b = np.asarray(fine(x0, 0.01, t_out=T0 + np.array([10, 30, 60]) * DAY))
    assert np.abs(a[:, :3] - b[:, :3]).max() < 0.3


def test_a_bound_orbit_stays_in_one_frame():
    P, info = auto_propagator(EPH, x_ecc(rp=15000.0, e=0.5), T0, T0 + 2 * DAY, 0.0)
    assert info["t_switch"] is None and {a.model.central for a in P.arcs} == {"earth"} and info["report"].ok
