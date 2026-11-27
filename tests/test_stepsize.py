"""Step-size control: the embedded error estimate, `Propagator.check` and `Propagator.tune`."""
import numpy as np

from orbprop.forces import ForceModel
from orbprop.integrate import Arc, Propagator
from orbprop.integrate.dop853 import E3, E5

from test_integrate import EPH, MU, T0, kepler, x_ecc


def kep_prop(step_factor, t1=T0 + 2 * 86400, rp=15000.0):
    return Propagator([Arc(ForceModel("earth"), T0, t1, nominal_radius_km=rp, step_factor=step_factor)], EPH)


def test_embedded_coefficients_are_consistent():
    assert E5[12] == 0.0 and E3[12] == 0.0                     # the 13th stage is not needed
    assert abs(E5[:12].sum()) < 1e-12 and abs(E3[:12].sum()) < 1e-12      # the formulas have the same sum of weights


def test_half_step_difference_equals_the_true_error():
    x0 = x_ecc()
    t_end = T0 + 2 * 86400
    P = kep_prop(0.4)
    rep = P.check(x0, t_out=[t_end])
    true = np.linalg.norm(np.asarray(P(x0, t_out=[t_end]))[0, :3] - kepler(x0, MU, 2 * 86400)[:3])
    assert true > 1e-2                                          # a coarse step, so there is an error to find
    assert abs(rep.half_pos[0, 0] / true - 1) < 0.15            # difference to the half step = (1 - 2^-8) x error of the coarse run


def test_local_estimate_scales_with_the_step_to_the_eighth():
    x0 = x_ecc()
    e1 = kep_prop(0.3).step_errors(x0)[0][0, :, 0].max()
    e2 = kep_prop(0.15).step_errors(x0)[0][0, :, 0].max()
    assert 100 < e1 / e2 < 1000                                 # about 2^8 = 256: Hairer's combination follows the order of the method


def test_check_flags_a_coarse_layout_and_names_the_arc():
    rep = kep_prop(0.5).check(np.stack([x_ecc(), x_ecc(e=0.7)]), half_step=False)
    assert not rep.ok and rep.ratio.shape == (2, 1) and rep.ratio[1, 0] > rep.ratio[0, 0]      # the more eccentric sample is worse
    assert "too coarse" in rep.summary()


def test_tune_reaches_the_tolerance_and_is_idempotent():
    X = np.stack([x_ecc(), x_ecc(e=0.7), x_ecc(rp=20000.0, e=0.3)])
    P = kep_prop(0.5)
    Pt, rep = P.tune(X, tol_pos=1e-3, tol_vel=1e-6)
    assert rep.ok and Pt.n_steps[0] > P.n_steps[0]
    again, _ = Pt.tune(X, tol_pos=1e-3, tol_vel=1e-6)
    assert again.n_steps == Pt.n_steps
    t_end = T0 + 2 * 86400
    err = max(np.linalg.norm(np.asarray(Pt(x, t_out=[t_end]))[0, :3] - kepler(x, MU, 2 * 86400)[:3]) for x in X)
    assert err < 0.05                                           # the global error is small too (here 50 m for a 1 m local tolerance)


def test_tune_coarsens_an_over_resolved_arc():
    x0 = x_ecc()
    P = kep_prop(0.005)
    Pt, rep = P.tune(x0, tol_pos=1e-3, tol_vel=1e-6)
    assert Pt.n_steps[0] < P.n_steps[0] and rep.ok


def test_check_across_a_change_of_central_body():
    em = ForceModel("earth", ("sun", "moon"))
    sm = ForceModel("sun", ("earth", "moon"))
    x0 = np.array([1.0e5, 0.0, 0.0, 0.0, 1.5, 0.0])
    arcs = [Arc(em, T0, T0 + 5 * 86400, nominal_radius_km=1.0e5, step_factor=0.05), Arc(sm, T0 + 5 * 86400, T0 + 30 * 86400, nominal_radius_km=1.496e8, step_factor=0.05)]
    rep = Propagator(arcs, EPH, output_frame="earth").check(x0, t_out=[T0 + 30 * 86400])
    assert rep.ratio.shape == (1, 2) and np.all(np.isfinite(rep.half_pos))
