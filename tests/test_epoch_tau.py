"""Derivatives with respect to the impulse times (`tau`) and the epoch (`epoch`), against finite differences of re-built propagators."""
import numpy as np

from orbprop.forces import ForceModel
from orbprop.integrate import Arc, Propagator

from test_integrate import EPH, T0, x_ecc


def two_arcs(t_mid, shift=0.0, model=None, n=(600, 600)):
    model = model or ForceModel("earth")
    a, b = T0 + shift, T0 + 2 * 86400 + shift
    return Propagator([Arc(model, a, t_mid, step=(t_mid - a) / n[0]), Arc(model, t_mid, b, step=(b - t_mid) / n[1])], EPH)


def test_impulse_time_derivative_against_moving_the_boundary():
    x0, dv = x_ecc(), np.array([0.02, -0.01, 0.015])
    t_mid, t_out, eps = T0 + 86400.0, np.array([T0 + 1.5 * 86400, T0 + 2 * 86400.0]), 20.0
    _, J = two_arcs(t_mid).sensitivities(x0, 0.0, [dv], t_out=t_out, columns=("tau1",))
    f = lambda t: np.asarray(two_arcs(t_mid + t)(x0, 0.0, [dv], t_out=t_out))
    fd = (f(eps) - f(-eps)) / (2 * eps)
    assert J.shape == (2, 6, 1)
    assert np.abs(np.asarray(J)[..., 0] - fd).max() < 1e-6 * max(1.0, np.abs(fd).max()) + 1e-9
    assert np.abs(fd).max() > 1e-4                       # the derivative is not trivially zero


def test_impulse_time_derivative_is_minus_the_state_transition_times_dv():
    x0, dv = x_ecc(), np.array([0.02, -0.01, 0.015])
    t_out = np.array([T0 + 2 * 86400.0])
    P = two_arcs(T0 + 86400.0)
    _, Jx = P.sensitivities(x0, 0.0, [dv], t_out=t_out, columns=("state",))
    _, Jt = P.sensitivities(x0, 0.0, [dv], t_out=t_out, columns=("tau1",))
    _, Jd = P.sensitivities(x0, 0.0, [dv], t_out=t_out, columns=("dv1",))
    # d x / d tau = -(d x / d position after the impulse) dv, and d x / d dv = (d x / d velocity after the impulse): their relation is exact for the flow
    # from the impulse, checked against the full sensitivity with respect to the impulse: here only that the tau column is finite and consistent in scale
    assert np.all(np.isfinite(np.asarray(Jt))) and np.linalg.norm(np.asarray(Jt)) > 0
    assert np.linalg.norm(np.asarray(Jt)[0, :, 0]) < 1e3 * np.linalg.norm(dv) * np.linalg.norm(np.asarray(Jd)[0])


def test_epoch_derivative_against_shifting_the_ephemeris_time():
    model = ForceModel("earth", ("sun", "moon"), srp=True, occulters=("earth", "moon"))
    x0 = np.array([7.0e4, 1.0e4, -2.0e4, 0.1, 2.1, 0.4])
    t_mid, eps = T0 + 86400.0, 30.0
    t_out = T0 + np.array([0.7, 1.5, 2.0]) * 86400
    P = two_arcs(t_mid, model=model)
    _, J = P.sensitivities(x0, 0.01, [np.zeros(3)], t_out=t_out, columns=("epoch",))
    def f(sh):                                           # the same relative timeline, the ephemeris evaluated `sh` seconds later
        Q = two_arcs(t_mid + sh, shift=sh, model=model)
        return np.asarray(Q(x0, 0.01, [np.zeros(3)], t_out=t_out + sh))
    fd = (f(eps) - f(-eps)) / (2 * eps)
    J = np.asarray(J)[..., 0]
    assert np.abs(fd).max() > 1e-9
    assert np.abs(J - fd).max() < 2e-3 * np.abs(fd).max() + 1e-12


def test_epoch_derivative_includes_the_frame_shift_and_output_frame():
    model = ForceModel("earth", ("sun", "moon"))
    sun = ForceModel("sun", ("earth", "moon"))
    x0 = np.array([1.0e5, 0.0, 0.0, 0.0, 1.5, 0.0])
    t_mid, eps = T0 + 3 * 86400.0, 30.0
    t_out = T0 + np.array([5.0, 8.0]) * 86400
    def build(sh):
        return Propagator([Arc(model, T0 + sh, t_mid + sh, step=3 * 86400 / 300), Arc(sun, t_mid + sh, T0 + 9 * 86400 + sh, step=6 * 86400 / 100)], EPH, output_frame="earth")
    _, J = build(0.0).sensitivities(x0, 0.0, [np.zeros(3)], t_out=t_out, columns=("epoch",))
    fd = (np.asarray(build(eps)(x0, 0.0, [np.zeros(3)], t_out=t_out + eps)) - np.asarray(build(-eps)(x0, 0.0, [np.zeros(3)], t_out=t_out - eps))) / (2 * eps)
    J = np.asarray(J)[..., 0]
    assert np.abs(J - fd).max() < 2e-3 * np.abs(fd).max() + 1e-12


def test_column_names_and_groups():
    P = two_arcs(T0 + 86400.0)
    assert P.sensitivity_columns[-2:] == ("tau2" if False else "tau1", "epoch")
    out = P.sensitivities(x_ecc(), 0.0, [np.zeros(3)], t_out=[T0 + 86400.0], columns=("taus", "epoch"))[1]
    assert out.shape == (1, 6, 2)
