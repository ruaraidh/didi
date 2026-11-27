import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).parent))
from didi import DATA_DIR
from didi.ephemeris import Ephemeris, build_table, rows_at
from didi.forces import ForceModel
from didi.gravity import load_shadr
from didi.integrate import Arc, Propagator

EPH = Ephemeris.load()
T0 = 3.0e8
EARTH8 = load_shadr(DATA_DIR / "gravity" / "earth_n80.tab", degree=8, name="earth")
X0 = np.array([15000.0, 0.0, 0.0, 0.0, 5.2, 2.0])


def model(srp=True):
    return ForceModel("earth", ("sun", "moon"), EARTH8, srp, ("earth", "moon") if srp else ())


def prop(srp=True, step=600.0, span=60000.0, boundary=None):
    m = model(srp)
    if boundary is None:
        return Propagator([Arc(m, T0, T0 + span, step=step)], EPH)
    return Propagator([Arc(m, T0, T0 + boundary, step=step), Arc(m, T0 + boundary, T0 + span, step=step)], EPH)


# ------------------------------------------------------------------------------------------------------------------ chunking
def test_chunked_ensemble_equals_the_unchunked_one_including_the_padded_last_chunk():
    P = prop()
    rng = np.random.default_rng(0)
    X = X0 + rng.normal(0, 1, (7, 6)) * np.array([5, 5, 5, 1e-3, 1e-3, 1e-3])
    k = rng.uniform(0, 0.05, 7)
    t = T0 + np.array([1000.0, 30000.0, 60000.0])
    full = np.asarray(P(X, srp_coeff=k, t_out=t))
    for chunk in (1, 3, 7, 100):
        # the same arithmetic in batches of another size: XLA may round differently by a float64 spacing or so (1.8e-12 km
        # at 14 100 km), so compare relative to the largest value, as the sensitivity test below does
        assert np.abs(np.asarray(P(X, srp_coeff=k, t_out=t, chunk=chunk)) - full).max() < 1e-15 * np.abs(full).max()
    with pytest.raises(ValueError, match="chunk"):
        P(X, t_out=t, chunk=0)


def test_chunked_sensitivities_equal_the_unchunked_ones():
    P = prop()
    X = np.tile(X0, (5, 1)) + np.arange(5)[:, None] * np.array([1.0, 0, 0, 1e-4, 0, 0])
    t = T0 + np.array([30000.0, 60000.0])
    a, ja = P.sensitivities(X, 0.02, t_out=t)
    b, jb = P.sensitivities(X, 0.02, t_out=t, chunk=2)
    assert np.abs(np.asarray(a) - np.asarray(b)).max() < 1e-15 * np.abs(np.asarray(a)).max() and np.abs(np.asarray(ja) - np.asarray(jb)).max() < 1e-12 * np.abs(np.asarray(ja)).max()


# ------------------------------------------------------------------------------------------------------------------ derivatives
def test_sensitivities_shapes_columns_and_states():
    P = prop(boundary=30000.0)
    t = T0 + np.array([10000.0, 30000.0, 45000.0])
    s, j = P.sensitivities(X0, 0.02, [np.array([0.0, 0.1, 0.0])], t_out=t)
    assert s.shape == (3, 6) and j.shape == (3, 6, 10) and len(P.sensitivity_columns) == 12 and P.sensitivity_columns[-2:] == ("tau1", "epoch")
    assert np.abs(np.asarray(s) - np.asarray(P(X0, 0.02, [np.array([0.0, 0.1, 0.0])], t))).max() < 1e-10
    S, J = P.sensitivities(np.tile(X0, (3, 1)), 0.02, [np.zeros(3)], t_out=t)
    assert S.shape == (3, 3, 6) and J.shape == (3, 3, 6, 10)
    # an impulse after the output epoch cannot change it; at the boundary itself the state after the impulse moves one for one in velocity, not in position
    assert np.abs(np.asarray(j[0, :, 7:])).max() == 0.0
    assert np.abs(np.asarray(j[1, :3, 7:])).max() == 0.0 and np.abs(np.asarray(j[1, 3:, 7:]) - np.eye(3)).max() < 1e-12


def test_sensitivities_match_central_differences():
    P = prop(boundary=30000.0)
    t = T0 + np.array([20000.0, 60000.0])
    dv = np.array([0.0, 0.1, 0.02])
    base = lambda x, k, d: np.asarray(P(x, k, [d], t))
    _, J = P.sensitivities(X0, 0.02, [dv], t_out=t)
    J = np.asarray(J)
    cols = []
    for i in range(6):
        h = 1.0 if i < 3 else 1e-4
        e = np.zeros(6); e[i] = h
        cols.append((base(X0 + e, 0.02, dv) - base(X0 - e, 0.02, dv)) / (2 * h))
    cols.append((base(X0, 0.02 + 1e-5, dv) - base(X0, 0.02 - 1e-5, dv)) / 2e-5)
    for i in range(3):
        e = np.zeros(3); e[i] = 1e-4
        cols.append((base(X0, 0.02, dv + e) - base(X0, 0.02, dv - e)) / 2e-4)
    fd = np.stack(cols, axis=-1)
    assert np.abs(J - fd).max() < 1e-6 * np.abs(fd).max()


def test_state_transition_matrix_against_the_variational_equations():
    """Independent route: integrate x and Phi together with DOP853 (rtol 1e-12), the Jacobian of the force model from jacfwd, no AD through the integrator."""
    m = model(srp=False)
    bodies, oriented = m.needs()
    acc = m.bind(build_table(EPH, bodies, T0, 600.0, 1, (0.0,), oriented))

    @jax.jit
    def f(t, y):
        pos, rot = rows_at(EPH, bodies, oriented, t)
        a = lambda x: jnp.concatenate([x[3:], acc(x[:3], pos, rot, 0.0)])
        x, Phi = y[:6], y[6:].reshape(6, 6)
        return jnp.concatenate([a(x), (jax.jacfwd(a)(x) @ Phi).ravel()])
    span = 60000.0
    s = solve_ivp(lambda t, y: np.asarray(f(t, jnp.asarray(y))), (T0, T0 + span), np.concatenate([X0, np.eye(6).ravel()]), method="DOP853", rtol=1e-12, atol=1e-12)
    Phi_ref = s.y[6:, -1].reshape(6, 6)
    _, J = prop(srp=False, span=span, step=300.0).sensitivities(X0, 0.0, t_out=[T0 + span])
    Phi = np.asarray(J)[0, :, :6]
    assert np.abs(Phi - Phi_ref).max() < 1e-8 * np.abs(Phi_ref).max()
    assert abs(np.linalg.det(Phi) - 1.0) < 1e-6            # Hamiltonian flow: the STM is symplectic, det 1 (the ephemeris-driven field is explicitly time dependent but still Hamiltonian)


def test_the_linear_map_predicts_a_perturbed_trajectory_to_second_order():
    P = prop(srp=False)
    t = T0 + np.array([60000.0])
    s, J = P.sensitivities(X0, 0.0, t_out=t)
    Phi = np.asarray(J)[0, :, :6]
    errs = []
    for scale in (1.0, 0.5):
        d = scale * np.array([0.2, -0.1, 0.1, 1e-5, 2e-5, -1e-5])
        actual = np.asarray(P(X0 + d, 0.0, t_out=t))[0] - np.asarray(s)[0]
        errs.append(np.abs(actual - Phi @ d).max())
    assert 3.0 < errs[0] / errs[1] < 5.0 and errs[0] < 1e-3 * np.abs(Phi @ d).max() + 1e-6


def test_sensitivity_to_the_srp_coefficient_is_the_derivative_of_a_linear_term():
    """The SRP acceleration is linear in the coefficient: halving it halves the SRP effect (to second order in the effect)."""
    P = prop()
    t = T0 + np.array([60000.0])
    base = np.asarray(P(X0, 0.0, t_out=t))[0]
    _, J = P.sensitivities(X0, 0.0, t_out=t)
    pred = np.asarray(J)[0, :, 6] * 0.02
    actual = np.asarray(P(X0, 0.02, t_out=t))[0] - base
    assert np.abs(actual - pred).max() < 0.01 * np.abs(pred).max() and np.abs(pred[:3]).max() > 1e-3


def test_selected_columns_equal_the_corresponding_columns_of_the_full_derivative():
    P = prop(boundary=30000.0)
    t = T0 + np.array([45000.0, 60000.0]); dv = [np.array([0.0, 0.1, 0.0])]
    _, full = P.sensitivities(X0, 0.02, dv, t_out=t)
    _, sub = P.sensitivities(X0, 0.02, dv, t_out=t, columns=("dv1", "srp"))
    assert sub.shape == (2, 6, 4)
    assert np.abs(np.asarray(sub)[..., :3] - np.asarray(full)[..., 7:]).max() < 1e-12 * np.abs(np.asarray(full)).max()
    assert np.abs(np.asarray(sub)[..., 3] - np.asarray(full)[..., 6]).max() < 1e-12 * np.abs(np.asarray(full)).max()
    _, one = P.sensitivities(X0, 0.02, dv, t_out=t, columns="vx")
    assert one.shape == (2, 6, 1) and np.abs(np.asarray(one)[..., 0] - np.asarray(full)[..., 3]).max() < 1e-12 * np.abs(np.asarray(full)).max()
    with pytest.raises(ValueError, match="unknown column"):
        P.sensitivities(X0, 0.02, dv, t_out=t, columns=("dv2",))
