import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

sys.path.insert(0, str(Path(__file__).parent))
import ephemeris_np as ref

from orbprop import DATA_DIR
from orbprop.constants import AU_KM
from orbprop.ephemeris import Ephemeris, body_gm, build_table
from orbprop.forces import ForceModel, central, srp, third_body, visible_fraction
from orbprop.gravity import GravityField, load_shadr
from orbprop.orientation import iau_model

EPH = Ephemeris.load()
EARTH8 = load_shadr(DATA_DIR / "gravity" / "earth_n80.tab", degree=8, name="earth")
MOON8 = load_shadr(DATA_DIR / "gravity" / "moon_l100k_n8.tab", name="moon")


def table(bodies, orientation=(), t0=3.0e8):
    return build_table(EPH, bodies, t0, 600.0, 3, (0.0, 0.5, 1.0), orientation)


# --------------------------------------------------------------------------------------------------------- two-body
def test_two_body_conserves_energy_and_angular_momentum():
    mu = body_gm("earth")
    acc = ForceModel("earth").bind(table(("earth",)))
    r0 = np.array([20000.0, 5000.0, 3000.0]); v0 = np.array([-1.0, 4.5, 2.0])
    # the bound model must reproduce the analytic point-mass acceleration exactly
    for r in (r0, 2 * r0, np.array([7000.0, 0, 0])):
        assert np.allclose(np.asarray(acc(r, table(("earth",)).positions[0, 0])), -mu * r / np.linalg.norm(r) ** 3, rtol=1e-14)
    tab = table(("earth",))
    g = lambda t, y: np.concatenate([y[3:], np.asarray(acc(y[:3], tab.positions[0, 0]))])
    s = solve_ivp(g, (0, 86400.0), np.concatenate([r0, v0]), method="DOP853", rtol=1e-12, atol=1e-12)
    y = s.y
    e = 0.5 * (y[3:] ** 2).sum(0) - mu / np.linalg.norm(y[:3], axis=0)
    h = np.cross(y[:3].T, y[3:].T)
    assert np.ptp(e) / abs(e[0]) < 1e-10 and np.abs(h - h[0]).max() / np.linalg.norm(h[0]) < 1e-10


# --------------------------------------------------------------------------------------------------------- third bodies
def _abs_third_body_numpy(central_name, bodies, r, t):
    """Independent form: accelerations in the barycentric frame, the central body's subtracted."""
    pc = ref.body(central_name, t)[0]
    a = np.zeros(3)
    for b in bodies:
        gm = body_gm(b); pb = ref.body(b, t)[0]
        a += gm * ((pb - (pc + r)) / np.linalg.norm(pb - (pc + r)) ** 3 - (pb - pc) / np.linalg.norm(pb - pc) ** 3)
    return a


@pytest.mark.parametrize("central_name,bodies,r", [("earth", ("sun", "moon"), [384400.0, 1000.0, -3000.0]),
                                                   ("earth", ("sun", "moon", "mars"), [42164.0, 0.0, 0.0]),
                                                   ("moon", ("sun", "earth"), [1900.0, -500.0, 300.0])])
def test_third_body_matches_independent_barycentric_form(central_name, bodies, r):
    t0 = 5.0e8
    model = ForceModel(central_name, bodies)
    tab = table((central_name, *bodies), t0=t0)
    a = np.asarray(model.bind(tab)(jnp.asarray(r), tab.positions[0, 0]))
    mu = body_gm(central_name)
    expect = -mu * np.asarray(r) / np.linalg.norm(r) ** 3 + _abs_third_body_numpy(central_name, bodies, np.asarray(r), t0)
    assert np.abs(a - expect).max() < 1e-9 * np.abs(expect).max()


def test_indirect_term_makes_the_perturbation_vanish_at_the_centre_and_tidal_scaling():
    rb = jnp.array([384400.0, 0.0, 0.0]); gm = body_gm("moon")
    assert np.abs(np.asarray(third_body(jnp.zeros(3), rb, gm))).max() < 1e-20
    # leading order tidal acceleration at small r along the line to the body: 2 GM r / d^3 (stretching), -GM r/d^3 across it
    r = 100.0
    a = np.asarray(third_body(jnp.array([r, 0, 0]), rb, gm)); b = np.asarray(third_body(jnp.array([0, r, 0]), rb, gm))
    k = gm * r / 384400.0 ** 3
    assert a[0] == pytest.approx(2 * k, rel=1e-3) and b[1] == pytest.approx(-k, rel=1e-3)


def test_a_third_body_as_central_is_rejected():
    with pytest.raises(ValueError, match="central body and also"):
        ForceModel("earth", ("earth",))


# --------------------------------------------------------------------------------------------------------- harmonics
def test_central_harmonics_equal_closed_form_j2_in_the_inertial_frame():
    j2 = GravityField("earth", 6378.1366, body_gm("earth"), 0.0, 2, 2, np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3)))
    j2.c[0, 0] = 1.0; j2.c[2, 0] = -0.00108262998905 / np.sqrt(5)
    t0 = 4.0e8
    tab = table(("earth",), ("earth",), t0)
    a = np.asarray(ForceModel("earth", harmonics=j2).bind(tab)(jnp.array([7000.0, 1500.0, 4000.0]), tab.positions[0, 0], tab.rotations[0, 0]))
    r = np.array([7000.0, 1500.0, 4000.0]); mu = body_gm("earth")
    p = np.asarray(iau_model("earth").pole(t0 + 0.0))
    z = r @ p; rr = np.linalg.norm(r); k = 1.5 * 0.00108262998905 * mu * 6378.1366 ** 2 / rr ** 5
    pert = -k * ((1 - 5 * z * z / rr ** 2) * r + 2 * z * p)
    expect = -mu * r / rr ** 3 + pert
    assert np.abs(a - expect).max() < 2e-6 * np.abs(pert).max() + 1e-14 and np.abs(a - (-mu * r / rr ** 3)).max() > 1e-9


def test_harmonics_need_the_rotation_and_the_matching_field():
    with pytest.raises(ValueError, match="no rotation"):
        ForceModel("earth", harmonics=EARTH8).bind(table(("earth",)))
    with pytest.raises(ValueError, match="harmonics are those of"):
        ForceModel("earth", harmonics=MOON8)


def test_full_degree_8_field_is_a_small_perturbation_that_grows_towards_the_body():
    tab = table(("earth",), ("earth",))
    acc = ForceModel("earth", harmonics=EARTH8).bind(tab); base = ForceModel("earth").bind(tab)
    rel = []
    for rad in (10000.0, 42164.0, 384400.0):
        r = jnp.array([rad, 0.2 * rad, 0.3 * rad])
        d = np.asarray(acc(r, tab.positions[0, 0], tab.rotations[0, 0]) - base(r, tab.positions[0, 0]))
        rel.append(np.linalg.norm(d) / np.linalg.norm(np.asarray(base(r, tab.positions[0, 0]))))
    assert rel[0] > rel[1] > rel[2] and 1e-4 < rel[0] < 1e-2


# --------------------------------------------------------------------------------------------------------- SRP
def test_srp_magnitude_and_direction_at_one_au():
    sun = jnp.zeros(3); r = jnp.array([AU_KM, 0.0, 0.0])
    a = np.asarray(srp(r, sun, 1.0))
    assert a[0] == pytest.approx(1361.0 / 299792458.0 * 1e-3, rel=1e-12) and abs(a[1]) < 1e-20 and a[0] > 0        # 4.54e-9 km/s^2, away from the Sun
    assert np.asarray(srp(2 * r, sun, 1.0))[0] == pytest.approx(a[0] / 4, rel=1e-12)                              # inverse square
    assert np.asarray(srp(r, sun, 0.02, 0.5))[0] == pytest.approx(a[0] * 0.01, rel=1e-12)                         # linear in Cr A/m and nu


# --------------------------------------------------------------------------------------------------------- shadow
RS, RE = 695700.0, 6378.1366


def _geometry(d_earth_km, offset_km, sun_dist=AU_KM):
    """Spacecraft at the origin; Sun along +x; the Earth at distance `d_earth_km` towards the Sun, displaced `offset_km` across the line."""
    return jnp.array([sun_dist, 0.0, 0.0]), jnp.array([d_earth_km, offset_km, 0.0])


def _disc_quadrature(r_sun, r_occ, rs, ro, n=1500):
    """Visible fraction by summing over a grid of the solar disc (independent of the analytic overlap area)."""
    rsn, ron = np.asarray(r_sun), np.asarray(r_occ)
    a = np.arcsin(rs / np.linalg.norm(rsn)); b = np.arcsin(ro / np.linalg.norm(ron))
    cang = np.arccos(rsn @ ron / (np.linalg.norm(rsn) * np.linalg.norm(ron)))
    u = (np.arange(n) + 0.5) / n * 2 * a - a
    X, Y = np.meshgrid(u, u)
    on_sun = X ** 2 + Y ** 2 <= a * a
    covered = (X - cang) ** 2 + Y ** 2 <= b * b
    return 1.0 - (on_sun & covered).sum() / on_sun.sum()


def test_shadow_limits_full_light_umbra_annular_antumbra():
    s, o = _geometry(42164.0, 5 * RE * 10)
    assert float(visible_fraction(s, o, RS, RE)) == 1.0                                   # far from the shadow
    s, o = _geometry(42164.0, 0.0)
    assert float(visible_fraction(s, o, RS, RE)) == pytest.approx(0.0, abs=1e-12)          # centre of the umbra (Earth fills the Sun)
    # Moon seen from far beyond its umbra tip is smaller than the Sun: annular, visible fraction 1 - (b/a)^2
    sm, om = _geometry(600000.0, 0.0)
    a = np.arcsin(RS / np.linalg.norm(sm)); b = np.arcsin(1737.4 / np.linalg.norm(om))
    assert float(visible_fraction(sm, om, RS, 1737.4)) == pytest.approx(1 - (b / a) ** 2, rel=1e-12)
    # an occulter behind the Sun hides nothing
    assert float(visible_fraction(jnp.array([1e6, 0, 0]), jnp.array([2e6, 0.0, 0.0]), RS, RE)) == 1.0


@pytest.mark.parametrize("offset", [6200.0, 6290.0, 6380.0, 6470.0, 6560.0])
def test_penumbra_matches_numerical_quadrature_of_the_solar_disc(offset):
    s, o = _geometry(42164.0, offset)
    nu = float(visible_fraction(s, o, RS, RE))
    assert 0.0 < nu < 1.0
    assert nu == pytest.approx(_disc_quadrature(s, o, RS, RE), abs=2e-3)


def test_shadow_is_continuous_and_has_finite_gradients_through_every_contact():
    offs = jnp.linspace(0.0, 10000.0, 4001)
    f = lambda off: visible_fraction(*_geometry(42164.0, off), RS, RE)
    nu = np.asarray(jax.vmap(f)(offs))
    assert np.abs(np.diff(nu)).max() < 2e-2                                              # no jumps (step 2.5 km; the penumbra is ~390 km wide)
    g = np.asarray(jax.vmap(jax.grad(f))(offs))
    assert np.isfinite(g).all() and np.abs(g).max() < 1e-2
    # C1: the gradient does not jump at the umbra and penumbra contacts
    assert np.abs(np.diff(g)).max() < 0.25 * np.abs(g).max()      # (the gradient is continuous but only (x)^(1/2) at a contact: not C2)
    assert np.all(np.diff(nu) >= -1e-12)                                                 # monotone on this sweep


# --------------------------------------------------------------------------------------------------------- the whole model
def _earth_model():
    m = ForceModel("earth", ("sun", "moon"), EARTH8, True, ("earth", "moon"))
    b, o = m.needs()
    return m, build_table(EPH, b, 3.0e8, 600.0, 3, (0.0, 0.5, 1.0), o)


def test_whole_model_srp_term_is_the_difference_with_and_without_it():
    m, tab = _earth_model()
    r = jnp.array([42164.0, 0.0, 0.0])
    a = np.asarray(m.bind(tab)(r, tab.positions[0, 0], tab.rotations[0, 0], 0.02))
    b = np.asarray(ForceModel("earth", ("sun", "moon"), EARTH8).bind(tab)(r, tab.positions[0, 0], tab.rotations[0, 0]))
    d = a - b
    sun = np.asarray(tab.positions[0, 0, tab.index("sun")] - tab.positions[0, 0, tab.index("earth")])
    away = (np.asarray(r) - sun) / np.linalg.norm(np.asarray(r) - sun)
    assert np.linalg.norm(d) > 0 and np.allclose(d / np.linalg.norm(d), away, atol=1e-9)         # pushed away from the Sun, at full strength (GEO point is lit)
    assert np.linalg.norm(d) == pytest.approx(0.02 * 4.5398e-9 * (AU_KM / np.linalg.norm(np.asarray(r) - sun)) ** 2, rel=1e-4)


def test_ensemble_evaluation_against_one_table_row_equals_sample_by_sample():
    m, tab = _earth_model()
    acc = m.bind(tab)
    rng = np.random.default_rng(1)
    r = jnp.asarray(rng.uniform(-1, 1, (64, 3)) * 80000.0 + np.array([40000.0, 0, 0]))
    k = jnp.asarray(rng.uniform(0.0, 0.05, 64))
    batched = jax.jit(jax.vmap(acc, in_axes=(0, None, None, 0)))(r, tab.positions[1, 1], tab.rotations[1, 1], k)
    each = np.stack([np.asarray(acc(r[i], tab.positions[1, 1], tab.rotations[1, 1], k[i])) for i in range(64)])
    assert np.abs(np.asarray(batched) - each).max() < 1e-18 + 1e-12 * np.abs(each).max()


def test_model_is_differentiable_in_position_and_srp_coefficient():
    m, tab = _earth_model()
    acc = m.bind(tab)
    r = jnp.array([30000.0, 20000.0, -5000.0])
    J = jax.jacfwd(lambda x: acc(x, tab.positions[0, 0], tab.rotations[0, 0], 0.02))(r)
    h = 1.0
    fd = np.stack([(np.asarray(acc(r + h * e, tab.positions[0, 0], tab.rotations[0, 0], 0.02)) - np.asarray(acc(r - h * e, tab.positions[0, 0], tab.rotations[0, 0], 0.02))) / (2 * h) for e in jnp.eye(3)], axis=1)
    assert np.abs(np.asarray(J) - fd).max() < 1e-6 * np.abs(fd).max()
    dk = jax.jacfwd(lambda c: acc(r, tab.positions[0, 0], tab.rotations[0, 0], c))(0.02)
    assert np.isfinite(np.asarray(dk)).all() and np.linalg.norm(np.asarray(dk)) == pytest.approx(4.5398e-9 * (AU_KM / np.linalg.norm(np.asarray(tab.positions[0, 0, 1] - tab.positions[0, 0, 0]))) ** 2, rel=2e-2)


def test_missing_bodies_are_reported():
    m = ForceModel("earth", ("sun", "moon"), srp=True, occulters=("earth",))
    with pytest.raises(ValueError, match="lacks 'moon'"):
        m.bind(table(("earth", "sun")))
    with pytest.raises(ValueError, match="only used by the SRP"):
        ForceModel("earth", occulters=("earth",))
    with pytest.raises(ValueError, match="no radius"):
        ForceModel("earth", srp=True, occulters=("jupiter",))


def test_a_lunar_arc_in_the_moon_centred_frame():
    m = ForceModel("moon", ("earth", "sun"), MOON8, True, ("moon", "earth"))
    b, o = m.needs()
    tab = build_table(EPH, b, 3.0e8, 600.0, 3, (0.0, 1.0), o)
    r = jnp.array([1900.0, 300.0, 200.0])
    a = np.asarray(m.bind(tab)(r, tab.positions[0, 0], tab.rotations[0, 0], 0.02))
    assert np.isfinite(a).all() and abs(np.linalg.norm(a) - body_gm("moon") / np.linalg.norm(r) ** 2) / (body_gm("moon") / np.linalg.norm(r) ** 2) < 1e-2
