"""Phase 1: the SHADR loader and the harmonic acceleration.

The acceleration is checked four independent ways: against the closed form of J2, against the gradient (jax.grad) of the potential, against a
potential written with scipy's associated Legendre functions (no recursion in common), and against Laplace's equation (the trace of the gravity
gradient is zero outside the body)."""
import math
import random

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import lpmv

import orbprop
from orbprop.gravity import GravityField, acceleration, load_shadr, normalisation, potential

GRAV = orbprop.DATA_DIR / "gravity"
FILES = {"earth": "earth_n80.tab", "moon": "moon_l100k_n8.tab", "mars": "mars_n8.tab"}


@pytest.fixture(scope="module", params=sorted(FILES))
def field8(request):
    return load_shadr(GRAV / FILES[request.param], degree=8, name=request.param)


def random_points(radius, n=6, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.normal(size=(n, 3))
    return d / np.linalg.norm(d, axis=1)[:, None] * radius * rng.uniform(1.2, 8.0, size=(n, 1))


# ------------------------------------------------------------------------------------------------------------------------------ loader
def test_the_loader_reports_what_the_files_hold():
    earth = load_shadr(GRAV / FILES["earth"])
    assert (earth.header_degree, earth.degree) == (360, 80)                      # the header claims more than the rows hold
    assert earth.radius_km == 6378.1363 and earth.gm_km3s2 == 398600.4415 and earth.c[0, 0] == 1.0
    moon = load_shadr(GRAV / FILES["moon"])                                      # three junk lines before the header
    assert (moon.header_degree, moon.degree) == (100, 8) and moon.radius_km == 1738.0
    assert moon.gm_sigma_km3s2 == pytest.approx(2.06e-4)
    mars = load_shadr(GRAV / FILES["mars"])
    assert (mars.header_degree, mars.degree) == (75, 8) and mars.gm_km3s2 == pytest.approx(42828.314258067)


def test_the_zonal_coefficients_are_those_of_the_bodies():
    assert load_shadr(GRAV / FILES["earth"]).j(2) == pytest.approx(1.08263e-3, rel=1e-5)
    assert load_shadr(GRAV / FILES["moon"]).j(2) == pytest.approx(2.032e-4, rel=2e-3)
    assert load_shadr(GRAV / FILES["mars"]).j(2) == pytest.approx(1.9588e-3, rel=2e-3)


def test_truncating_the_big_file_equals_loading_the_degree():
    big, cut = load_shadr(GRAV / FILES["earth"]), load_shadr(GRAV / FILES["earth"], degree=8)
    small = big.truncated(8)
    for a in ("c", "s", "sigma_c", "sigma_s"):
        np.testing.assert_array_equal(getattr(small, a), getattr(cut, a))
    assert cut.degree == 8 and cut.c.shape == (9, 9)
    with pytest.raises(ValueError, match="holds 8"):
        load_shadr(GRAV / FILES["moon"], degree=9)
    with pytest.raises(ValueError, match="holds 8"):
        cut.truncated(9)


def test_the_row_order_does_not_matter(tmp_path):
    lines = (GRAV / FILES["mars"]).read_text().splitlines()
    head, rows = lines[0], lines[1:]
    random.Random(3).shuffle(rows)
    f = tmp_path / "shuffled.tab"
    f.write_text("\n".join([head] + rows))
    a, b = load_shadr(GRAV / FILES["mars"]), load_shadr(f)
    np.testing.assert_array_equal(a.c, b.c)
    np.testing.assert_array_equal(a.s, b.s)


def test_a_bad_file_is_refused_with_a_reason(tmp_path):
    lines = (GRAV / FILES["mars"]).read_text().splitlines()
    dup = tmp_path / "dup.tab"
    dup.write_text("\n".join(lines + [lines[5]]))
    with pytest.raises(ValueError, match="twice"):
        load_shadr(dup)
    gap = tmp_path / "gap.tab"
    gap.write_text("\n".join(l for l in lines if not l.strip().startswith("5,    3")))
    with pytest.raises(ValueError, match="n=5, m=3 is missing"):
        load_shadr(gap)
    unnorm = tmp_path / "unnorm.tab"
    parts = lines[0].split(",")
    parts[5] = " 0"                                                                   # the normalisation flag
    unnorm.write_text(",".join(parts) + "\n" + "\n".join(lines[1:]))
    with pytest.raises(ValueError):
        load_shadr(unnorm)
    junk = tmp_path / "junk.tab"
    junk.write_text("not a gravity field\n")
    with pytest.raises(ValueError, match="not a SHADR file"):
        load_shadr(junk)


def test_the_normalisation_factors():
    N = normalisation(4)
    assert N[0, 0] == 1.0 and N[2, 0] == pytest.approx(math.sqrt(5)) and N[2, 2] == pytest.approx(math.sqrt(10.0 / 24.0))
    assert N[3, 1] == pytest.approx(math.sqrt(2 * 7 * math.factorial(2) / math.factorial(4)))


# ------------------------------------------------------------------------------------------------------------------------------ physics
def test_degree_zero_is_the_point_mass(field8):
    f = field8.truncated(0)
    for r in random_points(f.radius_km, 4):
        a = np.asarray(f.acceleration(r))
        np.testing.assert_allclose(a, -f.gm_km3s2 * r / np.linalg.norm(r) ** 3, rtol=1e-14, atol=0)


def test_j2_equals_its_closed_form(field8):
    only_c20 = GravityField("j2", field8.radius_km, field8.gm_km3s2, 0.0, 2, 2, np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3)))
    only_c20.c[0, 0], only_c20.c[2, 0] = 1.0, field8.c[2, 0]
    J2, mu, R = field8.j(2), field8.gm_km3s2, field8.radius_km
    for r in random_points(R, 5, seed=2):
        x, y, z = r
        d = np.linalg.norm(r)
        k = 1.5 * J2 * (R / d) ** 2
        expect = -mu * r / d ** 3 + np.array([-mu * x / d ** 3 * k * (1 - 5 * z * z / d / d), -mu * y / d ** 3 * k * (1 - 5 * z * z / d / d),
                                               -mu * z / d ** 3 * k * (3 - 5 * z * z / d / d)])
        np.testing.assert_allclose(np.asarray(only_c20.acceleration(r)), expect, rtol=1e-12, atol=0)
        # min_degree=2 returns exactly the perturbation
        np.testing.assert_allclose(np.asarray(only_c20.acceleration(r, min_degree=2)), expect + mu * r / d ** 3, rtol=1e-9, atol=1e-18)


def test_the_acceleration_is_the_gradient_of_the_potential(field8):
    C, S = (jnp.asarray(a) for a in field8.unnormalised())
    grad = jax.grad(potential)
    for r in random_points(field8.radius_km, 5, seed=4):
        a = np.asarray(acceleration(r, field8.gm_km3s2, field8.radius_km, C, S))
        g = np.asarray(grad(jnp.asarray(r), field8.gm_km3s2, field8.radius_km, C, S))
        np.testing.assert_allclose(a, g, rtol=1e-11, atol=1e-16 * np.abs(a).max())


def independent_potential(f: GravityField, r, min_degree=0):
    """The potential from the textbook sum with scipy's associated Legendre functions (Condon-Shortley phase removed), normalised coefficients."""
    x, y, z = r
    d = math.sqrt(x * x + y * y + z * z)
    sin_phi, lam = z / d, math.atan2(y, x)
    N = normalisation(f.degree)
    u = 0.0
    for n in range(min_degree, f.degree + 1):
        for m in range(n + 1):
            p = lpmv(m, n, sin_phi) * (-1) ** m * N[n, m]                           # normalised associated Legendre function
            u += (f.radius_km / d) ** n * p * (f.c[n, m] * math.cos(m * lam) + f.s[n, m] * math.sin(m * lam))
    return f.gm_km3s2 / d * u


def test_the_potential_equals_an_independent_legendre_sum(field8):
    # the coefficients of the files are normalised, so the independent sum uses the normalised Legendre functions directly
    for r in random_points(field8.radius_km, 6, seed=5):
        np.testing.assert_allclose(float(field8.potential(r)), independent_potential(field8, r), rtol=1e-12)


def test_the_acceleration_equals_the_finite_difference_of_the_independent_potential(field8):
    for r in random_points(field8.radius_km, 3, seed=6):
        h = 1e-4 * field8.radius_km
        fd = np.array([(independent_potential(field8, r + h * e) - independent_potential(field8, r - h * e)) / (2 * h) for e in np.eye(3)])
        np.testing.assert_allclose(np.asarray(field8.acceleration(r)), fd, rtol=1e-6)


def test_the_gravity_gradient_is_traceless_outside_the_body(field8):
    """Laplace's equation: the trace of d a / d r is zero (relative to the central term's gradient scale)."""
    jac = jax.jacfwd(lambda r: field8.acceleration(r))
    for r in random_points(field8.radius_km, 4, seed=7):
        J = np.asarray(jac(jnp.asarray(r)))
        np.testing.assert_allclose(np.trace(J), 0.0, atol=1e-11 * np.abs(J).max())
        np.testing.assert_allclose(J, J.T, rtol=1e-9, atol=1e-11 * np.abs(J).max())      # a gradient field has a symmetric Jacobian


def test_a_zonal_field_is_symmetric_about_the_pole():
    f = load_shadr(GRAV / FILES["earth"], degree=8)
    zonal = GravityField("zonal", f.radius_km, f.gm_km3s2, 0.0, 8, 8, np.diag(np.diag(np.zeros((9, 9)))) + np.where(np.arange(9)[None, :] == 0, f.c, 0.0),
                         np.zeros((9, 9)), np.zeros((9, 9)), np.zeros((9, 9)))
    r = np.array([9000.0, -3000.0, 5000.0])
    a0 = np.asarray(zonal.acceleration(r))
    for angle in (0.7, 2.1, -1.3):
        c, s = math.cos(angle), math.sin(angle)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        np.testing.assert_allclose(np.asarray(zonal.acceleration(R @ r)), R @ a0, rtol=1e-12)


def test_the_poles_are_regular(field8):
    for z in (1.0, -1.0):
        r = np.array([0.0, 0.0, z * 4 * field8.radius_km])
        a = np.asarray(field8.acceleration(r))
        assert np.isfinite(a).all()
        g = np.asarray(jax.grad(lambda q: field8.potential(q))(jnp.asarray(r)))
        np.testing.assert_allclose(a, g, rtol=1e-11, atol=1e-16 * np.abs(a).max())
        near = np.asarray(field8.acceleration(r + np.array([1e-7, 1e-7, 0.0])))
        np.testing.assert_allclose(near, a, rtol=0, atol=1e-9 * np.abs(a).max())     # the horizontal parts change linearly with the offset


def test_jit_vmap_and_a_batch_equal_the_single_evaluations(field8):
    pts = random_points(field8.radius_km, 64, seed=8)
    C, S = (jnp.asarray(a) for a in field8.unnormalised())
    one = jax.jit(lambda r: acceleration(r, field8.gm_km3s2, field8.radius_km, C, S))
    many = jax.jit(jax.vmap(lambda r: acceleration(r, field8.gm_km3s2, field8.radius_km, C, S)))
    batch = np.asarray(many(jnp.asarray(pts)))
    assert batch.shape == (64, 3)
    for r, b in zip(pts[:8], batch[:8]):
        np.testing.assert_allclose(np.asarray(one(jnp.asarray(r))), b, rtol=1e-13)
