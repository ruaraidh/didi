"""Phase 2: the orientation of Earth, Moon and Mars (the Earth's own tests, with external reference values, are in test_earth_rotation.py).

There is no SPICE here, so besides algebra the models are checked against physics that the DE440 ephemeris gives independently: the obliquity of the
Earth and of Mars (angle between the pole and the orbit normal), the tilt of the lunar pole to the ecliptic, and the direction of the Earth seen
from the Moon (the libration: longitude and latitude stay within about 8 and 7 degrees, with zero mean)."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from didi.constants import DAY_S
from didi.orientation import iau_model
from didi.timescales import tdb_minus_tt

import ephemeris_np as eph

BODIES = ("earth", "moon", "mars")
CENTURY_DAYS = 36525.0


def times(n, seed=0, span_years=99.5):
    return np.sort(np.random.default_rng(seed).uniform(0.0, span_years * 365.25 * DAY_S, n))


# ------------------------------------------------------------------------------------------------------------------------- algebra
@pytest.mark.parametrize("body", BODIES)
def test_the_rotation_is_a_proper_rotation(body):
    R = np.asarray(iau_model(body).rotation(times(200)))
    assert R.shape == (200, 3, 3)
    np.testing.assert_allclose(R @ np.swapaxes(R, 1, 2), np.broadcast_to(np.eye(3), R.shape), atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(R), 1.0, atol=1e-14)


@pytest.mark.parametrize("body", BODIES)
def test_the_third_row_is_the_pole(body):
    m, t = iau_model(body), times(50, seed=1)
    np.testing.assert_allclose(np.asarray(m.rotation(t))[:, 2, :], np.asarray(m.pole(t)), atol=1e-15)


@pytest.mark.parametrize("body", BODIES)
def test_scalar_batch_and_jit_agree(body):
    m, t = iau_model(body), times(8, seed=2)
    batch = np.asarray(jax.jit(m.rotation)(jnp.asarray(t)))
    for k in range(8):
        np.testing.assert_allclose(np.asarray(m.rotation(float(t[k]))), batch[k], atol=1e-15)


def test_earth_at_j2000_is_the_mean_pole_and_the_rotation_angle():
    """At J2000 the mean pole of date is the ICRF z axis; W + 90 deg is the Earth rotation angle at UT1 = TDB - 64.184 s - (TDB - TT) (UT1 = UTC)."""
    ra, dec, w = (math.degrees(float(x)) for x in iau_model("earth").angles(0.0))
    assert (ra, dec) == (0.0, 90.0)
    era = math.degrees(2 * math.pi * (0.7790572732640 + 1.00273781191135448 * (-64.184 - float(tdb_minus_tt(0.0))) / DAY_S)) % 360.0
    assert ((w + 90.0 - era) + 180.0) % 360.0 - 180.0 == pytest.approx(0.014506 / 3600.0, abs=2e-7)


def test_the_moon_series_equals_the_per_day_form_of_the_report():
    """The report gives the arguments E1..E13 per day; the constants are stored per century. Evaluate the series straight from the per-day form."""
    E0 = (125.045, 250.089, 260.008, 176.625, 357.529, 311.589, 134.963, 276.617, 34.226, 15.134, 119.743, 239.961, 25.053)
    ED = (-0.0529921, -0.1059842, 13.0120009, 13.3407154, 0.9856003, 26.4057084, 13.0649930, 0.3287146, 1.7484877, -0.1589763, 0.0036096, 0.1643573, 12.9590088)
    s = lambda k, d: math.sin(math.radians(E0[k - 1] + ED[k - 1] * d))
    c = lambda k, d: math.cos(math.radians(E0[k - 1] + ED[k - 1] * d))
    m = iau_model("moon")
    for t in times(25, seed=3):
        d = t / DAY_S
        T = d / CENTURY_DAYS
        ra = 269.9949 + 0.0031 * T - 3.8787 * s(1, d) - 0.1204 * s(2, d) + 0.0700 * s(3, d) - 0.0172 * s(4, d) + 0.0072 * s(6, d) - 0.0052 * s(10, d) + 0.0043 * s(13, d)
        dec = (66.5392 + 0.0130 * T + 1.5419 * c(1, d) + 0.0239 * c(2, d) - 0.0278 * c(3, d) + 0.0068 * c(4, d) - 0.0029 * c(6, d) + 0.0009 * c(7, d)
               + 0.0008 * c(10, d) - 0.0009 * c(13, d))
        w = (38.3213 + 13.17635815 * d - 1.4e-12 * d * d + 3.5610 * s(1, d) + 0.1208 * s(2, d) - 0.0642 * s(3, d) + 0.0158 * s(4, d) + 0.0252 * s(5, d)
             - 0.0066 * s(6, d) - 0.0047 * s(7, d) - 0.0046 * s(8, d) + 0.0028 * s(9, d) + 0.0052 * s(10, d) + 0.0040 * s(11, d) + 0.0019 * s(12, d) - 0.0044 * s(13, d))
        got = [math.degrees(float(x)) for x in m.angles(t)]
        # the per-day rates are rounded to 1e-7 deg/day in the report: allow 1e-7 deg/day * d of drift in the arguments
        assert got[0] == pytest.approx(ra, abs=2e-3) and got[1] == pytest.approx(dec, abs=2e-3) and got[2] == pytest.approx(w, abs=2e-3)
        assert abs(((got[2] - w) + 180) % 360 - 180) < 2e-3


def test_the_spin_rates_are_those_of_the_bodies():
    assert iau_model("earth").spin_rate == pytest.approx(7.2921158e-5, rel=1e-7)
    assert 2 * math.pi / iau_model("moon").spin_rate / DAY_S == pytest.approx(27.321662, abs=1e-5)             # sidereal month [days]
    assert 2 * math.pi / iau_model("mars").spin_rate == pytest.approx(88642.66, abs=0.1)                       # sidereal day [s]


def test_an_unknown_body_is_refused_with_the_list():
    with pytest.raises(ValueError, match="earth.*mars.*moon"):
        iau_model("venus")


# ------------------------------------------------------------------------------------------------------------------------- physics
def era_deg(t):
    """Earth rotation angle (IAU 2000) for UT1 = TT, degrees."""
    return 360.0 * ((0.7790572732640 + 1.00273781191135448 * (t / DAY_S)) % 1.0)


def test_the_earth_prime_meridian_is_the_rotation_angle_with_ut1_minus_tt():
    """W + 90 deg = ERA(UT1) + (GMST - ERA) - z: with the precession terms taken out, W + 90 deg - ERA(TT) is -(TT - UT1) times the rotation rate,
    TT - UT1 = 32.184 s + the leap seconds, 64.184 to 69.184 s over 2000-2040 (0.27 to 0.29 deg, which the IAU polynomials left out)."""
    from didi.orientation.earth import CENTURY_S, gmst_minus_era, precession_angles
    m = iau_model("earth")
    t = times(100, seed=4, span_years=40.0)
    w = np.degrees(np.asarray(m.angles(t)[2]))
    T = t / CENTURY_S
    prec = np.degrees(np.asarray(gmst_minus_era(T)) - np.asarray(precession_angles(T)[1]))
    diff = ((w + 90.0 - era_deg(t) - prec) + 180.0) % 360.0 - 180.0
    rate = 360.0 * 1.00273781191135448 / DAY_S                                 # deg/s
    assert np.all(diff < -64.18 * rate + 1e-6) and np.all(diff > -69.19 * rate - 1e-6)
    assert np.any(diff < -69.0 * rate) and np.any(diff > -65.0 * rate)         # both ends of the leap-second table are visited


def orbit_normal(name, t0, n, step=5 * DAY_S):
    ts = t0 + np.arange(n) * step
    r = eph.body(name, ts) - eph.body("sun", ts)
    h = np.cross(r[:-1], r[1:]).sum(axis=0)
    return h / np.linalg.norm(h)


def pole_angle_deg(body, orbit, t0, n):
    return math.degrees(math.acos(float(orbit_normal(orbit, t0, n) @ np.asarray(iau_model(body).pole(t0)))))


def test_the_obliquities_of_earth_and_mars_and_the_tilt_of_the_moon_come_out_of_the_ephemeris():
    starts = np.random.default_rng(5).uniform(0.0, 36000 * DAY_S, 6)
    for t0 in starts:
        assert pole_angle_deg("earth", "emb", t0, 75) == pytest.approx(23.435, abs=0.03)        # obliquity of the ecliptic
        assert pole_angle_deg("mars", "mars", t0, 150) == pytest.approx(25.19, abs=0.05)        # obliquity of Mars
        assert pole_angle_deg("moon", "emb", t0, 75) == pytest.approx(1.5424, abs=0.05)         # lunar pole to the ecliptic normal


def test_the_earth_seen_from_the_moon_librates_within_its_known_range_around_zero():
    """In the mean Earth frame the sub-Earth point stays within about 8 degrees of longitude and 7 of latitude (optical libration, 7.9 and 6.7) with zero mean."""
    t = times(2500, seed=6)
    R = np.asarray(iau_model("moon").rotation(t))
    v = np.einsum("nij,nj->ni", R, eph.body("earth", t) - eph.body("moon", t))
    lon = np.degrees(np.arctan2(v[:, 1], v[:, 0]))
    lat = np.degrees(np.arcsin(v[:, 2] / np.linalg.norm(v, axis=1)))
    assert np.abs(lon).max() < 8.3 and np.abs(lon).max() > 7.5
    assert np.abs(lat).max() < 7.0 and np.abs(lat).max() > 6.3
    assert abs(lon.mean()) < 0.25 and abs(lat.mean()) < 0.25
