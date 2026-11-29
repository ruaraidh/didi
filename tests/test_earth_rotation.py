"""The Earth's orientation (`didi.orientation.earth`) and the time scales it needs (`didi.timescales`).

Independent references: the SOFA test values of iauPmat76 and iauEra00 (t_sofa_c.c), the IAU 1982 GMST formula (Aoki et al. 1982, a different
expression of the same rotation), the IERS leap seconds at known dates, and the matrix built straight from the Lieske angles."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from didi.constants import DAY_S
from didi.orientation import iau_model
from didi.orientation.earth import CENTURY_S, ERA_0, ERA_RATE, precession_angles
from didi.timescales import LEAP_SECONDS, tdb_minus_tt, tdb_minus_utc, ut1_seconds, utc_to_tdb

EARTH = iau_model("earth")
MJD0 = 2400000.5 - 2451545.0            # MJD 0 in days past J2000


def r3(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def r2(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])


def utc_s(y, mo, d, h=0, mi=0, s=0.0):
    """UTC seconds past 2000-01-01 12:00 UTC of a calendar date (86400 s per day)."""
    a = (14 - mo) // 12
    yy, mm = y + 4800 - a, mo + 12 * a - 3
    jd = d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045 - 0.5
    return (jd - 2451545.0) * DAY_S + h * 3600.0 + mi * 60.0 + s


# -------------------------------------------------------------------------------------------------------------------- time scales
@pytest.mark.parametrize("date,dat", [((2000, 1, 1, 12), 32), ((2016, 12, 31, 23, 59, 59.0), 36), ((2017, 1, 1), 37), ((2012, 6, 30, 12), 34),
                                      ((2012, 7, 1, 0, 0, 1.0), 35), ((2035, 1, 1), 37)])
def test_tdb_minus_utc_is_32184_ms_plus_the_leap_seconds(date, dat):
    tdb = float(utc_to_tdb(utc_s(*date)))
    assert float(tdb_minus_utc(tdb)) == pytest.approx(32.184 + dat + float(tdb_minus_tt(tdb)), abs=1e-9)
    assert abs(float(tdb_minus_tt(tdb))) < 1.7e-3
    assert float(ut1_seconds(tdb)) == pytest.approx(utc_s(*date), abs=1e-6)          # UT1 = UTC: the inverse of utc_to_tdb


def test_the_table_ends_at_37_s_in_2017_and_tdb_minus_tt_has_its_annual_amplitude():
    assert LEAP_SECONDS[-1] == ((2017, 1, 1), 37) and LEAP_SECONDS[0] == ((1972, 1, 1), 10) and len(LEAP_SECONDS) == 28
    t = np.linspace(0.0, 365.25 * DAY_S, 2000)
    d = np.asarray(tdb_minus_tt(t))
    assert d.max() == pytest.approx(1.671e-3, abs=2e-5) and d.min() == pytest.approx(-1.671e-3, abs=2e-5)


# -------------------------------------------------------------------------------------------------------------------- the rotation
def test_precession_is_sofa_pmat76():
    """iauPmat76(2400000.5, 50123.9999), t_sofa_c.c."""
    zeta, z, theta = precession_angles((MJD0 + 50123.9999) / 36525.0)
    P = r3(-z) @ r2(theta) @ r3(-zeta)
    sofa = np.array([[0.9999995504328350733, 0.8696632209480960785e-3, 0.3779153474959888345e-3],
                     [-0.8696632209485112192e-3, 0.9999996218428560614, -0.1643284776111886407e-6],
                     [-0.3779153474950335077e-3, -0.1643306746147366896e-6, 0.9999999285899790119]])
    assert np.max(np.abs(P - sofa)) < 1e-14


def test_the_rotation_angle_is_sofa_era00():
    """iauEra00(2400000.5, 54388.0) = 0.4022837240028158102 rad, t_sofa_c.c."""
    era = (ERA_0 + ERA_RATE * (MJD0 + 54388.0) * DAY_S) % (2.0 * math.pi)
    assert era == pytest.approx(0.4022837240028158102, abs=1e-11)


@pytest.mark.parametrize("t", [0.0, 3.1e8, 9.5e8, 1.26e9, 2.9e9, 3.15e9])
def test_the_iau_form_is_gmst_times_precession(t):
    """M = R3(W) R1(90 - dec) R3(90 + ra) equals R3(GMST) P, with GMST from the IAU 1982 formula at UT1 = UTC (Aoki et al.: it differs from
    the ERA-based GMST by under 0.3 arcsec over 2000-2100, growing as T^2) and P from the Lieske angles."""
    ut1_days = (t - float(tdb_minus_utc(t))) / DAY_S
    Tu = ut1_days / 36525.0
    gmst82 = math.radians((280.46061837 + 360.98564736629 * ut1_days + 0.000387933 * Tu ** 2 - Tu ** 3 / 38710000.0) % 360.0)
    zeta, z, theta = precession_angles(t / CENTURY_S)
    expect = r3(gmst82) @ r3(-z) @ r2(theta) @ r3(-zeta)
    assert np.max(np.abs(np.asarray(EARTH.rotation(t)) - expect)) < 0.3 * math.pi / 648000.0


def test_differentiable_and_jittable():
    t = jnp.asarray([4.0e8, 1.1e9])
    R = np.asarray(jax.jit(EARTH.rotation)(t))
    for k in range(2):
        np.testing.assert_allclose(np.asarray(EARTH.rotation(float(t[k]))), R[k], atol=1e-14)
    dw = jax.grad(lambda x: EARTH.angles(x)[2])(1.0e9)
    assert float(dw) == pytest.approx(ERA_RATE * (1.0 + 0.0) + 4612.156534 / 3600 * math.pi / 180 / CENTURY_S
                                      - 2306.2181 / 3600 * math.pi / 180 / CENTURY_S, rel=1e-6)
