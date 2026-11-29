"""The Earth's orientation: the IERS Earth rotation angle and the IAU 1976 precession, with UT1 taken as UTC (no nutation, no polar motion).

    m = MODELS["earth"]                 # an EarthModel; the same interface as the IAU models of didi.orientation.iau
    R = m.rotation(t_tdb_s)             # (..., 3, 3): ICRF axes -> Earth-fixed axes

The Earth-fixed axes are those of the mean equator and the Greenwich meridian of date:
    x_earth = R3(GMST) P x_icrf,   P = R3(-z) R2(theta) R3(-zeta)          (IAU 1976 precession, Lieske et al. 1977)
    GMST = ERA(UT1) + (0.014506 + 4612.156534 T + 1.3915817 T^2 - 0.00000044 T^3 - 0.000029956 T^4) arcsec      (IERS Conventions 2010, 5.32)
    ERA = 2 pi (0.7790572732640 + 1.00273781191135448 Du), Du = UT1 days past 2000-01-01 12:00 UT1
with T the Julian centuries of TDB past J2000 (TT and TDB differ by under 2 ms) and UT1 from `didi.timescales` (UT1 = UTC, leap seconds of the
IERS table). In the form of the IAU models (`M = R3(W) R1(90 deg - dec) R3(90 deg + ra)`, the same matrix exactly):
    ra = -zeta,   dec = 90 deg - theta,   W = GMST - z - 90 deg.

Accuracy: nutation is left out (up to 17 arcsec in longitude and 9 arcsec in obliquity, so about 0.005 deg, 0.5 km at the surface) and so are
UT1 - UTC (below 0.9 s, 0.004 deg) and polar motion (about 0.3 arcsec); the IAU 1976 precession is within 0.3 arcsec per century of IAU 2006. In
all up to about 0.005 deg by the published amplitudes of the terms left out (not measured here: didi has no reference with nutation). Measured
(tests/test_earth_rotation.py): the precession equals SOFA's iauPmat76, the rotation angle iauEra00, and the whole rotation R3(GMST 1982) P
to 0.3 arcsec over 2000-2100. The IAU WGCCRE expressions this model replaces (pck00011, polynomials only) were off by 0.3 deg at J2000 and
0.9 deg in 2040, mostly UT1 - TT.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from ..constants import DAY_S, JULIAN_YEAR_S
from ..timescales import tdb_minus_utc

CENTURY_S = 100.0 * JULIAN_YEAR_S
ARCSEC = np.pi / (180.0 * 3600.0)
ERA_RATE = 2.0 * np.pi * 1.00273781191135448 / DAY_S          # rad/s of UT1
ERA_0 = 2.0 * np.pi * 0.7790572732640                          # rad


def precession_angles(T):
    """IAU 1976 precession angles (zeta, z, theta) [rad] at `T` Julian centuries of TDB past J2000."""
    zeta = (2306.2181 + (0.30188 + 0.017998 * T) * T) * T * ARCSEC
    z = (2306.2181 + (1.09468 + 0.018203 * T) * T) * T * ARCSEC
    theta = (2004.3109 - (0.42665 + 0.041833 * T) * T) * T * ARCSEC
    return zeta, z, theta


def gmst_minus_era(T):
    """GMST - ERA [rad] (IERS Conventions 2010, eq. 5.32) at `T` Julian centuries of TDB past J2000."""
    return (0.014506 + (4612.156534 + (1.3915817 + (-0.00000044 - 0.000029956 * T) * T) * T) * T) * ARCSEC


class EarthModel:
    """The Earth's orientation with the interface of `didi.orientation.iau.IauModel`: `angles`, `rotation`, `pole`, `spin_rate`, and for the
    DBE-P environment `constants()` and `angles_with(t, ra0, dec0, W0, rate)` (the constant terms of the pole and the constant and linear terms
    of W replaced by parameters; their defaults give the model exactly)."""
    name = "earth"
    source = "IERS Earth rotation angle and IAU 2006 GMST, IAU 1976 precession, UT1 = UTC (didi.timescales), no nutation"

    def constants(self):
        """(ra0, dec0, W0, rate) [rad, rad, rad, rad/s]: W = W0 + rate t + (UT1 - TDB, precession terms)."""
        return 0.0, np.pi / 2, float((ERA_0 - np.pi / 2) % (2.0 * np.pi)), float(ERA_RATE)

    def angles_with(self, t, ra0, dec0, w0, rate):
        t = jnp.asarray(t, jnp.float64)
        T = t / CENTURY_S
        zeta, z, theta = precession_angles(T)
        # ERA(UT1) - 90 deg = W0 + rate t - rate (TDB - UT1): written so, the large term rate t is formed once
        w = w0 + rate * t - ERA_RATE * tdb_minus_utc(t) + gmst_minus_era(T) - z
        return ra0 - zeta, dec0 - theta, w

    def angles(self, t):
        """(ra, dec, W) in radians at `t` [s past J2000 TDB] (scalar or array)."""
        return self.angles_with(t, *self.constants())

    def rotation(self, t):
        """Rotation matrix (..., 3, 3) from ICRF axes to the Earth-fixed axes: x_earth = R x_icrf."""
        from .iau import _rotation
        return _rotation(*self.angles(t))

    def pole(self, t):
        """Unit vector of the north pole (the mean pole of date) in ICRF axes (..., 3)."""
        ra, dec, _ = self.angles(t)
        return jnp.stack([jnp.cos(dec) * jnp.cos(ra), jnp.cos(dec) * jnp.sin(ra), jnp.sin(dec)], -1)

    @property
    def spin_rate(self) -> float:
        """Nominal rotation rate [rad/s] (the rate of the Earth rotation angle in UT1)."""
        return float(ERA_RATE)
