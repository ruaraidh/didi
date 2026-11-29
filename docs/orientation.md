# Orientation (phase 2)

```python
from didi.orientation import iau_model

moon = iau_model("moon")               # "earth", "moon", "mars"
R = moon.rotation(t_tdb_s)             # (..., 3, 3): ICRF axes -> body-fixed axes, t in TDB seconds past J2000
r_fixed = R @ r_icrf                   # feed to the harmonic gravity field of the same body
pole = moon.pole(t_tdb_s)              # unit vector of the north pole in ICRF axes
```

**Model.** Pole right ascension and declination and the prime meridian W, rotation `R3(W) R1(90 deg - dec) R3(90 deg + ra)` as in SPICE. Moon and
Mars: polynomials plus trigonometric terms (the IAU report). Earth (`didi/orientation/earth.py`): the mean equator and Greenwich meridian of
date, `R3(GMST) P` with the IAU 1976 precession P and GMST = ERA(UT1) + the IAU 2006 polynomial, UT1 = UTC from the leap-second table of
`didi/timescales.py`; in the same form, ra = -zeta, dec = 90 deg - theta, W = GMST - z - 90 deg. Everything is `jit`, `vmap` and `grad` friendly; the rotation matrices of a whole step grid are
one batched call (they join the hoisted table of phase 3).

**Constants** are copied from NAIF's `pck00011.tpc` (read on the web, not typed from memory) for Moon and Mars: Moon, the IAU 2009 series with its 13 libration arguments; Mars, the IAU 2015 model.

**Checks** (`tests/test_orientation.py`, no SPICE needed): proper rotation, pole equals the third row; the Moon series equals the per-day form
of the report; spin rates (Earth 7.2921158e-5 rad/s, lunar month 27.32166 d, Mars day 88642.66 s). Against the DE440 ephemeris, independently:

| Check | Result |
|---|---|
| Earth pole to ecliptic normal (obliquity) | 23.43 to 23.44 degrees |
| Mars pole to orbit normal | 25.19 to 25.20 degrees (obliquity 25.19) |
| Moon pole to ecliptic normal | 1.51 to 1.55 degrees (1.54) |
| Earth seen from the Moon: longitude, latitude | maxima 7.99 and 6.86 degrees (optical libration 7.9 and 6.7), means -0.07 and -0.08 degrees |
| Earth W + 90 degrees against the Earth rotation angle at UT1 = TT, precession terms taken out | -(TT - UT1) times the rate: 64.184 to 69.184 s with the leap seconds |

**Earth checks** (`tests/test_earth_rotation.py`): the precession matrix equals SOFA's `iauPmat76` test value to 1e-16, the rotation angle
`iauEra00`'s to 2e-12 rad; the whole rotation equals R3(GMST 1982) P to 0.3 arcsec over 2000-2100 (the two GMST expressions differ by that, as T^2);
TDB - UTC is 32.184 s plus the leap seconds at dates on both sides of a step.

**Limits.** The Earth model leaves out nutation (up to 17 arcsec in longitude, 9 in obliquity), UT1 - UTC (below 0.9 s) and polar motion: up to about
0.005 degrees, 0.5 km at the surface, by the published amplitudes of those terms (not measured: no reference with nutation here). The IAU polynomials it replaced (pck00011) were 0.3 degrees off at J2000 and 0.9 in 2040. A modern model
(IAU 2006/2000A with tabulated EOP) is a later step. The lunar series is
the IAU low-precision libration (arcminute level against the DE libration angles, which could replace it later). A gravity field is defined in the frame
of the orientation used when it was fitted: the Mars file's frame is not recorded and may use an older IAU Mars model (the 2015 model moved the Mars
pole by about 0.2 degrees), and the Moon file's frame (mean Earth or principal axis) is not recorded either.
