# Orientation (phase 2)

```python
from orbprop.orientation import iau_model

moon = iau_model("moon")               # "earth", "moon", "mars"
R = moon.rotation(t_tdb_s)             # (..., 3, 3): ICRF axes -> body-fixed axes, t in TDB seconds past J2000
r_fixed = R @ r_icrf                   # feed to the harmonic gravity field of the same body
pole = moon.pole(t_tdb_s)              # unit vector of the north pole in ICRF axes
```

**Model.** Pole right ascension and declination and the prime meridian W, as polynomials plus trigonometric terms (the IAU report), rotation
`R3(W) R1(90 deg - dec) R3(90 deg + ra)` as in SPICE. Everything is `jit`, `vmap` and `grad` friendly; the rotation matrices of a whole step grid are
one batched call (they join the hoisted table of phase 3).

**Constants** are copied from NAIF's `pck00011.tpc` (read on the web, not typed from memory): Earth, the IAU polynomials (no nutation, polar motion or
UT1-TT); Moon, the IAU 2009 series with its 13 libration arguments; Mars, the IAU 2015 model.

**Checks** (`tests/test_orientation.py`, no SPICE needed): proper rotation, pole equals the third row; the Moon series equals the per-day form
of the report; spin rates (Earth 7.2921158e-5 rad/s, lunar month 27.32166 d, Mars day 88642.66 s). Against the DE440 ephemeris, independently:

| Check | Result |
|---|---|
| Earth pole to ecliptic normal (obliquity) | 23.43 to 23.44 degrees |
| Mars pole to orbit normal | 25.19 to 25.20 degrees (obliquity 25.19) |
| Moon pole to ecliptic normal | 1.51 to 1.55 degrees (1.54) |
| Earth seen from the Moon: longitude, latitude | maxima 7.99 and 6.86 degrees (optical libration 7.9 and 6.7), means -0.07 and -0.08 degrees |
| Earth W + 90 degrees against the Earth rotation angle | -0.3 to -0.15 degrees: the UT1-TT offset (about 64 s) that the simple model leaves out |

**Limits.** The Earth model is good to a fraction of a degree: enough for an 8x8 field at high altitude, not for near-Earth work. The lunar series is
the IAU low-precision libration (arcminute level against the DE libration angles, which could replace it later). A gravity field is defined in the frame
of the orientation used when it was fitted: the Mars file's frame is not recorded and may use an older IAU Mars model (the 2015 model moved the Mars
pole by about 0.2 degrees), and the Moon file's frame (mean Earth or principal axis) is not recorded either.
