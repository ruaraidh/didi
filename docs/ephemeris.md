# Ephemeris (phase 3)

Positions and velocities of the Sun, planets, Earth and Moon from DE440 Chebyshev coefficients (2000-01-01 to 2100-01-01, `didi/data/de440_2000_2100.npz`).

## Use

```python
from didi.ephemeris import Ephemeris, build_table, body_gm
eph = Ephemeris.load()
eph.position("moon", t)      # km, ICRF axes, w.r.t. the solar-system barycentre; t = TDB s past J2000, any shape
eph.state("moon", t)         # (..., 6), velocity = exact derivative of the series
eph.positions(("sun", "earth", "moon"), t)      # (..., 3, 3)
body_gm("earth")             # km^3/s^2 (DE431 file)
```

Bodies: sun, emb, mercury, venus, earth, moon (sums of the SPK segments, e.g. earth = (0,3)+(3,399)); mars, jupiter, saturn, uranus, neptune, pluto
are the **system barycentres** (the short kernels carry no planet-centre segment), so use the system GM for them (`body_gm` does).

## How it works

A segment is `(records, 3, n_coef)`. The record index comes from integer arithmetic on `t` (a gather, clipped to the window), the series is summed by
Clenshaw's recurrence, the velocity is `sum c_k k U_{k-1}(u) * 2/intlen`. Coefficients are a pytree argument of `jit`, not compiled-in constants.
Outside the window a compiled function extends the end records silently; `check_range` guards Python code and `build_table` calls it.

## The hoisted table

`build_table(eph, bodies, t_start, h, n_steps, c, orientation=...)` evaluates the bodies and the IAU rotations at `t_start + (k + c_s) h` for every step
`k` and RK stage `s`. The integrator (phase 5) reads it by index, so the ephemeris cost is paid once for the whole ensemble.

## Accuracy and speed

| check | result |
|---|---|
| JAX vs NumPy `chebval` | <= 3e-8 km |
| vs `jplephem` on `de440.bsp` | < 1 m (reference epoch resolution ~1 cm) |
| velocity vs `jacfwd` of position | 1e-12 km/s |
| 6 bodies x 1e5 epochs (CPU, jit) | ~23 ms |

## Extra bodies from an OEM file (asteroids, spacecraft)

    from didi.ephemeris import Ephemeris, add_oem_body, with_apophis
    eph = with_apophis()                                   # DE440 + Apophis from the shipped segment
    eph.state("apophis", t)                                # km, km/s, relative to the barycentre like every other body
    eph, report = add_oem_body(Ephemeris.load(), "target.oem", "target", t_end=...)    # any Sun- (or other body-) centred EME2000/TDB OEM

`Ephemeris.with_segment(name, segment, centre)` adds a body as a Chebyshev segment relative to a body of the ephemeris; everything that takes body names
(third bodies, event functions such as `event_distance("apophis", r)`, `output_frame`) then accepts it. `fit_segment` fits the records by least squares through the
positions and velocities of the OEM epochs (`tools/oem_to_segment.py` does it from the command line); the report gives the residuals at the epochs and the jumps between records.
The added body changes the ephemeris pytree structure, so kernels compile once for it (once, the first time the new structure is used).

**Apophis.** The shipped segment (`didi/data/apophis_2020_2029.npz`, 640 kB, 2-day records of 16 coefficients) is a fit of the JPL solution in `apophis.oem` (2020-2035, 3-hour
steps, Hermite degree 15). It reproduces the OEM epochs to 6 cm and 1 um/s, with 1.6 cm jumps between records; between the epochs it agrees with the file's own degree-15 Hermite
interpolation to 2 mm. It **ends on 2029-04-11**: on 2029-04-13 Apophis passes 38,000 km from the Earth and the heliocentric path bends within about 1.5 h, which 3-hour samples do not resolve
(the 2-day records through the encounter are wrong by up to 1200 km). `check_range` rejects epochs after the end. The OEM carries no GM for Apophis; it is not a gravitating body here.
The spacecraft OEM `examples/data/spacecraft.oem` ends 141 km from this Apophis with a relative speed of 1 mm/s, a check of the file and of the fit.
