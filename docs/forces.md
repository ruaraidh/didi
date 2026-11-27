# Forces (phase 4)

The acceleration of a spacecraft in the frame of the **central body**: origin at the body, ICRF axes (inertial, translating). One `ForceModel` per arc.

```python
from orbprop import DATA_DIR
from orbprop.ephemeris import Ephemeris, build_table
from orbprop.gravity import load_shadr
from orbprop.forces import ForceModel

eph = Ephemeris.load()
earth8 = load_shadr(DATA_DIR / "gravity" / "earth_n80.tab", degree=8, name="earth")
model = ForceModel(central="earth", third_bodies=("sun", "moon", "jupiter"), harmonics=earth8, srp=True, occulters=("earth", "moon"))
bodies, oriented = model.needs()                         # what the table must contain
table = build_table(eph, bodies, t_start, h, n_steps, c, orientation=oriented)
acc = model.bind(table)                                  # a(r, positions, rotations, srp_coeff) -> km/s^2
a = acc(r_km, table.positions[k, s], table.rotations[k, s], 0.02)        # srp_coeff = Cr A/m [m^2/kg]
```

An ensemble shares one table row: `jax.vmap(acc, in_axes=(0, None, None, 0))`.

## Terms

| term | formula | notes |
|---|---|---|
| central | -GM r/|r|^3 | GM from `gm_de431.json` |
| third bodies | GM_b [(r_b - r)/|r_b - r|^3 - r_b/|r_b|^3] | direct plus indirect; positions relative to the central body. Planets from Mars outward are system barycentres with the system GM |
| harmonics | n >= 2 of the central body's field, evaluated at R r, returned as R^T a | R from the IAU rotation in the table; the central term is the point mass above (the field's own GM differs from DE431's at the 1e-9 level) |
| SRP | nu Cr A/m (S0/c) (AU/d)^2 (r - r_sun)/d | S0 = 1361 W/m^2; direction away from the Sun |

The set of terms is fixed per arc and chosen by name; there is no distance-based switching, so the compiled code is the same for every sample.
For a lunar arc make the Moon central (`ForceModel("moon", ("earth", "sun"), harmonics=moon8, ...)`).

## The shadow

`nu` is the visible fraction of the solar disc: the Sun's disc minus its overlap with the occulter's disc, both seen from the spacecraft (small-angle
overlap of two circles). It is exactly 1 in light, 0 in the umbra, `1 - (b/a)^2` in the antumbra of a smaller body, and in between in the penumbra.
The overlap area grows like (distance)^(3/2) at each contact, so `nu` is C1 and its AD gradient is finite everywhere (the contacts are guarded);
it is not C2. With several occulters the fractions multiply (an approximation where the shadows overlap). Occulter radii are in
`constants.RADIUS_KM`. An occulter behind the Sun hides nothing.

## Checks

| check | result |
|---|---|
| two-body energy and angular momentum over one day (DOP853) | < 1e-10 relative |
| third bodies vs an independent barycentric-frame NumPy formulation (Earth, Moon centred) | < 1e-9 relative |
| harmonics vs closed-form J2 with the IAU pole | 2e-6 |
| SRP at 1 AU, 1 m^2/kg | 4.5398e-9 km/s^2 (S0/c), inverse square |
| penumbra vs 1500^2-point quadrature of the solar disc | 2e-3 |
| gradients (AD) vs central differences, full model | < 1e-6 relative |
| speed: Earth model with degree 8, three bodies, SRP, two occulters | 1e4 samples in about 3 ms (CPU), compile 0.8 s |

## Limits

No relativity, no drag, no albedo or thermal re-radiation, no attitude dependence, point-mass planets, no harmonics of bodies other than the central
one (a lunar flyby inside an Earth arc sees the Moon as a point mass; make the Moon central when closer than a few lunar radii of the surface matter).
