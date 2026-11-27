# Gravity fields (phase 1)

```python
import orbprop
from orbprop.gravity import load_shadr

earth = load_shadr(orbprop.DATA_DIR / "gravity" / "earth_n80.tab", degree=8, name="earth")
a = earth.acceleration(r_fixed_km)                  # km/s^2, body-fixed axes, includes the central term
a_pert = earth.acceleration(r_fixed_km, min_degree=2)   # harmonics only, when the point mass is added elsewhere
U = earth.potential(r_fixed_km)                     # km^2/s^2, a = grad U
```

**Loader.** Reads the PDS SHADR text format (header: radius, GM, GM sigma, degree, order, normalisation flag, reference longitude and latitude;
rows: `n, m, C, S, sigma_C, sigma_S`). It skips lines that are not numbers, accepts rows in any order, reports the header degree separately from the
degree the rows hold (`field.header_degree`, `field.degree`), and refuses duplicates, missing rows below the requested degree, and unnormalised files.

**Method.** Cartesian recursion of Cunningham and of Montenbruck and Gill: no latitude or longitude, no pole singularity, plain polynomial arithmetic.
The loops over degree and order run when JAX traces the function, so a degree-8 field is straight-line code (compile about 0.6 s). Coefficients are
stored fully normalised; the recursion uses `C = N * Cbar` with `N = sqrt((2 - delta_m0)(2n + 1)(n - m)! / (n + m)!)`.

**Checks** (`tests/test_gravity.py`, three bodies each): degree 0 is the point mass; J2 against its closed form; acceleration against the
`jax.grad` of the potential; the potential against an independent sum with scipy's associated Legendre functions; acceleration against the finite
difference of that independent potential; Laplace's equation (traceless, symmetric gravity gradient); symmetry of a zonal field about the pole;
regularity at both poles; `jit` and `vmap` agree with single evaluations.

**Speed** (this 2-core machine, float64, degree 8): 1000 points in about 0.19 ms (0.19 microseconds per point) after a 0.6 s compile; with the full
3x3 Jacobian from `jacfwd` about 1 ms per 1000 points, compile 1.6 s.

The orientation of the body-fixed frame (phase 2) and the third-body and central terms of the dynamics (phase 4) are separate.
