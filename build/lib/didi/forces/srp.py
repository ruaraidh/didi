"""Cannonball solar radiation pressure with a smooth conical shadow.

    a = nu * (Cr A/m) * (S0 / c) * (AU / d)^2 * (r - r_sun)/|r - r_sun|            [km/s^2]

`srp_coeff` = Cr A/m in m^2/kg, d the distance from the Sun. `nu` in [0, 1] is the visible fraction of the solar disc, the area of the Sun's disc not
covered by the occulting body's disc, both seen from the spacecraft (small-angle overlap of two circles, Montenbruck and Gill 3.4). The overlap area
is C1 in position (it grows like (distance)^(3/2) at the contacts), so umbra and penumbra do not put a kink in the trajectory; the contacts are guarded
so that AD gives finite gradients everywhere."""
from __future__ import annotations

import jax.numpy as jnp

from ..constants import AU_KM, C_LIGHT_M_S, RADIUS_KM, SOLAR_FLUX_W_M2

_PRESSURE_1AU = SOLAR_FLUX_W_M2 / C_LIGHT_M_S          # N/m^2
_TINY = 1e-12


def visible_fraction(r_sun, r_occ, radius_sun_km, radius_occ_km):
    """Fraction of the Sun's disc visible from the spacecraft, `r_sun` and `r_occ` the vectors from the spacecraft to the Sun and to the occulter [km]."""
    ds = jnp.sqrt(jnp.sum(r_sun * r_sun, axis=-1))
    do = jnp.sqrt(jnp.sum(r_occ * r_occ, axis=-1))
    a = jnp.arcsin(jnp.clip(radius_sun_km / ds, 0.0, 1.0))               # apparent radii [rad]
    b = jnp.arcsin(jnp.clip(radius_occ_km / do, 0.0, 1.0 - _TINY))
    cosc = jnp.sum(r_sun * r_occ, axis=-1) / (ds * do)
    c = jnp.arccos(jnp.clip(cosc, -1.0 + _TINY, 1.0 - _TINY))             # angular separation of the centres
    lo, hi = jnp.abs(a - b), a + b
    eps = _TINY * a
    cc = jnp.clip(c, lo + eps, hi - eps)                                  # safe argument for the lens formula
    x = (cc * cc + a * a - b * b) / (2.0 * cc)
    y = jnp.sqrt(jnp.maximum(a * a - x * x, 0.0))
    lens = a * a * jnp.arccos(jnp.clip(x / a, -1.0, 1.0)) + b * b * jnp.arccos(jnp.clip((cc - x) / b, -1.0, 1.0)) - cc * y
    inside = jnp.pi * jnp.minimum(a, b) ** 2                              # one disc inside the other
    area = jnp.where(c >= hi, 0.0, jnp.where(c <= lo, inside, lens))
    in_front = do < ds                                                    # an occulter behind the Sun hides nothing
    return 1.0 - jnp.where(in_front, area, 0.0) / (jnp.pi * a * a)


def srp(r, r_sun, srp_coeff, nu=1.0):
    """SRP acceleration [km/s^2] at `r` (km, any origin) with the Sun at `r_sun` (same origin); `srp_coeff` = Cr A/m [m^2/kg]; `nu` the visible fraction."""
    d = r - r_sun
    dist = jnp.sqrt(jnp.sum(d * d, axis=-1, keepdims=True))
    a_m_s2 = nu * srp_coeff * _PRESSURE_1AU * (AU_KM / dist) ** 2
    return a_m_s2 * 1e-3 * d / dist


def radius_of(body: str) -> float:
    try:
        return RADIUS_KM[body]
    except KeyError:
        raise ValueError(f"no radius for {body!r}; known: {sorted(RADIUS_KM)}") from None
