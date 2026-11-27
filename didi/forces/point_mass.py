"""Point-mass terms in the frame centred on the central body (ICRF axes, no rotation): the central body, and the third bodies direct plus indirect."""
from __future__ import annotations

import jax.numpy as jnp


def central(r, gm):
    """-GM r / |r|^3 [km/s^2] for the position `r` (..., 3) [km] relative to the central body."""
    r = jnp.asarray(r, float)
    return -gm * r / jnp.sum(r * r, axis=-1, keepdims=True) ** 1.5


def third_body(r, r_body, gm):
    """Acceleration of the spacecraft relative to the central body due to a third body at `r_body` (both relative to the central body):
    GM [ (r_b - r)/|r_b - r|^3 - r_b/|r_b|^3 ] (direct term minus the acceleration of the central body: the indirect term)."""
    r = jnp.asarray(r, float)
    d = r_body - r
    return gm * (d / jnp.sum(d * d, axis=-1, keepdims=True) ** 1.5 - r_body / jnp.sum(r_body * r_body, axis=-1, keepdims=True) ** 1.5)
