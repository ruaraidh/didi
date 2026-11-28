"""didi's DE440 ephemeris as a DBE-P `EphemerisProvider` (MIGRATION.md step 3; DBE-P section 8.2, rule 9, and open question 8: the production
provider is this one).

    eph = DidiEphemeris()
    eph.state("MOON", t)          # (6,) km, km/s relative to the solar-system barycentre, ICRF, at t [TDB s past J2000]; differentiable in t
    eph.coverage("MOON")          # (first, last) epochs of the extracted DE440 window

Names are DBE-P's (upper case) for didi's bodies: SUN, MERCURY, VENUS, EARTH, MOON, EMB (Earth-Moon barycentre), and MARS, JUPITER, SATURN,
URANUS, NEPTUNE, PLUTO, which in DE440, as in didi, are the system barycentres. Bodies added with `Ephemeris.with_segment` (an OEM fit, say)
are available under their upper-case name. A body it does not have raises KeyError, so `dbep.Converted` refuses that centre when the model is
built. Velocities are the derivatives of the Chebyshev series, so the time terms of a conversion are exact derivatives of the positions used.
"""
from __future__ import annotations

import jax.numpy as jnp

from .ephemeris import Ephemeris
from .ephemeris.chebyshev import BODIES


class DidiEphemeris:
    id = "de440"

    def __init__(self, eph: Ephemeris | None = None):
        self.eph = eph if eph is not None else Ephemeris.load()
        self._names = {b.upper(): b for b in BODIES} | {n.upper(): n for n, _ in self.eph.extra}

    def _body(self, body: str) -> str:
        try:
            return self._names[body]
        except KeyError:
            raise KeyError(body) from None

    def state(self, body: str, t):
        if body == "SSB":
            return jnp.zeros(6) + 0.0 * jnp.asarray(t, dtype=jnp.float64)
        return self.eph.state(self._body(body), jnp.asarray(t, dtype=jnp.float64))

    def coverage(self, body: str) -> tuple:
        """(first, last) TDB epoch [s] of the body's segments (DBE-P 0.8)."""
        if body == "SSB":
            return (-float("inf"), float("inf"))
        a, b = self.eph.coverage(self._body(body))
        return float(a), float(b)
