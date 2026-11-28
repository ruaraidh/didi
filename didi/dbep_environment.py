"""didi's models as a DBE-P environment (DBE-P 0.9, section 8.7): the DE440 Chebyshev ephemeris as a tree, and the IAU orientation of the Earth,
the Moon and Mars, so that back-ends, conversions and the consumer's geometry use one instance of each model.

    env = DidiEnvironment()
    env.pose(dbep.Frame("MOON", "BODY:MOON"), dbep.Frame("EARTH"), t, p)    # offset, quaternion, angular velocity; differentiable in t and p
    dbep.transform(x, dbep.Frame("MOON"), dbep.Frame("MOON", "BODY:MOON"), t, env, p)

Centres (DBE-P section 8.6: planets and barycentres are named apart; a name the ephemeris does not have is refused):
    SSB, SUN, BARY:EARTH (the Earth-Moon barycentre), EARTH, MOON, BARY:MERCURY, MERCURY, BARY:VENUS, VENUS,
    BARY:MARS, BARY:JUPITER, BARY:SATURN, BARY:URANUS, BARY:NEPTUNE, BARY:PLUTO
and every body added with `Ephemeris.with_segment` under its upper-case name. The short DE440 kernel shipped with didi has no planet-centre
segment for Mars and the outer planets, so `MARS`, `JUPITER`, ... are refused: their system barycentres are what didi has (and what its force
models use, with the system GM). The tree follows the kernel's segments (EARTH and MOON hang from BARY:EARTH), so the Moon relative to the Earth is
summed below the Earth-Moon barycentre and never formed from two SSB states.

Axes: ICRF, ECLIPJ2000, BODY:EARTH, BODY:MOON, BODY:MARS (`didi.orientation.iau`, the IAU 2015 constants of pck00011.tpc; for the Moon the IAU
mean-Earth/polar-axis frame with its 13 libration terms, not the DE440 principal axes, which the shipped kernel does not carry).

Parameters orient:<B>:ra0, :dec0, :W0 [rad] and :rate [rad/s] for B in EARTH, MOON, MARS: the constant terms of the pole's right ascension and
declination and of the prime meridian, and the linear rate of the prime meridian. Their defaults are the IAU values, so the nominal environment
is the IAU model exactly; the polynomial, quadratic and periodic terms stay as the IAU gives them.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

import dbep
from dbep.helpers import TreeEnvironment, quat_mul, quat_x, quat_z

from .constants import DAY_S
from .ephemeris import Ephemeris
from .orientation.iau import CENTURY_S, MODELS

ENVIRONMENT_ID = "de440+pck00011"

# NAIF ids of the DE440 segments shipped with didi -> DBE-P names
NAIF_NAMES = {0: "SSB", 10: "SUN", 3: "BARY:EARTH", 399: "EARTH", 301: "MOON", 1: "BARY:MERCURY", 199: "MERCURY", 2: "BARY:VENUS",
              299: "VENUS", 4: "BARY:MARS", 5: "BARY:JUPITER", 6: "BARY:SATURN", 7: "BARY:URANUS", 8: "BARY:NEPTUNE", 9: "BARY:PLUTO"}
# didi body names (as in ForceModel and Ephemeris) -> DBE-P names
DIDI_NAMES = {"sun": "SUN", "emb": "BARY:EARTH", "earth": "EARTH", "moon": "MOON", "mercury": "MERCURY", "venus": "VENUS",
              "mars": "BARY:MARS", "jupiter": "BARY:JUPITER", "saturn": "BARY:SATURN", "uranus": "BARY:URANUS", "neptune": "BARY:NEPTUNE",
              "pluto": "BARY:PLUTO"}
SUBS = ("ra0", "dec0", "W0", "rate")


def dbep_name(body: str) -> str:
    """The DBE-P name of a didi body: "earth" -> "EARTH", "mars" (the Mars system barycentre in didi's ephemeris) -> "BARY:MARS"; a body added
    with `Ephemeris.with_segment` keeps its name in upper case."""
    return DIDI_NAMES.get(body, body.upper())


def _segment_fn(seg):
    return lambda t: jnp.concatenate([seg.position(t), seg.velocity(t)])


def _orientation_params(body: str) -> tuple:
    m = MODELS[body.lower()]
    vals = {"ra0": np.deg2rad(m.ra[0]), "dec0": np.deg2rad(m.dec[0]), "W0": np.deg2rad(m.pm[0]), "rate": np.deg2rad(m.pm[1]) / DAY_S}
    units = {"ra0": "rad", "dec0": "rad", "W0": "rad", "rate": "rad/s"}
    return tuple(dbep.Param(f"orient:{body}:{s}", (), float(vals[s]), units[s], True) for s in SUBS)


def _orientation_fn(body: str):
    """fn(t, p) -> quaternion of BODY:<body> relative to ICRF (body-fixed components to ICRF components), the IAU model with its constant and
    linear terms taken from p."""
    m = MODELS[body.lower()]

    def q(t, p):
        t = jnp.asarray(t, dtype=jnp.float64)
        T, d = t / CENTURY_S, t / DAY_S
        ra = p[f"orient:{body}:ra0"] + jnp.deg2rad(m.ra[1] * T + m.ra[2] * T * T)
        dec = p[f"orient:{body}:dec0"] + jnp.deg2rad(m.dec[1] * T + m.dec[2] * T * T)
        w = p[f"orient:{body}:W0"] + p[f"orient:{body}:rate"] * t + jnp.deg2rad(m.pm[2] * d * d)
        if m.phase:
            th = jnp.deg2rad(jnp.asarray(m.phase) + jnp.asarray(m.rate) * T + jnp.asarray(m.quad) * T * T)
            ra = ra + jnp.deg2rad(jnp.sin(th) @ jnp.asarray(m.ra_amp))
            dec = dec + jnp.deg2rad(jnp.cos(th) @ jnp.asarray(m.dec_amp))
            w = w + jnp.deg2rad(jnp.sin(th) @ jnp.asarray(m.pm_amp))
        # x_body = R3(W) R1(90 deg - dec) R3(90 deg + ra) x_icrf, so body -> ICRF is the active rotation qz(90 + ra) qx(90 - dec) qz(W)
        return quat_mul(quat_mul(quat_z(jnp.pi / 2 + ra), quat_x(jnp.pi / 2 - dec)), quat_z(w))
    return q


class DidiEnvironment(TreeEnvironment):
    """DE440 (didi's Chebyshev segments) and the IAU orientation of EARTH, MOON and MARS as a DBE-P environment. `eph`: an `Ephemeris` (default
    the shipped DE440 window, 2000-2100), including bodies added with `with_segment`."""

    def __init__(self, eph: Ephemeris | None = None, orientation=("EARTH", "MOON", "MARS")):
        self.eph = eph if eph is not None else Ephemeris.load()
        names = dict(NAIF_NAMES)
        for name, parts in self.eph.extra:
            names[parts[-1][1]] = name.upper()
        segments, coverage = {}, {}
        for (centre, target), seg in zip(self.eph.keys, self.eph.segments):
            if target not in names or centre not in names:
                continue
            segments[names[target]] = (names[centre], _segment_fn(seg))
        for name in segments:                                  # a body's coverage: every segment on its path to the SSB
            spans, x = [], name
            while x != "SSB":
                parent = segments[x][0]
                key = next(k for k in self.eph.keys if names.get(k[1]) == x and names.get(k[0]) == parent)
                spans.append(self.eph.segment(*key).span)
                x = parent
            coverage[name] = (max(s[0] for s in spans), min(s[1] for s in spans))
        params = tuple(q for b in orientation for q in _orientation_params(b))
        super().__init__(ENVIRONMENT_ID, segments, {b: _orientation_fn(b) for b in orientation}, params, coverage)
