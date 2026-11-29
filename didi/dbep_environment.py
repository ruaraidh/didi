"""didi's models as a DBE-P environment (DBE-P 0.9, section 8.7): the DE440 Chebyshev ephemeris as a tree, and the orientation of the Earth,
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

Axes: ICRF, ECLIPJ2000, BODY:EARTH, BODY:MOON, BODY:MARS (`didi.orientation`): the Earth's mean equator and Greenwich meridian of date (the
Earth rotation angle with UT1 = UTC and the IAU 1976 precession, no nutation, `didi.orientation.earth`); Moon and Mars the IAU
2015 constants of pck00011.tpc, for the Moon the IAU mean-Earth/polar-axis frame with its 13 libration terms, not the DE440 principal axes,
which the shipped kernel does not carry.

Parameters orient:<B>:ra0, :dec0, :W0 [rad] and :rate [rad/s] for B in EARTH, MOON, MARS: the constant terms of the pole's right ascension and
declination and of the prime meridian, and the linear rate of the prime meridian. Their defaults are the models' values, so the nominal
environment is the model exactly; the other terms (polynomial, periodic; for the Earth precession and UT1 - TDB) stay as the model gives them.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

import dbep
from dbep.helpers import TreeEnvironment

from .ephemeris import Ephemeris
from .orientation.iau import MODELS

ENVIRONMENT_ID = "de440+pck00011+era-p76"        # DE440; Moon and Mars from pck00011; the Earth: rotation angle and IAU 1976 precession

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
    vals = dict(zip(SUBS, MODELS[body.lower()].constants()))
    units = {"ra0": "rad", "dec0": "rad", "W0": "rad", "rate": "rad/s"}
    return tuple(dbep.Param(f"orient:{body}:{s}", (), float(vals[s]), units[s], True) for s in SUBS)


def _orientation_fn(body: str):
    """fn(t, p) -> quaternion of BODY:<body> relative to ICRF (body-fixed components to ICRF components): didi's model of the body
    (`didi.orientation`) with its constant and linear terms taken from p."""
    m = MODELS[body.lower()]

    def q(t, p):
        ra, dec, w = m.angles_with(t, *(p[f"orient:{body}:{s}"] for s in SUBS))
        # x_body = R3(W) R1(90 deg - dec) R3(90 deg + ra) x_icrf, so body -> ICRF is the active rotation qz(a) qx(b) qz(c), a = 90 deg + ra,
        # b = 90 deg - dec, c = W, written in closed form: four sines and cosines instead of six and two quaternion products (float64
        # trigonometry is the cost of a pose under vmap: 2.2 times faster for a station transform, measured)
        a, b = jnp.pi / 2 + ra, jnp.pi / 2 - dec
        cb, sb, hp, hm = jnp.cos(b / 2), jnp.sin(b / 2), (a + w) / 2, (a - w) / 2
        return jnp.stack([cb * jnp.cos(hp), sb * jnp.cos(hm), sb * jnp.sin(hm), cb * jnp.sin(hp)])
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
