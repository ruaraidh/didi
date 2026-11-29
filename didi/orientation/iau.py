"""Orientation of Earth, Moon and Mars: the direction of the north pole (right ascension, declination) and the prime meridian W. Moon and Mars
are the IAU expressions (polynomials plus trigonometric terms, from the IAU Working Group on Cartographic Coordinates and Rotational Elements);
the Earth is the Earth rotation angle with the IAU 1976 precession (`didi.orientation.earth`), in the same form.

    model = iau_model("moon")
    R = model.rotation(t_tdb_s)          # (..., 3, 3): ICRF axes -> body-fixed axes, t in TDB seconds past J2000
    pole = model.pole(t_tdb_s)           # unit vector of the body's north pole in ICRF axes

Sources (the constants are copied from the NAIF text PCK `pck00011.tpc`, which follows the IAU 2015 report):
  * Earth: not the IAU polynomials (they leave out UT1 - TT and were 0.3 to 0.9 deg off over 2000-2040) but `didi.orientation.earth`.
  * Moon: the IAU 2009 series (13 trigonometric terms, the libration), as kept in pck00011.tpc. A mean Earth / polar axis frame.
  * Mars: the IAU 2015 model (Kuchynka et al. 2014), with its trigonometric terms. Note: a gravity field is defined in the frame of the
    pole and prime meridian used when it was fitted; the Mars file loaded in `didi` may use an older IAU Mars model (about 0.2 deg different).

The rotation is the SPICE one: M = R3(W) R1(90 deg - dec) R3(90 deg + ra), with
    ra  = ra0  + ra1 T + ra2 T^2   + sum_k a_k sin(theta_k)         (T: Julian centuries of TDB past J2000)
    dec = dec0 + dec1 T + dec2 T^2 + sum_k b_k cos(theta_k)
    W   = w0 + w1 d + w2 d^2       + sum_k c_k sin(theta_k)         (d: days of TDB past J2000)
    theta_k = phase_k + rate_k T + quad_k T^2                       (degrees)
"""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from ..constants import DAY_S, JULIAN_YEAR_S
from .earth import EarthModel

CENTURY_S = 100.0 * JULIAN_YEAR_S


@dataclass(frozen=True)
class IauModel:
    """Orientation constants of one body (angles in degrees; T in Julian centuries, d in days past J2000 TDB). The three amplitude arrays have one
    entry per trigonometric argument (zeros where a term is absent)."""
    name: str
    source: str
    ra: tuple[float, float, float]
    dec: tuple[float, float, float]
    pm: tuple[float, float, float]
    phase: tuple[float, ...] = ()
    rate: tuple[float, ...] = ()
    quad: tuple[float, ...] = ()
    ra_amp: tuple[float, ...] = ()
    dec_amp: tuple[float, ...] = ()
    pm_amp: tuple[float, ...] = ()

    def angles(self, t):
        """(ra, dec, W) in radians at `t` [s past J2000 TDB] (scalar or array)."""
        return self.angles_with(t, *self.constants())

    def constants(self):
        """(ra0, dec0, W0, rate) [rad, rad, rad, rad/s]: the constant terms of the pole and the constant and linear terms of W."""
        return (float(np.deg2rad(self.ra[0])), float(np.deg2rad(self.dec[0])), float(np.deg2rad(self.pm[0])), float(np.deg2rad(self.pm[1]) / DAY_S))

    def angles_with(self, t, ra0, dec0, w0, rate):
        """(ra, dec, W) [rad] at `t` [s past J2000 TDB] with the four `constants()` replaced (their defaults give `angles`; traceable)."""
        t = jnp.asarray(t, jnp.float64)
        T, d = t / CENTURY_S, t / DAY_S
        ra = ra0 + jnp.deg2rad(self.ra[1] * T + self.ra[2] * T * T)
        dec = dec0 + jnp.deg2rad(self.dec[1] * T + self.dec[2] * T * T)
        w = w0 + rate * t + jnp.deg2rad(self.pm[2] * d * d)
        if self.phase:
            th = jnp.deg2rad(jnp.asarray(self.phase) + jnp.asarray(self.rate) * T[..., None] + jnp.asarray(self.quad) * (T * T)[..., None])
            ra = ra + jnp.deg2rad(jnp.sin(th) @ jnp.asarray(self.ra_amp))
            dec = dec + jnp.deg2rad(jnp.cos(th) @ jnp.asarray(self.dec_amp))
            w = w + jnp.deg2rad(jnp.sin(th) @ jnp.asarray(self.pm_amp))
        return ra, dec, w

    def rotation(self, t):
        """Rotation matrix (..., 3, 3) from ICRF axes to the body-fixed axes: x_body = R x_icrf."""
        return _rotation(*self.angles(t))

    def pole(self, t):
        """Unit vector of the north pole in ICRF axes (..., 3)."""
        ra, dec, _ = self.angles(t)
        return jnp.stack([jnp.cos(dec) * jnp.cos(ra), jnp.cos(dec) * jnp.sin(ra), jnp.sin(dec)], -1)

    @property
    def spin_rate(self) -> float:
        """Nominal rotation rate [rad/s] (the linear term of W)."""
        return float(np.deg2rad(self.pm[1]) / DAY_S)


# Moon: the 13 arguments E1..E13 of the IAU report (BODY3_NUT_PREC_ANGLES of pck00011.tpc): phase [deg], rate [deg / century]
_MOON_PHASE = (125.045, 250.089, 260.008, 176.625, 357.529, 311.589, 134.963, 276.617, 34.226, 15.134, 119.743, 239.961, 25.053)
_MOON_RATE = (-1935.5364525, -3871.072905, 475263.3328725, 487269.629985, 35999.0509575, 964468.49931, 477198.869325, 12006.300765,
              63863.5132425, -5806.6093575, 131.84064, 6003.1503825, 473327.79642)

# Mars: the 26 arguments of pck00011.tpc (BODY4_NUT_PREC_ANGLES): phase [deg], rate [deg / century], quadratic term [deg / century^2].
# Arguments 11-15 belong to the pole's right ascension, 16-20 to its declination, 21-26 to the prime meridian.
_MARS_ARGS = (
    (190.72646643, 15917.10818695, 0.0), (21.46892470, 31834.27934054, 0.0), (332.86082793, 19139.89694742, 0.0),
    (394.93256437, 38280.79631835, 0.0), (189.63271560, 41215158.18420050, 12.711923222), (121.46893664, 660.22803474, 0.0),
    (231.05028581, 660.99123540, 0.0), (251.37314025, 1320.50145245, 0.0), (217.98635955, 38279.96125550, 0.0),
    (196.19729402, 19139.83628608, 0.0),
    (198.991226, 19139.4819985, 0.0), (226.292679, 38280.8511281, 0.0), (249.663391, 57420.7251593, 0.0), (266.183510, 76560.6367950, 0.0),
    (79.398797, 0.5042615, 0.0),
    (122.433576, 19139.9407476, 0.0), (43.058401, 38280.8753272, 0.0), (57.663379, 57420.7517205, 0.0), (79.476401, 76560.6495004, 0.0),
    (166.325722, 0.5042615, 0.0),
    (129.071773, 19140.0328244, 0.0), (36.352167, 38281.0473591, 0.0), (56.668646, 57420.9295360, 0.0), (67.364003, 76560.2552215, 0.0),
    (104.792680, 95700.4387578, 0.0), (95.391654, 0.5042615, 0.0))


def _rotation(ra, dec, w):
    """M = R3(W) R1(90 deg - dec) R3(90 deg + ra) (..., 3, 3), ICRF axes to body-fixed axes."""
    a, d, g = jnp.pi / 2 + ra, jnp.pi / 2 - dec, w
    z, o = jnp.zeros_like(a), jnp.ones_like(a)
    rz = lambda th: jnp.stack([jnp.stack([jnp.cos(th), jnp.sin(th), z], -1), jnp.stack([-jnp.sin(th), jnp.cos(th), z], -1), jnp.stack([z, z, o], -1)], -2)
    rx = lambda th: jnp.stack([jnp.stack([o, z, z], -1), jnp.stack([z, jnp.cos(th), jnp.sin(th)], -1), jnp.stack([z, -jnp.sin(th), jnp.cos(th)], -1)], -2)
    return rz(g) @ rx(d) @ rz(a)


def _padded(values, start, n):
    out = [0.0] * n
    out[start:start + len(values)] = values
    return tuple(out)


MODELS = {
    "earth": EarthModel(),
    "moon": IauModel(
        "moon", "pck00011.tpc: BODY301_* (IAU 2009 series, 13 libration arguments)",
        ra=(269.9949, 0.0031, 0.0), dec=(66.5392, 0.0130, 0.0), pm=(38.3213, 13.17635815, -1.4e-12),
        phase=_MOON_PHASE, rate=_MOON_RATE, quad=(0.0,) * 13,
        ra_amp=(-3.8787, -0.1204, 0.0700, -0.0172, 0.0, 0.0072, 0.0, 0.0, 0.0, -0.0052, 0.0, 0.0, 0.0043),
        dec_amp=(1.5419, 0.0239, -0.0278, 0.0068, 0.0, -0.0029, 0.0009, 0.0, 0.0, 0.0008, 0.0, 0.0, -0.0009),
        pm_amp=(3.5610, 0.1208, -0.0642, 0.0158, 0.0252, -0.0066, -0.0047, -0.0046, 0.0028, 0.0052, 0.0040, 0.0019, -0.0044)),
    "mars": IauModel(
        "mars", "pck00011.tpc: BODY499_* (IAU 2015, Kuchynka et al. 2014)",
        ra=(317.269202, -0.10927547, 0.0), dec=(54.432516, -0.05827105, 0.0), pm=(176.049863, 350.891982443297, 0.0),
        phase=tuple(a[0] for a in _MARS_ARGS), rate=tuple(a[1] for a in _MARS_ARGS), quad=tuple(a[2] for a in _MARS_ARGS),
        ra_amp=_padded((0.000068, 0.000238, 0.000052, 0.000009, 0.419057), 10, 26),
        dec_amp=_padded((0.000051, 0.000141, 0.000031, 0.000005, 1.591274), 15, 26),
        pm_amp=_padded((0.000145, 0.000157, 0.000040, 0.000001, 0.000001, 0.584542), 20, 26)),
}


def iau_model(body: str) -> IauModel:
    """The orientation model of `body` ('earth', 'moon', 'mars')."""
    try:
        return MODELS[body.lower()]
    except KeyError:
        raise ValueError(f"no orientation model for {body!r}; available: {sorted(MODELS)}") from None
