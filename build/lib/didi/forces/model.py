"""One arc's force model: which terms are active, bound to the bodies of an ephemeris table.

    model = ForceModel(central="earth", third_bodies=("sun", "moon"), harmonics=field_degree8, srp=True, occulters=("earth", "moon"))
    acc = model.bind(table)                  # table: EphemerisTable with the sun, earth, moon, and the rotation of the central body if harmonics
    a = acc(r_km, table.positions[k, s], table.rotations[k, s], srp_coeff)        # km/s^2

`r_km` is the spacecraft position relative to the central body (ICRF axes); the result is the acceleration in the same frame, so a state in
that frame integrates directly. The table row is shared by all samples of an ensemble: only `r` and `srp_coeff` are per sample, so `jax.vmap(acc,
in_axes=(0, None, None, 0))` evaluates a whole ensemble against one row. The set of terms is fixed per arc (no distance-based switching under vmap).

Terms: central point mass (GM from the DE431 table) | third bodies, direct plus indirect | central-body harmonics n >= 2 in the body-fixed frame
(rotation from the table; the central term comes from the point mass) | cannonball SRP times the visible fraction of the Sun's disc, with the occulters."""
from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

from ..ephemeris import body_gm
from ..gravity import GravityField
from . import point_mass, srp as _srp


@dataclass(frozen=True)
class ForceModel:
    central: str
    third_bodies: tuple = ()
    harmonics: GravityField | None = None
    srp: bool = False
    occulters: tuple = ()
    sun: str = "sun"
    gm_central: float | None = None          # GM of the central body for the point-mass term [km^3/s^2]; default: the ephemeris GM (`body_gm`)

    def __post_init__(self):
        if self.central in self.third_bodies:
            raise ValueError(f"{self.central!r} is the central body and also listed as a third body")
        if self.harmonics is not None and self.harmonics.name != self.central:
            raise ValueError(f"the harmonics are those of {self.harmonics.name!r}, the central body is {self.central!r}")
        for o in self.occulters:
            _srp.radius_of(o)
        if self.occulters and not self.srp:
            raise ValueError("occulters are only used by the SRP term (srp=True)")

    def needs(self) -> tuple[tuple, tuple]:
        """(bodies, oriented bodies) the table must contain."""
        bodies = [self.central, *self.third_bodies]
        if self.srp:
            bodies += [self.sun, *self.occulters]
        return tuple(dict.fromkeys(bodies)), ((self.central,) if self.harmonics is not None else ())

    def bind(self, table, gm: dict | None = None):
        """The acceleration function `a(r, positions, rotations, srp_coeff)` for tables with the bodies of `table` (checked here, indices static).
        `gm` overrides the point-mass GM [km^3/s^2] of named bodies (central or third), for example with traced values to differentiate the
        trajectory with respect to them; the harmonics keep the GM of their field. Default: `gm_central` and the ephemeris GMs."""
        need_b, need_o = self.needs()
        for b in need_b:
            if b not in table.bodies:
                raise ValueError(f"the table lacks {b!r} (it has {table.bodies}); needed: {need_b}")
        for o in need_o:
            if o not in table.oriented:
                raise ValueError(f"the table has no rotation of {o!r} (it has {table.oriented}); build it with orientation={need_o}")
        ic = table.index(self.central)
        gm = gm or {}
        third = tuple((table.index(b), gm.get(b, body_gm(b))) for b in self.third_bodies)
        gm_c = gm.get(self.central, body_gm(self.central) if self.gm_central is None else self.gm_central)
        field = self.harmonics
        if field is not None:
            C, S = (jnp.asarray(m) for m in field.unnormalised())
            io = table.oriented_index(self.central)
            from ..gravity import acceleration as harmonic_acceleration
        isun = table.index(self.sun) if self.srp else None
        occ = tuple((table.index(o), _srp.radius_of(o)) for o in self.occulters)
        r_sun_km = _srp.radius_of(self.sun) if self.srp else None

        def acc(r, positions, rotations=None, srp_coeff=0.0):
            r = jnp.asarray(r, float)
            pc = positions[ic]
            a = point_mass.central(r, gm_c)
            for i, gm in third:
                a = a + point_mass.third_body(r, positions[i] - pc, gm)
            if field is not None:
                R = rotations[io]
                a = a + R.T @ harmonic_acceleration(R @ r, field.gm_km3s2, field.radius_km, C, S, 2)
            if self.srp:
                rs = positions[isun] - pc                      # Sun relative to the central body
                nu = 1.0
                for i, rad in occ:
                    nu = nu * _srp.visible_fraction(rs - r, positions[i] - pc - r, r_sun_km, rad)
                a = a + _srp.srp(r, rs, srp_coeff, nu)
            return a

        return acc
