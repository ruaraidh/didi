"""The Chebyshev ephemeris in JAX: positions and velocities of the Sun, planets, Earth and Moon from the coefficients extracted from a JPL SPK
(`tools/extract_chebyshev.py`).

    eph = Ephemeris.load(DATA_DIR / "de440_2000_2100.npz")
    eph.position("moon", t)            # km, ICRF axes, relative to the solar-system barycentre; t in TDB seconds past J2000 (any array shape)
    eph.state("moon", t)               # (..., 6): position [km] and velocity [km/s], the exact derivative of the series
    eph.positions(("sun", "earth", "moon"), t)     # (..., 3 bodies, 3)

A segment is a list of records, each a Chebyshev series in x, y, z over a fixed interval. The record is found from the time by integer
arithmetic (a gather), the series is summed with Clenshaw's recurrence, and its derivative gives the velocity. Everything is plain array arithmetic: `jit`,
`vmap` and `grad` work, and the coefficients travel as a pytree argument (they are not baked into the compiled code as constants).

Times outside the extracted window are not an error inside a compiled function (the last or first record is extended); `check_range` is the
guard for Python code and `build_table` calls it."""
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .. import DATA_DIR

# body -> the SPK segments (centre, target) whose positions add up to its position relative to the solar-system barycentre.
# Planets 4 to 9 are the barycentres of their systems (the short kernels have no planet-centre segment): treat them as point masses with the GM of the system.
BODIES = {
    "sun": ((0, 10),), "emb": ((0, 3),),
    "mercury": ((0, 1), (1, 199)), "venus": ((0, 2), (2, 299)),
    "earth": ((0, 3), (3, 399)), "moon": ((0, 3), (3, 301)),
    "mars": ((0, 4),), "jupiter": ((0, 5),), "saturn": ((0, 6),), "uranus": ((0, 7),), "neptune": ((0, 8),), "pluto": ((0, 9),),
}
# body -> the id of its GM in the gm_de431.json file
GM_ID = {"sun": 10, "emb": 3, "mercury": 199, "venus": 299, "earth": 399, "moon": 301, "mars": 4, "jupiter": 5, "saturn": 6, "uranus": 7,
         "neptune": 8, "pluto": 9}


def body_gm(name: str, path=None) -> float:
    """GM [km^3/s^2] of a body (the system GM for Mars and the outer planets, as their positions are those of the system barycentres)."""
    table = json.loads(Path(path or DATA_DIR / "gm_de431.json").read_text())
    try:
        return float(table[str(GM_ID[name])])
    except KeyError:
        raise ValueError(f"no GM for {name!r}; bodies: {sorted(GM_ID)}") from None


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Segment:
    """One SPK segment: `coef` (records, 3, n_coef) in km, ascending degree; `init` the epoch of the first record, `intlen` the record length [s]."""
    init: jnp.ndarray
    intlen: jnp.ndarray
    coef: jnp.ndarray

    def tree_flatten(self):
        return (self.init, self.intlen, self.coef), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)

    @property
    def span(self) -> tuple[float, float]:
        return float(self.init), float(self.init) + float(self.intlen) * self.coef.shape[0]

    def _locate(self, t):
        t = jnp.asarray(t, float)
        k = jnp.clip(jnp.floor((t - self.init) / self.intlen), 0, self.coef.shape[0] - 1)
        u = 2.0 * ((t - self.init) - k * self.intlen) / self.intlen - 1.0
        return self.coef[k.astype(int)], u                      # (..., 3, n_coef), (...)

    def position(self, t):
        """Position (..., 3) [km]: Clenshaw's recurrence over the coefficients."""
        c, u = self._locate(t)
        u = u[..., None]
        b1 = b2 = jnp.zeros_like(c[..., 0])
        for k in range(c.shape[-1] - 1, 0, -1):
            b1, b2 = c[..., k] + 2.0 * u * b1 - b2, b1
        return c[..., 0] + u * b1 - b2

    def velocity(self, t):
        """Velocity (..., 3) [km/s]: the derivative of the series, sum c_k k U_{k-1}(u) * 2 / intlen."""
        c, u = self._locate(t)
        u = u[..., None]
        n = c.shape[-1]
        U_prev, U = jnp.ones_like(u), 2.0 * u                      # U_0, U_1
        d = c[..., 1] * 1.0 * U_prev
        for k in range(2, n):
            d = d + c[..., k] * k * U
            U_prev, U = U, 2.0 * u * U - U_prev
        return d * 2.0 / self.intlen


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class Ephemeris:
    """The segments of an extracted kernel, by (centre, target)."""
    keys: tuple
    segments: tuple
    extra: tuple = ()                 # ((name, ((centre, target), ...)), ...): bodies added with `with_segment`

    def tree_flatten(self):
        return self.segments, (self.keys, self.extra)

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(aux[0], tuple(children), aux[1])

    def _parts(self, body: str) -> tuple:
        """The segments (centre, target) whose positions add up to the position of `body` relative to the solar-system barycentre."""
        for name, parts in self.extra:
            if name == body:
                return parts
        try:
            return BODIES[body]
        except KeyError:
            raise ValueError(f"unknown body {body!r}; bodies: {sorted(BODIES) + [n for n, _ in self.extra]}") from None

    def with_segment(self, name: str, segment: "Segment", centre: str = "sun", target: int | None = None) -> "Ephemeris":
        """A new ephemeris with the body `name` added: `segment` is its position relative to `centre` (a body of this ephemeris), ICRF axes.
        `target` is its (NAIF-like) id, default a hash of the name that is not one of the existing ids."""
        if name in BODIES or any(n == name for n, _ in self.extra):
            raise ValueError(f"the body {name!r} exists already")
        centre_parts = self._parts(centre)
        tid = target if target is not None else 2_000_000 + zlib.crc32(name.encode()) % 1_000_000
        key = (centre_parts[-1][1], tid)
        if key in self.keys:
            raise ValueError(f"the segment {key} exists already")
        return Ephemeris(self.keys + (key,), self.segments + (segment,), self.extra + ((name, tuple(centre_parts) + (key,)),))

    @classmethod
    def load(cls, path=None) -> "Ephemeris":
        """Load the `.npz` written by `tools/extract_chebyshev.py` (default: the DE440 window 2000-2100 shipped in `didi/data/`)."""
        d = np.load(path or DATA_DIR / "de440_2000_2100.npz")
        names = sorted({k.rsplit("_", 1)[0] for k in d.files})
        keys, segs = [], []
        for n in names:
            c, t = n[1:].split("_t")
            keys.append((int(c), int(t)))
            segs.append(Segment(jnp.asarray(float(d[n + "_init"])), jnp.asarray(float(d[n + "_intlen"])), jnp.asarray(d[n + "_coef"])))
        return cls(tuple(keys), tuple(segs))

    def segment(self, centre: int, target: int) -> Segment:
        return self.segments[self.keys.index((centre, target))]

    def coverage(self, body: str | None = None) -> tuple[float, float]:
        """(first, last) epoch [s past J2000 TDB] for which the bodies are tabulated (all bodies, or only `body`)."""
        pairs = self._parts(body) if body else tuple(self.keys)
        spans = [self.segment(*p).span for p in pairs]
        return max(s[0] for s in spans), min(s[1] for s in spans)

    def check_range(self, t_first: float, t_last: float, body: str | None = None) -> None:
        a, b = self.coverage(body)
        if not (a <= t_first and t_last <= b):
            raise ValueError(f"the epochs {t_first:.0f} to {t_last:.0f} s past J2000 are outside the extracted ephemeris ({a:.0f} to {b:.0f} s: "
                             "extract a longer window with tools/extract_chebyshev.py)")

    def position(self, body: str, t):
        """Position (..., 3) [km] of `body` relative to the solar-system barycentre, ICRF axes."""
        return sum(self.segment(*p).position(t) for p in self._parts(body))

    def velocity(self, body: str, t):
        """Velocity (..., 3) [km/s] of `body` relative to the solar-system barycentre."""
        return sum(self.segment(*p).velocity(t) for p in self._parts(body))

    def state(self, body: str, t):
        """(..., 6): position [km] and velocity [km/s]."""
        return jnp.concatenate([self.position(body, t), self.velocity(body, t)], axis=-1)

    def positions(self, bodies, t):
        """(..., n_bodies, 3) positions [km] of the named bodies."""
        return jnp.stack([self.position(b, t) for b in bodies], axis=-2)
