"""Gravity fields as spherical harmonics: the PDS SHADR loader and the acceleration of the field in the body-fixed frame.

    field = load_shadr(DATA_DIR / "gravity" / "earth_n80.tab", degree=8, name="earth")
    a = field.acceleration(r_fixed_km)                 # km/s^2, body-fixed axes, includes the central term
    a = field.acceleration(r_fixed_km, min_degree=2)   # only the harmonics (when the point mass is added elsewhere)

The acceleration uses the Cartesian recursion of Cunningham and of Montenbruck and Gill (Satellite Orbits, 3.2): no angles, no singularity at
the poles, plain polynomial arithmetic that JAX differentiates and vectorises. The loops over degree and order run at trace time, so a degree-8 field
compiles to straight-line code. The coefficients are stored fully normalised, as the files give them, and converted to the unnormalised ones
of the recursion with N_nm = sqrt((2 - delta_m0)(2n + 1)(n - m)! / (n + m)!): C_nm = N_nm * Cbar_nm, and Pbar_nm = N_nm * P_nm
(for C20: C20 = sqrt(5) * Cbar20, so J2 = -sqrt(5) * Cbar20)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class GravityField:
    """Fully normalised spherical-harmonic coefficients `c`, `s` (shape (degree + 1, degree + 1), index [n, m]) of a body-fixed field with
    reference radius `radius_km` and `gm_km3s2`. `degree` is the degree held; `header_degree` the one the file's header claims (they differ when
    a file was cut). `c[0, 0]` is 1: the central term."""
    name: str
    radius_km: float
    gm_km3s2: float
    gm_sigma_km3s2: float
    degree: int
    header_degree: int
    c: np.ndarray
    s: np.ndarray
    sigma_c: np.ndarray
    sigma_s: np.ndarray
    ref_longitude_deg: float = 0.0
    ref_latitude_deg: float = 0.0

    def truncated(self, degree: int) -> "GravityField":
        """The same field cut at `degree` (and order)."""
        if degree > self.degree:
            raise ValueError(f"{self.name}: degree {degree} asked, the field holds {self.degree}")
        k = degree + 1
        return GravityField(self.name, self.radius_km, self.gm_km3s2, self.gm_sigma_km3s2, degree, self.header_degree,
                            self.c[:k, :k].copy(), self.s[:k, :k].copy(), self.sigma_c[:k, :k].copy(), self.sigma_s[:k, :k].copy(),
                            self.ref_longitude_deg, self.ref_latitude_deg)

    def unnormalised(self) -> tuple[np.ndarray, np.ndarray]:
        """(C, S) of the unnormalised convention."""
        f = normalisation(self.degree)
        return self.c * f, self.s * f

    def j(self, n: int) -> float:
        """Zonal coefficient J_n = -C_n0 * sqrt(2n + 1) of the normalised field."""
        return -float(self.c[n, 0]) * math.sqrt(2 * n + 1)

    def acceleration(self, r_fixed_km, min_degree: int = 0):
        """Acceleration [km/s^2] at the body-fixed position `r_fixed_km` (3,)."""
        C, S = self.unnormalised()
        return acceleration(r_fixed_km, self.gm_km3s2, self.radius_km, jnp.asarray(C), jnp.asarray(S), min_degree)

    def potential(self, r_fixed_km, min_degree: int = 0):
        """Gravitational potential [km^2/s^2] (positive: the acceleration is its gradient)."""
        C, S = self.unnormalised()
        return potential(r_fixed_km, self.gm_km3s2, self.radius_km, jnp.asarray(C), jnp.asarray(S), min_degree)


def normalisation(degree: int) -> np.ndarray:
    """N_nm for n, m <= degree (ones above the diagonal): unnormalised coefficient = N * normalised, normalised Legendre function = N * unnormalised."""
    N = np.ones((degree + 1, degree + 1))
    for n in range(degree + 1):
        for m in range(n + 1):
            N[n, m] = math.exp(0.5 * (math.log(2 - (m == 0)) + math.log(2 * n + 1) + math.lgamma(n - m + 1) - math.lgamma(n + m + 1)))
    return N


# ----------------------------------------------------------------------------------------------------------------------------- loader
def load_shadr(path, degree: int | None = None, name: str | None = None) -> GravityField:
    """Read a PDS SHADR gravity file, keeping the coefficients up to `degree` (default: all in the file).

    Tolerant of what real files do: lines that are not numbers are skipped; rows in any order (keyed by n, m); the header degree is only
    reported, the degree held is what the rows contain. Errors: a duplicate row, an unnormalised file, a missing row below `degree`."""
    path = Path(path)
    header, rows = None, {}
    for line in path.read_text().splitlines():
        fields = line.replace("D", "E").replace("d", "e").split(",")
        try:
            v = [float(x) for x in fields]
        except ValueError:
            continue
        if len(v) == 8 and header is None:
            header = v
        elif len(v) == 6:
            key = (int(v[0]), int(v[1]))
            if key in rows:
                raise ValueError(f"{path.name}: the row n={key[0]}, m={key[1]} is given twice")
            rows[key] = v[2:]
    if header is None or not rows:
        raise ValueError(f"{path.name}: not a SHADR file (no header of 8 numbers, or no coefficient rows)")
    radius, gm, gm_sigma, nh, mh, flag, lon0, lat0 = header
    if int(flag) != 1:
        raise ValueError(f"{path.name}: unnormalised coefficients (flag {int(flag)}) are not supported")
    held = max(n for n, _ in rows)
    n_max = held if degree is None else degree
    if n_max > held:
        raise ValueError(f"{path.name}: degree {n_max} asked, the file holds {held}")
    k = n_max + 1
    c, s, sc, ss = (np.zeros((k, k)) for _ in range(4))
    c[0, 0] = 1.0
    for n in range(1, k):
        for m in range(n + 1):
            if (n, m) not in rows:
                if n == 1:
                    continue                                              # degree 1 is zero in a centre-of-mass field and may be left out
                raise ValueError(f"{path.name}: the row n={n}, m={m} is missing")
            c[n, m], s[n, m], sc[n, m], ss[n, m] = rows[(n, m)]
    return GravityField(name or path.stem, radius, gm, gm_sigma, n_max, int(nh), c, s, sc, ss, lon0, lat0)


# ----------------------------------------------------------------------------------------------------------------------------- recursion
def _vw(x, y, z, radius, nmax):
    """V_nm = (R/r)^(n+1) P_nm(sin lat) cos(m lon) and W_nm (sin), n, m <= nmax, by the Cartesian recursion."""
    r2 = x * x + y * y + z * z
    rho, rho2 = radius / r2, radius * radius / r2
    V, W = {(0, 0): radius / jnp.sqrt(r2)}, {(0, 0): jnp.zeros_like(r2)}
    for m in range(nmax + 1):
        if m > 0:
            a, b = V[m - 1, m - 1], W[m - 1, m - 1]
            V[m, m] = (2 * m - 1) * (x * rho * a - y * rho * b)
            W[m, m] = (2 * m - 1) * (x * rho * b + y * rho * a)
        if m + 1 <= nmax:
            V[m + 1, m] = (2 * m + 1) * z * rho * V[m, m]
            W[m + 1, m] = (2 * m + 1) * z * rho * W[m, m]
        for n in range(m + 2, nmax + 1):
            V[n, m] = ((2 * n - 1) * z * rho * V[n - 1, m] - (n + m - 1) * rho2 * V[n - 2, m]) / (n - m)
            W[n, m] = ((2 * n - 1) * z * rho * W[n - 1, m] - (n + m - 1) * rho2 * W[n - 2, m]) / (n - m)
    return V, W


def potential(r, gm, radius, C, S, min_degree: int = 0):
    """U = GM/R sum_{n >= min_degree} sum_m (C_nm V_nm + S_nm W_nm) for unnormalised C, S of shape (N + 1, N + 1)."""
    r = jnp.asarray(r, float)
    N = C.shape[0] - 1
    V, W = _vw(r[0], r[1], r[2], radius, N)
    u = 0.0
    for n in range(min_degree, N + 1):
        for m in range(n + 1):
            u = u + C[n, m] * V[n, m] + S[n, m] * W[n, m]
    return gm / radius * u


def acceleration(r, gm, radius, C, S, min_degree: int = 0):
    """Acceleration [km/s^2] = grad U at the body-fixed position `r` [km] (Montenbruck and Gill, eq. 3.33)."""
    r = jnp.asarray(r, float)
    N = C.shape[0] - 1
    V, W = _vw(r[0], r[1], r[2], radius, N + 1)
    ax = ay = az = 0.0
    for n in range(min_degree, N + 1):
        for m in range(n + 1):
            c, s = C[n, m], S[n, m]
            if m == 0:
                ax = ax - c * V[n + 1, 1]
                ay = ay - c * W[n + 1, 1]
                az = az - (n + 1) * c * V[n + 1, 0]
            else:
                f = (n - m + 2) * (n - m + 1)
                ax = ax + 0.5 * ((-c * V[n + 1, m + 1] - s * W[n + 1, m + 1]) + f * (c * V[n + 1, m - 1] + s * W[n + 1, m - 1]))
                ay = ay + 0.5 * ((-c * W[n + 1, m + 1] + s * V[n + 1, m + 1]) + f * (-c * W[n + 1, m - 1] + s * V[n + 1, m - 1]))
                az = az + (n - m + 1) * (-c * V[n + 1, m] - s * W[n + 1, m])
    return gm / radius ** 2 * jnp.stack([ax, ay, az])
