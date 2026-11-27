"""A small NumPy evaluator of the extracted Chebyshev ephemeris, for tests that need body positions before the JAX ephemeris exists (phase 3).
Positions in km, ICRF axes; t in TDB seconds past J2000 (arrays allowed, within 2000-01-01 to 2100-01-01)."""
import numpy as np
from numpy.polynomial import chebyshev as C

import orbprop

_DATA = None


def _data():
    global _DATA
    if _DATA is None:
        _DATA = np.load(orbprop.DATA_DIR / "de440_2000_2100.npz")
    return _DATA


def segment(centre: int, target: int, t):
    d = _data()
    key = f"c{centre}_t{target}"
    coef, init, intlen = d[key + "_coef"], float(d[key + "_init"]), float(d[key + "_intlen"])
    t = np.atleast_1d(np.asarray(t, float))
    i = np.clip(((t - init) // intlen).astype(int), 0, coef.shape[0] - 1)
    u = 2.0 * ((t - init) - i * intlen) / intlen - 1.0
    out = np.empty((t.size, 3))
    for k in range(t.size):
        out[k] = [C.chebval(u[k], coef[i[k], j]) for j in range(3)]
    return out


def body(name: str, t):
    """Position of 'sun', 'emb', 'earth', 'moon' or 'mars' (barycentre) relative to the solar-system barycentre."""
    if name == "sun":
        return segment(0, 10, t)
    if name == "emb":
        return segment(0, 3, t)
    if name == "mars":
        return segment(0, 4, t)
    if name == "earth":
        return segment(0, 3, t) + segment(3, 399, t)
    if name == "moon":
        return segment(0, 3, t) + segment(3, 301, t)
    raise KeyError(name)
