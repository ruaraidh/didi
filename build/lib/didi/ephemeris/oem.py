"""CCSDS OEM files as ephemeris bodies.

    blocks = read_oem("apophis.oem")                                  # list of blocks: centre, frame, time system, epochs [s past J2000 TDB], states
    seg, report = fit_segment(t, x, intlen=4 * 86400.0, n_coef=20)    # Chebyshev records through the states (positions and velocities)
    eph = Ephemeris.load().with_segment("apophis", seg, centre="sun")
    eph.state("apophis", t)

The fit is a least-squares Chebyshev series per record through the positions and the velocities of the OEM epochs inside the record (the velocity is
the derivative of the series, as in `Ephemeris`), so the segment reproduces the file's states at its epochs to the fit residual in `report`;
`report` also has the continuity jumps between records. Only a Sun- or barycentre-centred ICRF/EME2000 TDB file can be a segment here (the axes are
those of the ephemeris)."""
from __future__ import annotations

import datetime as dt

import jax.numpy as jnp
import numpy as np
from numpy.polynomial import chebyshev as C

from .chebyshev import Segment

_J2000 = dt.datetime(2000, 1, 1, 12)


def _seconds(text: str) -> float:
    return (dt.datetime.fromisoformat(text.strip()) - _J2000).total_seconds()


def read_oem(path) -> list[dict]:
    """The blocks of an OEM file: dicts with `t` (n,) epochs [s past J2000], `x` (n, 6) [km, km/s] and the metadata keys (CENTER_NAME, REF_FRAME,
    TIME_SYSTEM, ...). Records inside the covariance sections are not read."""
    blocks, cur, in_meta, in_cov = [], None, False, False
    for line in open(path):
        s = line.strip()
        if s == "META_START":
            in_meta, cur = True, {"t": [], "x": []}
        elif s == "META_STOP":
            in_meta = False
            blocks.append(cur)
        elif s == "COVARIANCE_START":
            in_cov = True
        elif s == "COVARIANCE_STOP":
            in_cov = False
        elif in_meta and "=" in s:
            k, v = [a.strip() for a in s.split("=", 1)]
            cur[k] = v
        elif cur is not None and not in_meta and not in_cov and s and s[0].isdigit():
            p = s.split()
            if len(p) >= 7:
                cur["t"].append(_seconds(p[0])); cur["x"].append([float(v) for v in p[1:7]])
    for b in blocks:
        b["t"], b["x"] = np.array(b["t"]), np.array(b["x"]).reshape(-1, 6)
    return blocks


def fit_segment(t, x, intlen: float, n_coef: int = 20, t_start: float | None = None, n_records: int | None = None):
    """(Segment, report): Chebyshev records of length `intlen` [s] from `t_start` (default the first epoch) through the states `x` (n, 6) at the epochs `t` (n,).
    Each record uses the epochs in [start, end]; it needs at least `n_coef / 2 + 1` of them. `report`: dict with the maximum position [km] and velocity
    [km/s] residuals at the epochs, and the position / velocity jumps between consecutive records."""
    t, x = np.asarray(t, float), np.asarray(x, float)
    order = np.argsort(t, kind="stable"); t, x = t[order], x[order]
    keep = np.r_[True, np.diff(t) > 0]; t, x = t[keep], x[keep]                          # duplicate epochs (a block boundary) once
    t0 = t[0] if t_start is None else t_start
    nrec = int(np.ceil((t[-1] - t0) / intlen - 1e-9)) if n_records is None else n_records
    coef = np.zeros((nrec, 3, n_coef))
    res_p = res_v = 0.0
    for k in range(nrec):
        a, b = t0 + k * intlen, t0 + (k + 1) * intlen
        m = (t >= a - 1e-6) & (t <= b + 1e-6)
        if m.sum() < n_coef // 2 + 1:
            raise ValueError(f"record {k} ({a:.0f} to {b:.0f} s) has {m.sum()} epochs: too few for {n_coef} coefficients")
        u = 2.0 * (t[m] - a) / intlen - 1.0
        V = C.chebvander(u, n_coef - 1)                                                       # positions
        dV = np.stack([C.chebval(u, C.chebder(np.eye(n_coef)[j])) for j in range(n_coef)], axis=1) * 2.0 / intlen      # d/dt of each basis function
        A = np.vstack([V, dV * intlen])                                                       # velocities scaled to km per record: similar weight
        for c in range(3):
            rhs = np.r_[x[m, c], x[m, 3 + c] * intlen]
            coef[k, c] = np.linalg.lstsq(A, rhs, rcond=None)[0]
            res_p = max(res_p, np.abs(V @ coef[k, c] - x[m, c]).max()); res_v = max(res_v, np.abs(dV @ coef[k, c] - x[m, 3 + c]).max())
    seg = Segment(jnp.asarray(t0), jnp.asarray(float(intlen)), jnp.asarray(coef))
    # continuity: value and derivative of record k and k+1 at their common boundary
    ends = np.array([[C.chebval(1.0, coef[k, c]) for c in range(3)] for k in range(nrec)])
    starts = np.array([[C.chebval(-1.0, coef[k, c]) for c in range(3)] for k in range(nrec)])
    dend = np.array([[C.chebval(1.0, C.chebder(coef[k, c])) for c in range(3)] for k in range(nrec)]) * 2.0 / intlen
    dstart = np.array([[C.chebval(-1.0, C.chebder(coef[k, c])) for c in range(3)] for k in range(nrec)]) * 2.0 / intlen
    report = {"max_position_residual_km": res_p, "max_velocity_residual_km_s": res_v, "n_records": nrec,
              "max_position_jump_km": float(np.abs(ends[:-1] - starts[1:]).max()) if nrec > 1 else 0.0,
              "max_velocity_jump_km_s": float(np.abs(dend[:-1] - dstart[1:]).max()) if nrec > 1 else 0.0}
    return seg, report


def add_oem_body(eph, path, name: str, centre: str = "sun", intlen: float = 2 * 86400.0, n_coef: int = 16, t_end: float | None = None, target: int | None = None):
    """(Ephemeris with `name` added, fit report): the body of the OEM file `path`, whose blocks must be centred on `centre` (SUN or SOLAR SYSTEM BARYCENTRE
    are the usual ones; here the centre must be a body of `eph`), in EME2000 / ICRF axes and TDB. `t_end` ends the segment early (a close approach the OEM
    does not resolve: see docs/ephemeris.md)."""
    blocks = read_oem(path)
    for b in blocks:
        if b.get("REF_FRAME", "").upper() not in ("EME2000", "ICRF", "J2000"):
            raise ValueError(f"the frame {b.get('REF_FRAME')!r} is not ICRF / EME2000")
        if b.get("TIME_SYSTEM", "").upper() != "TDB":
            raise ValueError(f"the time system {b.get('TIME_SYSTEM')!r} is not TDB")
        if b.get("CENTER_NAME", "").lower() != centre.lower():
            raise ValueError(f"the OEM is centred on {b.get('CENTER_NAME')!r}, not {centre!r}")
    t = np.concatenate([b["t"] for b in blocks]); x = np.vstack([b["x"] for b in blocks])
    n_rec = None if t_end is None else int(np.floor((t_end - t.min()) / intlen))
    seg, rep = fit_segment(t, x, intlen, n_coef, n_records=n_rec)
    return eph.with_segment(name, seg, centre=centre.lower(), target=target), rep


def save_segment(path, seg: Segment, **meta) -> None:
    np.savez_compressed(path, init=float(seg.init), intlen=float(seg.intlen), coef=np.asarray(seg.coef), **{k: np.asarray(v) for k, v in meta.items()})


def load_segment(path) -> Segment:
    d = np.load(path)
    return Segment(jnp.asarray(float(d["init"])), jnp.asarray(float(d["intlen"])), jnp.asarray(d["coef"]))


def with_apophis(eph=None):
    """The DE440 ephemeris (or `eph`) with Apophis (`"apophis"`, NAIF 20099942) added from the shipped segment `didi/data/apophis_2020_2029.npz`: a fit of the JPL
    solution in the OEM file (2020-01-01 to 2029-04-11, ending two days before the 2029-04-13 Earth encounter, which the 3-hour OEM does not resolve)."""
    from .. import DATA_DIR
    from .chebyshev import Ephemeris
    eph = Ephemeris.load() if eph is None else eph
    return eph.with_segment("apophis", load_segment(DATA_DIR / "apophis_2020_2029.npz"), centre="sun", target=20099942)
