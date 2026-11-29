"""Time scales: TDB (didi's time, seconds past J2000) to UTC and to UT1, for the Earth's rotation (`didi.orientation.earth`).

    tdb_minus_utc(t)        # [s] at TDB seconds past J2000 `t` (array or scalar, traceable): 32.184 s + TAI-UTC + (TDB-TT)
    ut1_seconds(t)          # UT1 seconds past 2000-01-01 12:00 UT1, with UT1 taken as UTC (|UT1 - UTC| < 0.9 s by the IERS rule)

TAI - UTC is the IERS leap-second table (Bulletin C), from 1972; after the last entry (2017-01-01, 37 s) it is held at 37 s. TT = TAI + 32.184 s.
TDB - TT is the two largest periodic terms (1.657 ms and 14 us, of the Earth's orbit), good to about 30 us. UTC is counted in SI seconds of
86400 per day; inside a leap second (23:59:60) UTC is not representable and the result jumps by 1 s at its end, as the table does.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from .constants import DAY_S

TT_MINUS_TAI_S = 32.184

# (UTC date of the step, TAI - UTC from that date on [s]): IERS Bulletin C
LEAP_SECONDS = (
    ((1972, 1, 1), 10), ((1972, 7, 1), 11), ((1973, 1, 1), 12), ((1974, 1, 1), 13), ((1975, 1, 1), 14), ((1976, 1, 1), 15), ((1977, 1, 1), 16),
    ((1978, 1, 1), 17), ((1979, 1, 1), 18), ((1980, 1, 1), 19), ((1981, 7, 1), 20), ((1982, 7, 1), 21), ((1983, 7, 1), 22), ((1985, 7, 1), 23),
    ((1988, 1, 1), 24), ((1990, 1, 1), 25), ((1991, 1, 1), 26), ((1992, 7, 1), 27), ((1993, 7, 1), 28), ((1994, 7, 1), 29), ((1996, 1, 1), 30),
    ((1997, 7, 1), 31), ((1999, 1, 1), 32), ((2006, 1, 1), 33), ((2009, 1, 1), 34), ((2012, 7, 1), 35), ((2015, 7, 1), 36), ((2017, 1, 1), 37))


def _jd(y: int, m: int, d: int) -> float:
    """Julian date of 0h of a Gregorian calendar date."""
    a = (14 - m) // 12
    yy, mm = y + 4800 - a, m + 12 * a - 3
    return d + (153 * mm + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045 - 0.5


# the steps as TAI seconds past J2000 (2000-01-01 12:00, counted like UTC: 86400 s per day), and the value from each step on
_STEP_UTC = np.array([(_jd(*d) - 2451545.0) * DAY_S for d, _ in LEAP_SECONDS])
_DAT = np.array([float(v) for _, v in LEAP_SECONDS])
_STEP_TAI = _STEP_UTC + _DAT


def tdb_minus_tt(t):
    """TDB - TT [s] at `t` [s past J2000; TT or TDB, the difference is below 2 ms]: the two largest periodic terms."""
    g = jnp.deg2rad(357.53 + 0.98560028 * (jnp.asarray(t, jnp.float64) / DAY_S))
    return 0.001657 * jnp.sin(g) + 0.000014 * jnp.sin(2.0 * g)


def tai_minus_utc(tai):
    """TAI - UTC [s] at TAI seconds past J2000 `tai` (the table's first value before 1972, its last after 2017)."""
    k = jnp.searchsorted(jnp.asarray(_STEP_TAI), jnp.asarray(tai, jnp.float64), side="right")
    return jnp.asarray(_DAT)[jnp.clip(k - 1, 0, len(_DAT) - 1)]


def tdb_minus_utc(t):
    """TDB - UTC [s] at TDB seconds past J2000 `t`."""
    t = jnp.asarray(t, jnp.float64)
    tai = t - tdb_minus_tt(t) - TT_MINUS_TAI_S
    return TT_MINUS_TAI_S + tai_minus_utc(tai) + tdb_minus_tt(t)


def ut1_seconds(t):
    """UT1 seconds past 2000-01-01 12:00 UT1 at TDB seconds past J2000 `t`, UT1 taken as UTC."""
    t = jnp.asarray(t, jnp.float64)
    return t - tdb_minus_utc(t)


def utc_to_tdb(utc):
    """TDB seconds past J2000 at UTC seconds past 2000-01-01 12:00 UTC `utc` (86400 s per day; numpy or jax)."""
    utc = jnp.asarray(utc, jnp.float64)
    k = jnp.searchsorted(jnp.asarray(_STEP_UTC), utc, side="right")
    tt = utc + jnp.asarray(_DAT)[jnp.clip(k - 1, 0, len(_DAT) - 1)] + TT_MINUS_TAI_S
    return tt + tdb_minus_tt(tt)
