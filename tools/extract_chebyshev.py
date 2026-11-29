"""Extract the Chebyshev coefficients of a type-2 SPK (JPL DE short ephemeris) for a time window into one .npz file.

    python tools/extract_chebyshev.py de432s.bsp didi/data/de432s_2000_2050.npz --start 2000-01-01 --end 2100-01-01

Per segment (centre -> target) the file holds, under the key `c<centre>_t<target>`:
    coef   (records, 3, n_coef)  coefficients in km, ascending degree (x, y, z)
    init   epoch of the first record [s past J2000, TDB]
    intlen length of every record [s]
The window is widened to whole records and cut at the end of the kernel (a message says so). Positions only: the SPK has no GM values.
"""
from __future__ import annotations
import argparse, datetime as dt
import numpy as np
from jplephem.spk import SPK

J2000 = dt.datetime(2000, 1, 1, 12)


def seconds_past_j2000(text: str) -> float:
    return (dt.datetime.fromisoformat(text) - J2000).total_seconds()


def extract(bsp: str, start: str, end: str) -> tuple[dict, list]:
    kernel, out, log = SPK.open(bsp), {}, []
    t0, t1 = seconds_past_j2000(start), seconds_past_j2000(end)
    for seg in kernel.segments:
        init, intlen, coef = seg._data
        coef = np.ascontiguousarray(np.moveaxis(seg.load_array()[2], 0, 1))   # (3, records, n_coef) -> (records, 3, n_coef), ascending degree
        n = coef.shape[0]
        first = int(max(np.floor((t0 - init) / intlen), 0))
        last = int(min(np.ceil((t1 - init) / intlen), n))                    # exclusive
        out[f"c{seg.center}_t{seg.target}_coef"] = coef[first:last]
        out[f"c{seg.center}_t{seg.target}_init"] = np.float64(init + first * intlen)
        out[f"c{seg.center}_t{seg.target}_intlen"] = np.float64(intlen)
        log.append((seg.center, seg.target, last - first, coef.shape[2], init + first * intlen, init + last * intlen))
    return out, log


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bsp"); ap.add_argument("out"); ap.add_argument("--start", default="2000-01-01"); ap.add_argument("--end", default="2100-01-01")
    a = ap.parse_args()
    data, log = extract(a.bsp, a.start, a.end)
    np.savez_compressed(a.out, **data)
    ep = lambda s: (J2000 + dt.timedelta(seconds=float(s))).strftime("%Y-%m-%d %H:%M")
    for c, t, n, k, s0, s1 in log:
        print(f"{c:>3} -> {t:<3} {n:>5} records x {k:>2} coefficients  {ep(s0)} .. {ep(s1)}")
