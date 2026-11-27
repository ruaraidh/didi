"""Fit an OEM file to a Chebyshev segment and save it:  python tools/oem_to_segment.py apophis.oem data/apophis_2020_2029.npz --t-end 2029-04-11"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orbprop.ephemeris import Ephemeris, add_oem_body, save_segment
from orbprop.ephemeris.oem import _seconds

ap = argparse.ArgumentParser(); ap.add_argument("oem"); ap.add_argument("out"); ap.add_argument("--name", default="body")
ap.add_argument("--centre", default="sun"); ap.add_argument("--intlen-days", type=float, default=2.0); ap.add_argument("--n-coef", type=int, default=16)
ap.add_argument("--t-end", default=None, help="ISO epoch (TDB) at which the segment ends")
a = ap.parse_args()
eph, rep = add_oem_body(Ephemeris.load(), a.oem, a.name, a.centre, a.intlen_days * 86400.0, a.n_coef, None if a.t_end is None else _seconds(a.t_end))
save_segment(a.out, eph.segment(*eph.keys[-1]), **{k: v for k, v in rep.items()})
print(rep)
