"""Throughput of the propagator: samples per second, forward and with derivatives, for a few force models.

    python tools/benchmark.py [--n 1000] [--days 5] [--chunk 0] [--derivatives 200]

Times are the steady state of a second call (compile excluded; the first call is reported separately). One shared start epoch (case A)."""
import argparse
import time

import jax
import numpy as np

import orbprop
from orbprop import DATA_DIR
from orbprop.ephemeris import Ephemeris
from orbprop.forces import ForceModel
from orbprop.gravity import load_shadr
from orbprop.integrate import Arc, Propagator


def timed(fn):
    t = time.time(); r = fn(); jax.block_until_ready(r); return time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--days", type=float, default=5.0)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--derivatives", type=int, default=200, help="samples for the derivative timing")
    a = ap.parse_args()
    eph = Ephemeris.load()
    earth = {d: load_shadr(DATA_DIR / "gravity" / "earth_n80.tab", degree=d, name="earth") for d in (2, 8)}
    models = {
        "point mass + Sun + Moon": ForceModel("earth", ("sun", "moon")),
        "+ SRP, shadow (Earth, Moon)": ForceModel("earth", ("sun", "moon"), None, True, ("earth", "moon")),
        "+ harmonics 2x2": ForceModel("earth", ("sun", "moon"), earth[2], True, ("earth", "moon")),
        "+ harmonics 8x8": ForceModel("earth", ("sun", "moon"), earth[8], True, ("earth", "moon")),
    }
    t0 = 3.0e8
    rng = np.random.default_rng(0)
    X = np.tile(np.array([42164.0, 0, 0, 0, 3.07, 0.3]), (a.n, 1)) + rng.normal(0, 1, (a.n, 6)) * np.array([1, 1, 1, 1e-4, 1e-4, 1e-4])
    t = t0 + np.linspace(0, a.days * 86400.0, 11)
    chunk = a.chunk or None
    print(f"{a.n} samples, {a.days} days, step factor 0.1 at 40000 km, 11 outputs, devices {jax.devices()}")
    print(f"{'model':32s} {'steps':>6s} {'first [s]':>10s} {'forward [s]':>12s} {'samples/s':>10s} {'derivs/s':>10s}")
    for name, m in models.items():
        P = Propagator([Arc(m, t0, t0 + a.days * 86400.0, nominal_radius_km=40000.0, step_factor=0.1)], eph)
        first = timed(lambda: P(X, 0.02, t_out=t, chunk=chunk))
        fwd = timed(lambda: P(X, 0.02, t_out=t, chunk=chunk))
        nd = min(a.derivatives, a.n)
        timed(lambda: P.sensitivities(X[:nd], 0.02, t_out=t, chunk=chunk))
        der = timed(lambda: P.sensitivities(X[:nd], 0.02, t_out=t, chunk=chunk))
        print(f"{name:32s} {P.n_steps[0]:6d} {first:10.1f} {fwd:12.2f} {a.n / fwd:10.0f} {nd / der:10.0f}")


if __name__ == "__main__":
    main()
