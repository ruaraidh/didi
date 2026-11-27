import numpy as np
from orbprop import DATA_DIR
from orbprop.ephemeris import Ephemeris, read_oem, with_apophis
from orbprop.forces import ForceModel
from orbprop.integrate import Arc, Propagator

eph = Ephemeris.load()
oem = read_oem("examples/data/spacecraft.oem")
sun = ForceModel("sun", ("mercury", "venus", "earth", "moon", "mars", "jupiter", "saturn"), srp=True)

# 1. arcs: one per stretch between manoeuvres, contiguous in time. A manoeuvre is the boundary between two arcs.
b4, b5, b6 = oem[4], oem[5], oem[6]
edges = [b4["t"][0], b5["t"][0], b6["t"][0], b6["t"][-1]]                 # start, burn 2 (38 m/s), burn 3 (1529 m/s), end
arcs = [Arc(sun, a, e, step=(e - a) / n, srp_scale=s)                      # srp_scale: m0 / m after each burn (Cr*A/m changes)
        for (a, e), n, s in zip(zip(edges[:-1], edges[1:]), (60, 80, 10), (1.0046, 1.0184, 1.7637))]
prop = Propagator(arcs, eph, output_frame="sun")

# 2. impulses: one 3-vector per boundary (km/s, ICRF axes), added to the velocity at the END of arc i
dv = [b5["x"][0, 3:] - b4["x"][-1, 3:],          # 10-21, from the OEM's own jump
      b6["x"][0, 3:] - b5["x"][-1, 3:]]          # 2029-02-12, the rendezvous burn
print("dv [m/s]:", [round(float(np.linalg.norm(d)) * 1e3, 4) for d in dv])

# 3. propagate: states at any epochs inside the arcs; the epoch of a boundary returns the state AFTER the burn
t_out = np.array([b5["t"][0] + 10 * 86400.0, b6["t"][0], b6["t"][-1]])
x0, k = b4["x"][0], 0.008559                       # Cr*A/m at the start mass, with the fitted 1.039 calibration
prop, _ = prop.tune(x0, k, dv, tol_pos=1e-3, tol_vel=1e-6)           # sets the step counts from the local error estimate; keeps the arcs, impulses and srp_scale
x = prop(x0, k, dv, t_out=t_out)                  # (3, 6)
print("final position error vs OEM [km]:", float(np.linalg.norm(np.asarray(x)[-1, :3] - b6["x"][-1, :3])))

# 4. derivatives with respect to the manoeuvres (the design variables): columns "dv1", "dv2", "tau1", "tau2", "epoch"
states, J = prop.sensitivities(x0, k, dv, t_out=t_out[-1:], columns=("dv1", "dv2", "tau1", "tau2"))
print("J shape", np.asarray(J).shape, " d(final pos)/d(dv2) [km per km/s]:\n", np.round(np.asarray(J)[0, :3, 3:6], 3))

# 5. many samples at once (launcher / execution errors on the burns): per-sample dv (N, 3)
rng = np.random.default_rng(0)
X = np.tile(x0, (200, 1)); DV = [np.tile(d, (200, 1)) + rng.normal(0, 1e-5, (200, 3)) for d in dv]      # 1 cm/s per axis execution error
xs = prop(X, k, DV, t_out=t_out[-1:], chunk=None)
print("dispersion of the final position (1 sigma per axis) [km]:", np.round(np.asarray(xs)[:, 0, :3].std(axis=0), 1))
