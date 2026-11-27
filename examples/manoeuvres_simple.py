"""Manoeuvres in orbprop: a coast with two impulsive burns, 200 days around the Sun."""
import numpy as np
from orbprop.ephemeris import Ephemeris
from orbprop.forces import ForceModel
from orbprop.integrate import Arc, Propagator

DAY = 86400.0
eph = Ephemeris.load()
sun = ForceModel("sun", third_bodies=("earth", "jupiter"), srp=True)        # one force model; arcs may use different ones

# Start: Earth's heliocentric state at t0, shifted 1e6 km away and sped up by 2 km/s (an outbound transfer).
t0 = 9.0e8
earth = np.asarray(eph.state("earth", t0) - eph.state("sun", t0))
x0 = earth + np.r_[1.0e6, 0, 0, 2.0 * earth[3:] / np.linalg.norm(earth[3:])]

# 1. ARCS: one per stretch between burns. A burn happens where two arcs meet, so the epochs are the arc edges.
burn1, burn2, end = t0 + 60 * DAY, t0 + 140 * DAY, t0 + 200 * DAY
edges = [t0, burn1, burn2, end]
arcs = [Arc(sun, a, b, step=1 * DAY) for a, b in zip(edges[:-1], edges[1:])]
prop = Propagator(arcs, eph, output_frame="sun")

# 2. IMPULSES: one velocity change [km/s] per burn, in ICRF axes. dv[i] is applied where arc i meets arc i+1.
dv = [np.array([0.0, 0.020, 0.0]),          # burn 1: 20 m/s along +y
      np.array([-0.010, 0.0, 0.005])]       # burn 2: 11 m/s

# 3. PROPAGATE: states at any epochs inside the arcs (any order). Args: state, SRP coefficient Cr*A/m [m^2/kg], impulses.
srp = 0.01
t_out = np.array([burn1 - 1, burn1, end])   # just before burn 1, at burn 1, the end
x = prop(x0, srp, dv, t_out=t_out)          # shape (3, 6): position [km], velocity [km/s]
print("velocity just before / at burn 1 [km/s]:", np.round(x[0, 3:], 6), np.round(x[1, 3:], 6))   # the epoch of a burn returns the state AFTER it
print("final position [km]:", np.round(x[2, :3]))

# 4. SENSITIVITIES: how the final state moves with each burn. Columns are named; "dv1" = burn 1 (3 columns), "dv2" = burn 2.
states, J = prop.sensitivities(x0, srp, dv, t_out=[end], columns=("dv1", "dv2"))      # J: (1, 6, 6)
print("final position change per 1 m/s of burn 1 along y:", np.round(np.asarray(J)[0, :3, 1] * 1e-3, 1), "km")

# 5. MANY SAMPLES AT ONCE: give per-sample impulses with a leading axis N (a state of shape (N, 6) too).
N = 100
rng = np.random.default_rng(1)
X = np.tile(x0, (N, 1))
DV = [d + rng.normal(0, 1e-5, (N, 3)) for d in dv]              # 1 cm/s execution error per axis on each burn
xs = prop(X, srp, DV, t_out=[end])                                # (N, 1, 6)
print("final position scatter (1 sigma per axis) [km]:", np.round(np.asarray(xs)[:, 0, :3].std(axis=0), 1))
