"""Final-state sensitivities to the burns, and a finite-difference check."""
import numpy as np
exec(open("examples/manoeuvres_simple.py").read().split("# 4. SENSITIVITIES")[0])   # arcs, prop, x0, srp, dv, end

states, J = prop.sensitivities(x0, srp, dv, t_out=[end], columns=("dv1", "dv2"))
J = np.asarray(J)[0]                       # (6, 6): rows = final [x y z vx vy vz], cols = [dv1 x y z, dv2 x y z]

rows = ["x [km]", "y [km]", "z [km]", "vx [km/s]", "vy [km/s]", "vz [km/s]"]
cols = ["dv1x", "dv1y", "dv1z", "dv2x", "dv2y", "dv2z"]
np.set_printoptions(linewidth=140, precision=4, suppress=False)
print("J = d(final state)/d(dv)   units: [km or km/s] per [km/s]\n")
print(f"{'':10s}" + "".join(f"{c:>12s}" for c in cols))
for r, row in zip(rows, J):
    print(f"{r:10s}" + "".join(f"{v:12.4e}" for v in row))

# Finite-difference check on burn 1 y and burn 2 z (central, 1 mm/s)
h = 1e-6
def final(d): return np.asarray(prop(x0, srp, d, t_out=[end]))[0]
for k, (i, ax) in enumerate([(0, 1), (1, 2)]):
    dp = [d.copy() for d in dv]; dm = [d.copy() for d in dv]
    dp[i][ax] += h; dm[i][ax] -= h
    fd = (final(dp) - final(dm)) / (2 * h)
    col = 3 * i + ax
    print(f"\nFD check {cols[col]}: max |J - FD| / |FD| = {np.max(np.abs(J[:, col] - fd) / np.abs(fd)):.1e}")
