"""Release from an upper stage into a heliocentric trajectory; 6 months; plotted Earth- and Sun-centred."""
import datetime as dt
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import orbprop
from orbprop.ephemeris import Ephemeris, body_gm
from orbprop.forces import ForceModel
from orbprop.integrate import Arc, Propagator

orbprop.enable_cache()
eph = Ephemeris.load()
mu = body_gm("earth")
AU = 149597870.7
DAY = 86400.0
J2000 = dt.datetime(2000, 1, 1, 12)
t0 = (dt.datetime(2029, 3, 1) - J2000).total_seconds()        # release epoch [s past J2000]

# --- release state (Earth-centred, ICRF, km and km/s) ------------------------------------------------
r0 = 100_000.0                                                  # distance from Earth at release
v_inf = 1.0                                                     # hyperbolic excess speed
vE = np.asarray(eph.velocity("earth", t0) - eph.velocity("sun", t0))
u = vE / np.linalg.norm(vE)                                     # release along Earth's heliocentric velocity
x0 = np.r_[r0 * u, np.sqrt(v_inf**2 + 2 * mu / r0) * u]

# --- propagator: Earth-centred for the first 20 days, then Sun-centred ----------------------------------------
# Sun and Moon act on the craft while Earth-centred; Earth and Moon act on it while Sun-centred. The state is switched
# automatically at the arc boundary. Far from Earth the Sun-centred form is the well-conditioned one: the Earth-centred
# form needs very small steps, because the Sun's large direct and indirect accelerations nearly cancel.
earth_model = ForceModel("earth", ("sun", "moon"), None, True, ("earth", "moon"))
sun_model = ForceModel("sun", ("earth", "moon"), None, True, ("earth", "moon"))
e_edges = np.array([0, 0.5, 2, 5, 10, 20]) * DAY
s_edges = np.array([20, 40, 80, 130, 183]) * DAY
radius = lambda s: max(r0, 3.0 * 3e5 * (s / DAY) ** 0.9 + r0)            # rough distance from Earth, to size the step
arcs = [Arc(earth_model, t0 + a, t0 + b, nominal_radius_km=radius(a), step_factor=0.01) for a, b in zip(e_edges[:-1], e_edges[1:])]
arcs += [Arc(sun_model, t0 + a, t0 + b, nominal_radius_km=AU, step_factor=0.05) for a, b in zip(s_edges[:-1], s_edges[1:])]
prop = Propagator(arcs, eph, output_frame="sun")                # output is Sun-centred
no_burns = [np.zeros(3)] * (len(arcs) - 1)                      # an impulse slot at each arc boundary; all zero here
srp_coeff = 0.01                                                # area*Cr/mass [m^2/kg]

# Step-size control: tune the number of steps of each arc to a local tolerance (1 m, 1 mm/s) on the nominal state, then check against the half step
prop, rep = prop.tune(x0, srp_coeff, no_burns)
print(rep.summary())

t_out = t0 + np.arange(0, 183.0, 0.5) * DAY
r_sun_frame = np.asarray(prop(x0, srp_coeff, no_burns, t_out=t_out))[:, :3]       # (T, 3), Sun-centred

# --- Earth-centred: subtract the Earth's position relative to the Sun ---------------------------------------
earth_wrt_sun = np.stack([np.asarray(eph.position("earth", t) - eph.position("sun", t)) for t in t_out])
moon_wrt_earth = np.stack([np.asarray(eph.position("moon", t) - eph.position("earth", t)) for t in t_out])
r_earth_frame = r_sun_frame - earth_wrt_sun

# --- plots --------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
a = ax[0]
a.plot(r_earth_frame[:, 0] / 1e6, r_earth_frame[:, 1] / 1e6, label="spacecraft")
a.plot(moon_wrt_earth[:, 0] / 1e6, moon_wrt_earth[:, 1] / 1e6, color="gray", lw=0.8, label="Moon")
a.plot(0, 0, "o", color="tab:blue", label="Earth")
a.set(xlabel="x ICRF [1e6 km]", ylabel="y ICRF [1e6 km]", title="Earth-centred", aspect="equal"); a.legend()
a = ax[1]
a.plot(r_sun_frame[:, 0] / AU, r_sun_frame[:, 1] / AU, label="spacecraft")
a.plot(earth_wrt_sun[:, 0] / AU, earth_wrt_sun[:, 1] / AU, color="tab:blue", lw=0.8, label="Earth")
a.plot(0, 0, "o", color="gold", ms=9, label="Sun")
a.set(xlabel="x ICRF [AU]", ylabel="y ICRF [AU]", title="Sun-centred", aspect="equal"); a.legend()
fig.savefig("deep_space_release.png", dpi=120)
t_chk = t0 + np.array([20, 60, 120, 183]) * DAY
print(prop.check(x0, srp_coeff, no_burns, t_out=t_chk).summary().splitlines()[-1])
print("final distance from Earth: %.3g km, from Sun: %.4f AU" % (np.linalg.norm(r_earth_frame[-1]), np.linalg.norm(r_sun_frame[-1]) / AU))

# =====================================================================================================
# Launcher dispersion: Monte Carlo around the nominal release state
# =====================================================================================================
rng = np.random.default_rng(1)
N = 200
sigma_pos = 5.0          # km, 1-sigma per axis at release (assumed, illustrative)
sigma_vel = 0.001        # km/s (1 m/s), 1-sigma per axis (assumed, illustrative)
X = x0 + rng.normal(size=(N, 6)) * np.r_[[sigma_pos] * 3, [sigma_vel] * 3]
dv_none = [np.zeros((N, 3))] * (len(arcs) - 1)
runs = np.asarray(prop(X, np.full(N, srp_coeff), dv_none, t_out=t_out, chunk=100))      # (N, T, 6)

d = runs[:, :, :3] - r_sun_frame[None]                           # deviation from nominal (the same in either centre)
days = (t_out - t0) / DAY
sig = d.std(axis=0)                                              # (T, 3) per-axis 1-sigma
mag = np.linalg.norm(d, axis=2)                                  # (N, T)

fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
a = ax[0]
for k in range(N):
    a.plot(runs[k, :, 0] / 1e6, runs[k, :, 1] / 1e6, color="tab:blue", lw=0.3, alpha=0.4)
a.set(xlabel="x ICRF [1e6 km]", ylabel="y ICRF [1e6 km]", title=f"Sun-centred, {N} samples", aspect="equal")
a = ax[1]
a.semilogy(days, np.percentile(mag, 50, axis=0), label="median")
a.semilogy(days, np.percentile(mag, 99.7, axis=0), label="99.7th percentile")
a.set(xlabel="days since release", ylabel="position deviation from nominal [km]", title="Growth of the dispersion"); a.legend(); a.grid(alpha=0.3)
a = ax[2]
end = d[:, -1, :]
a.scatter(end[:, 0] / 1e3, end[:, 1] / 1e3, s=8)
a.set(xlabel="x deviation [1e3 km]", ylabel="y deviation [1e3 km]", title="Position error after 183 days (ICRF x-y)", aspect="equal"); a.grid(alpha=0.3)
fig.savefig("deep_space_release_dispersion.png", dpi=120)
print("1-sigma per-axis at 183 d [km]:", np.round(sig[-1], 0), "; 99.7th percentile |dr|: %.3g km" % np.percentile(mag[:, -1], 99.7))

# =====================================================================================================
# Linear (sensitivity) covariance: J = d x(t) / d x0 from the integrator (forward-mode AD), P(t) = J P0 J^T
# =====================================================================================================
_, J = prop.sensitivities(x0, srp_coeff, no_burns, t_out=t_out, columns=("state",))     # (T, 6, 6)
J = np.asarray(J)
P0 = np.diag(np.r_[[sigma_pos**2] * 3, [sigma_vel**2] * 3])
Pt = np.einsum("tij,jk,tlk->til", J, P0, J)                       # (T, 6, 6)
Pr = Pt[:, :3, :3]                                                # position block

# compare with the Monte Carlo at the final epoch
P_mc = np.cov(d[:, -1, :].T)
ev_lin, V_lin = np.linalg.eigh(Pr[-1]); ev_mc = np.linalg.eigvalsh(P_mc)
print("final 1-sigma semi-axes [km]  linear:", np.round(np.sqrt(ev_lin[::-1]), 0), " Monte Carlo:", np.round(np.sqrt(ev_mc[::-1]), 0))
print("per-axis 1-sigma [km]         linear:", np.round(np.sqrt(np.diag(Pr[-1])), 0), " Monte Carlo:", np.round(sig[-1], 0))
frac = np.mean(np.einsum("ni,ij,nj->n", d[:, -1], np.linalg.inv(Pr[-1]), d[:, -1]) < 7.815)   # chi2(3 dof) 95 %
print("fraction of samples inside the linear 95%% ellipsoid: %.2f (expect 0.95)" % frac)

# --- 3D cloud with the propagated error ellipsoid (3-sigma) ------------------------------------------------
sc = 1e3                                                          # plot in 1e3 km
uu, vv = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
sphere = np.stack([np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv)], axis=-1)   # unit sphere
ell = 3.0 * (sphere * np.sqrt(ev_lin)) @ V_lin.T                  # 3-sigma ellipsoid, axes along the eigenvectors
fig = plt.figure(figsize=(8.5, 7.5))
ax3 = fig.add_subplot(111, projection="3d")
ax3.scatter(*(end / sc).T, s=8, color="tab:blue", label=f"{N} Monte Carlo samples")
ax3.plot_wireframe(ell[..., 0] / sc, ell[..., 1] / sc, ell[..., 2] / sc, color="tab:red", lw=0.4, alpha=0.5)
ax3.plot([], [], color="tab:red", label="linear 3-sigma ellipsoid")
for k in range(3):                                                # principal axes
    a_ = 3 * np.sqrt(ev_lin[k]) * V_lin[:, k] / sc
    ax3.plot([-a_[0], a_[0]], [-a_[1], a_[1]], [-a_[2], a_[2]], color="k", lw=1)
ax3.set(xlabel="x [1e3 km]", ylabel="y [1e3 km]", zlabel="z [1e3 km]", title="Position error after 183 days (ICRF axes)"); ax3.legend()
ax3.set_box_aspect(np.ptp(ell.reshape(-1, 3) / sc, axis=0))
fig.savefig("deep_space_release_ellipsoid.png", dpi=120)
