"""python l2_run.py SCEN [TAU_DAYS]  (SCEN = A or B): full staged optimisation for one scenario -> l2_results_<SCEN>.json / .npz.
1. scan the perigee epoch over one lunation (1-day steps, warm-started), 2. refine the best epoch (0.25-day steps), 3. gradient refinement of the bounded orbit
(least squares on the sensitivities), 4. Monte Carlo polish in the full model, 5. correction-manoeuvre sizing for dispersed launches."""
import sys, json, time, numpy as np
import l2_staged as S

scen = sys.argv[1]
if len(sys.argv) > 2: S.SCENARIOS[scen]["tau"] = float(sys.argv[2]) * 86400.0
t00 = time.time(); t_first = S.to_s(S.dt.datetime(2029, 3, 1)); out = dict(scenario=scen, tau_days=S.SCENARIOS[scen]["tau"] / 86400.0, launcher=S.SCENARIOS[scen]["name"])
print(f"=== scenario {scen}: {S.SCENARIOS[scen]['name']}, burn {out['tau_days']:.3f} d after perigee")
scan = S.scan(scen, t_first, 29, 1.0)
dvs = np.array([r["dvnorm"] for r in scan]); k = int(np.argmin(dvs))
print(f"coarse scan best: {S.to_dt(scan[k]['t_p']):%Y-%m-%d} |dv| {dvs[k]:.2f} m/s")
# for flat minima (dv = 0 for A) prefer the middle of the minimal plateau
if scen == "A":
    plateau = np.where(dvs < dvs.min() + 0.05)[0]
    if len(plateau) > 2: k = int(plateau[len(plateau) // 2])
fine = S.scan(scen, scan[max(k - 1, 0)]["t_p"], 2.0, 0.25, verbose=False)
fd = np.array([r["dvnorm"] for r in fine]); kf = int(np.argmin(fd)) if scen == "B" else int(np.argmin(np.abs(np.arange(len(fine)) - len(fine) // 2)))
best = fine[kf]; print(f"fine scan: epoch {S.to_dt(best['t_p']):%Y-%m-%d %H:%M} |dv| {best['dvnorm']:.3f} m/s  phi {np.degrees(best['phi']):.2f}  T_g {best['T_g']:.2f} d  C3 {best['C3']:.3f}")
z0 = np.concatenate([best["dv"] * 1e3, [np.degrees(best["phi"])], [best["C3"]] if S.SCENARIOS[scen]["C3_range"] else []])
T = S.Tube(scen, best["t_p"], best["T_g"]); z1 = T.refine_ls(z0, verbose=True)
# multi-start: the ballistic (dv ~ 0) solution of A is not bounded for a full L2 orbit; kick the start and keep the bounded solution with the smallest dv
rng = np.random.default_rng(3); cand = [z1]; kick = np.array([3.0, 3.0, 3.0, 3.0, 0.03][:len(z0)])
for k in range(16):
    zs = z1 + rng.standard_normal(len(z0)) * kick
    if len(zs) > 4: zs[4] = min(max(zs[4], -1.5), -0.6)
    cand.append(T.refine_ls(zs, max_nfev=40))
def _score(z):
    rr = np.linalg.norm(T.eval(z)[0], axis=1); return (np.inf if rr.max() > S.RHO_MAX else np.linalg.norm(z[:3])), rr.max()
sc = [_score(z) for z in cand]; ib = int(np.argmin([a for a, _ in sc])) if np.isfinite(min(a for a, _ in sc)) else int(np.argmin([b for _, b in sc]))
print(f"multi-start: {sum(np.isfinite(a) for a, _ in sc)}/{len(cand)} bounded; chosen |dv| {np.linalg.norm(cand[ib][:3]):.2f} m/s, max rho {sc[ib][1]/1e3:,.0f}e3 km"); z1 = cand[ib]
print(f"gradient-refined: |dv| {np.linalg.norm(z1[:3]):.3f} m/s, dz {np.round(z1 - z0, 3)}")
z2, f2, hist = S.mc_polish(scen, best["t_p"], z1, best["T_g"])
E = S.Ensemble(scen, best["t_p"]); pos = E.run(z2[None]); ex, rho = E.exit_time(pos, best["T_g"])
print(f"final: |dv| {np.linalg.norm(z2[:3]):.3f} m/s, exit time after the gate {ex[0]:.0f} d, max distance from L2 after the gate {rho[0, E.t_grid > E.t_burn + best['T_g']*86400].max()/1e3:,.0f}e3 km")
tcm = {}
for day in (1.0, 2.0, 4.0, 8.0, 12.0):
    d, ex_n, tt = S.tcm_sizing(scen, best["t_p"], z2, best["T_g"], tcm_day=day)
    tcm[f"{tt:.2f}"] = dict(median=float(np.median(d)), p90=float(np.percentile(d, 90)), p99=float(np.percentile(d, 99)), exit_median=float(np.median(ex_n)))
    print(f"correction at day {tt:5.2f}: |dv| median {np.median(d):6.2f}  90 % {np.percentile(d,90):6.2f}  99 % {np.percentile(d,99):6.2f} m/s")
out.update(epoch_perigee=str(S.to_dt(best["t_p"])), epoch_burn=str(S.to_dt(best["t_p"] + S.SCENARIOS[scen]["tau"])), dv_ms=[float(x) for x in z2[:3]], dv_norm_ms=float(np.linalg.norm(z2[:3])),
           phi_deg=float(z2[3]), C3=float(z2[4]) if len(z2) > 4 else float(S.SCENARIOS[scen]["C3"]), gate_T_g_days=best["T_g"], stage1_dv_ms=float(best["dvnorm"]),
           mc_history=[list(map(float, h)) for h in hist], exit_after_gate_days=float(ex[0]), max_rho_km=float(rho[0, E.t_grid > E.t_burn + best["T_g"] * 86400].max()), tcm=tcm,
           scan=[dict(epoch=str(S.to_dt(r["t_p"])), dv_ms=r["dvnorm"], phi_deg=float(np.degrees(r["phi"])), T_g=r["T_g"], C3=r["C3"]) for r in scan], runtime_s=time.time() - t00)
json.dump(out, open(f"l2_results_{scen}.json", "w"), indent=1)
np.savez(f"l2_results_{scen}.npz", t_grid=E.t_grid, pos=pos[0], z=z2, t_p=best["t_p"], t_burn=E.t_burn, rho=rho[0])
print(f"total run time {time.time()-t00:.0f} s")
