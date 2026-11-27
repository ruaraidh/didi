"""Builds 04_l2_staged.ipynb (python build_l2_notebook.py; executed with jupyter nbconvert --execute --inplace)."""
import nbformat as nbf
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# Staged optimisation to a bounded Sun-Earth L2 orbit

Two launch scenarios, one lunation of launch epochs (2029-03-01 + 29 d):

* **A** - the launcher delivers an escape-type orbit (virtual perigee, C3 free in the invented range -1.5 .. -0.6 km²/s²); the spacecraft makes a correction 1 d after perigee.
* **B** - the launcher delivers GTO (perigee 6678 km); the spacecraft burns 120 s after perigee.

Stages (`l2_staged.py`, driver `l2_run.py`):
1. **Linear stage** - the trajectory is linearised in the burn vector, perigee direction, [C3] and gate time with the propagator sensitivities; a least-squares feasibility solve then a minimum-|dv| solve puts the state on the stable manifold of L2 (unstable amplitude *u* = 0). Warm-started epoch by epoch over the lunation.
2. **Gradient refinement + multi-start** - least squares on the real trajectory relative to L2 over 190 d (nulls the growing mode); random kicks of the start and the bounded solution with the smallest dv is kept (needed for A: the ballistic dv ~ 0 solutions leave after ~77 d).
3. **Monte Carlo polish** - 500 samples per round along the soft singular directions, full model, keep the smallest dv that stays within 1.5e6 km of L2 and > 3e5 km from Earth for 190 d after the gate.
4. **Correction sizing** - dispersed ensemble (0.2 % magnitude, 0.2° pointing, 1 km, 1 mm/s, SRP 10 %); least-squares correction dv at 1..12 d after the burn.

Run times (measured, one CPU): A 434 s, B 517 s. This notebook reads the stored results; set `RERUN = True` to regenerate them (about 16 min for both)."""),
code("""import json, subprocess, numpy as np, matplotlib.pyplot as plt
RERUN = False
if RERUN:
    for args in (["A", "1"], ["B"]): subprocess.run(["python", "l2_run.py", *args], check=True)
R = {s: json.load(open(f"l2_results_{s}.json")) for s in "AB"}
N = {s: np.load(f"l2_results_{s}.npz") for s in "AB"}
for s in "AB":
    r = R[s]; print(f"{s}: {r['launcher']}")
    print(f"   perigee {r['epoch_perigee']}, burn {r['epoch_burn']}, dv {np.round(r['dv_ms'],2)} m/s (|dv| {r['dv_norm_ms']:.2f}), phi {r['phi_deg']:.1f} deg, C3 {r['C3']:.3f}, gate {r['gate_T_g_days']:.1f} d")
    print(f"   bounded for {r['exit_after_gate_days']:.0f} d after the gate, max distance {r['max_rho_km']/1e3:,.0f}e3 km, run time {r['runtime_s']:.0f} s")"""),
md("## Stage 1: minimum dv over the launch window (linear stage)"),
code("""fig, ax = plt.subplots(figsize=(7, 3.5))
for s, c in (("A", "C0"), ("B", "C1")):
    sc = R[s]["scan"]; ax.plot(range(len(sc)), [r["dv_ms"] for r in sc], "o-", ms=3, c=c, label=s)
ax.set(xlabel="perigee epoch, days from 2029-03-01", ylabel="|dv| (m/s)", yscale="symlog"); ax.axhline(0, c="k", lw=.5); ax.legend(); ax.grid(alpha=.3)
print("A: stage-1 minimum is dv = 0 (ballistic) but not bounded for one L2 orbit; B: flat ~746-750 m/s over the lunation, with a branch jump near the lunation boundary.")"""),
md("## Final trajectories: distance from L2 after the burn"),
code("""fig, ax = plt.subplots(figsize=(7, 3.5))
for s, c in (("A", "C0"), ("B", "C1")):
    m = N[s]["t_grid"] >= N[s]["t_burn"]; ax.plot((N[s]["t_grid"][m] - N[s]["t_burn"]) / 86400, N[s]["rho"][m] / 1e3, c=c, label=s)
ax.axhline(1500, c="k", ls=":", lw=1); ax.set(xlabel="days after burn", ylabel="distance from L2 (1000 km)"); ax.legend(); ax.grid(alpha=.3)"""),
md("## Monte Carlo polish history"),
code("""for s in "AB":
    print(s, " ".join(f"r{int(h[0])}:{h[1]:.2f}" for h in R[s]["mc_history"]), "m/s (|dv| of best bounded sample per round)")"""),
md("## Correction manoeuvre for dispersed launches"),
code("""fig, ax = plt.subplots(figsize=(7, 3.5))
for s, c in (("A", "C0"), ("B", "C1")):
    t = R[s]["tcm"]; d = sorted(t, key=float); x = [float(k) for k in d]
    ax.plot(x, [t[k]["median"] for k in d], "s--", c=c, label=f"{s} median"); ax.plot(x, [t[k]["p90"] for k in d], "o-", c=c, label=f"{s} 90 %"); ax.plot(x, [t[k]["p99"] for k in d], "^:", c=c, label=f"{s} 99 %")
ax.set(xlabel="correction day after burn", ylabel="correction |dv| (m/s)"); ax.legend(fontsize=7, ncol=2); ax.grid(alpha=.3)
for s in "AB":
    print(s, {k: (round(v['median'], 1), round(v['p90'], 1), round(v['p99'], 1)) for k, v in R[s]['tcm'].items()}, "(median, 90 %, 99 % in m/s)")"""),
md("""## Caveats
* Launcher limits are invented; GTO is assumed to lie in the ecliptic plane.
* "Bounded" = within 1.5e6 km of L2 and > 3e5 km from Earth for 190 d after the gate (one L2 orbit; to be revisited).
* The landscape is multimodal (B: branch jump near the lunation boundary; B's polished value depends on the bound and local minimum, 746.0 m/s with a 1e6 km bound vs 750.3 here).
* The Monte Carlo finds a narrow bounded region (about 20-25 % of the polish samples stay bounded), so the correction sizing matters as much as the nominal dv."""),
]
nb = nbf.v4.new_notebook(); nb.cells = cells; nbf.write(nb, "04_l2_staged.ipynb")
