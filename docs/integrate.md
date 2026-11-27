# Integrator (phase 5)

Fixed-step RK8 (the 12-stage Dormand-Prince coefficients of DOP853's order-8 solution, copied from gogo) in a `lax.scan`, one scan per arc, impulses at
arc boundaries, output at arbitrary epochs.

```python
from orbprop.integrate import Arc, Propagator

arcs = (Arc(model_earth, t0, t1, nominal_radius_km=42164.0, step_factor=0.1),   # step = 0.1 * sqrt(R^3/GM)
        Arc(model_moon,  t1, t2, step=300.0))                                    # or an explicit step [s]; the central body may change
prop = Propagator(arcs, output_frame="earth")       # tables built once: shared by all samples
states = prop(x0, srp_coeff=0.02, dv=[dv1], t_out=times)       # (N, T, 6); (T, 6) for a single state
```

* **Case A**: arc boundaries, impulse times and output times are common to all samples. Initial states `(N, 6)`, `srp_coeff` `(N,)` and impulses
  `(N, 3)` are per sample (scalars/(3,) broadcast).
* **Frames**: each arc is in the frame of its central body (ICRF axes). At a change of central body the state is shifted by the ephemeris state
  difference. `output_frame` expresses the output in one body's frame (default: the frame of the arc the epoch is in).
* **Impulses**: `dv[i]` is added at the end of arc `i`; an output epoch equal to a boundary returns the state after it.
* **Output at any epoch** (any order): the node states of every arc are kept, and the output is one more RK8 step of the remaining length from the node
  before the epoch. Same accuracy as the nodes, no interpolation formula, differentiable. (This replaces the Hermite dense output of the plan.)
* **Two engines.** `Propagator` (the default) runs a host loop over a few compiled kernels shared by every propagator (`integrate/kernels.py`):
  the ephemeris rows of 32 steps, 32 masked RK8 steps of all samples, the partial output step, the change of frame and impulse. The universe (ephemeris,
  gravity fields, constants, force-model structure) is compiled into them once; the mission (arcs, epoch, step counts, number of arcs, impulses, output
  epochs and their number) is runtime data. `JitPropagator` is the earlier engine, one jitted program per layout: it is the one to use when the propagation is
  itself traced by the caller (`jax.jacfwd`, `jit`, `vmap` of a function that calls it, a gradient-based optimiser), and it is a little faster per call on
  small layouts.
* **What compiles.** With `Propagator`: only a new force-model structure (central body, third bodies, harmonic field object, SRP, occulters), a new
  number of samples (use `chunk=` to fix it), a new set of derivative columns (the number of them and whether the epoch is among them), or a new
  `(sample chunk, derivative columns)` combination. A new epoch, layout, step count, number of arcs, number of impulses or number of output epochs does not.
  The persistent cache (`orbprop.enable_cache()`) keeps the kernels across sessions.

## Step size

`nominal_step(central, R, factor)` = factor sqrt(R^3 / GM): `factor` radians of mean motion at the smallest radius of the arc. The error of RK8
per step goes as factor^9; factor 0.1 gives about 1e-7 km over a few days on a 0.5-eccentric orbit, 0.05 is safe. Eccentric orbits want the
pericentre radius. The span is divided into equal steps so that the arc ends on its boundary.

## Checks

| check | result |
|---|---|
| Kepler orbit vs analytic (universal variables), 2 days, e = 0.5 | 1e-6 km, 1e-9 km/s at step factor 0.1 |
| step halving | error ratio 600 to 770 (order 8 is 256; the leading constant is still falling) |
| output between nodes / unordered epochs | same accuracy as the nodes; permuted epochs give identical results |
| impulse vs analytic Kepler restarted from the post-impulse state | 1e-6 km |
| impulse vs split integration | 1e-9 |
| cislunar, degree-8 Earth, Sun, Moon, SRP with shadow vs DOP853 (rtol 1e-13), 3 days | < 10 cm, < 0.1 mm/s |
| Earth-centred vs Earth-then-Moon-centred (point masses), 2 days | 2e-4 km: not integration error; the ephemeris Moon feels forces the model lacks |
| ensemble vs sample by sample | 1e-8 |
| `jacfwd` through arcs and impulses vs central differences | 1e-6 relative |

## Speed (2-core CPU, this machine)

Earth model with degree 8, Sun, Moon, SRP and two occulters; 14 days at 955 steps: 1000 samples with 15 output epochs in 3.4 s (about 300
samples/s, 3e6 force evaluations/s). The first call of the earlier engine compiles for about 20 s (the persistent cache removes it on later runs); see "Compile-once engine" below for the default engine. Phase 6 looks at
chunking and the cost of the derivatives.

## Step-size control: `check` and `tune`

The steps are fixed and shared by all samples, so nothing adapts them inside a run. Two tools tell you whether they are small enough and set them.

**Local estimate.** Every RK8 step also gives an error estimate from the embedded 5th and 3rd order formulas of DOP853 (Hairer, Norsett, Wanner), from the
same twelve stages (no extra force evaluations): a position error in km and a velocity error in km/s. It scales like h^8 and is not differentiated, so
it does not touch the sensitivities.

    rep = prop.check(x0, srp, dv, t_out=times, tol_pos=1e-3, tol_vel=1e-6)    # x0: (6,) or (N, 6)
    print(rep.summary())                  # worst arcs, worst sample, epoch of the worst step
    rep.ratio                             # (N, arcs): max(est_pos / tol_pos, est_vel / tol_vel); above 1 = too coarse
    rep.half_pos, rep.half_vel            # (N, T): difference to the run with every step halved, at t_out (default: the end of each arc)

* `ratio` is a *local* test. The *global* error can be larger where the dynamics amplify errors (a flyby, an unstable region); the half-step
  difference tests that. For an 8th order method the difference to the half-step run is the error of the coarse run itself, to better than 1 % (tested).
* The tolerances are per step. For a position target over n steps allow roughly target / n; the defaults, 1 m and 1 mm/s, suit targets of about 100 m
  with hundreds of steps.

**Tuning.** `prop2, rep = prop.tune(X, srp, dv, tol_pos=..., tol_vel=...)` returns a propagator with the same arcs, models and impulses whose number of
steps per arc meets the tolerances on all the samples `X` (worst case over steps and samples): arcs with a ratio above 1 are refined, arcs far below
`target` / 20 are coarsened, never by more than a factor 4 per iteration, until nothing changes (a few iterations; each builds the tables and compiles once).
The layout is the same for every sample, so the ensemble still runs in one compiled shape. Tune on a representative or bounding set of samples (the
nominal and a few extremes), then run the full ensemble with `prop2`.

* An arc dominated by one close approach (a flyby) gets many steps for it: split the arc around it (`rep.t_worst` is the epoch of the worst step).
* After a change of the force model, the arcs or the manoeuvres, tune again: the layout is only valid for the trajectories it was tuned on.
* Example (the deep-space release of `examples/`): the nominal layout of one step per arc for 160 days had a ratio of 6e8 and a half-step difference of
  3.8e5 km; `tune` raised it to 83 steps in total and the half-step difference at 183 days fell to 0.76 km.

## Epoch and impulse-time derivatives

`sensitivities` has two more groups of columns, after the impulses: `tau1 ... tauk` (the time of impulse i, in s) and `epoch` (s).

* `tau_i` is the derivative of the later states with respect to moving impulse i *later*. To first order the effect of moving an impulse by `tau` is the
  same as shifting the position at the impulse by `-dv * tau`, which is what is differentiated: exact as a derivative (it needs no new arcs). Finite moves
  are made by changing the arc boundary.
* `epoch` is the derivative with respect to a rigid shift of the ephemeris time: the initial state, the arcs, the impulses and the output times stay
  where they are *relative to the start*, while the Sun, Moon and planets (the force model, the changes of central body, the output frame) are read
  `epoch` seconds later. It is the derivative that launch-window and phasing design need. The time derivatives of the hoisted tables (body
  velocities and rotation rates) are built on first use, by forward-mode AD of the ephemeris, and only when the column is requested.
* Both are first-order quantities at the nominal epoch; for a finite shift build a new propagator at the shifted epoch (free with the default `Propagator`: nothing is compiled
  for a new epoch; the earlier `JitPropagator` compiles again).

## Events

    g = prop.event_distance("moon", 66000.0)           # also event_closest_approach(body), event_plane(normal, offset); or any g(y, t) in jnp
    ev = prop.events(x0, srp, dv, g, t_grid, direction=-1, columns=("state", "dv1", "tau1"))
    ev.t, ev.y, ev.found                               # per sample: epoch, state, flag (NaN where nothing is crossed)
    ev.dt_dp, ev.dy_dp                                 # derivatives of the event epoch (N, P) and of the state at the event (N, 6, P)

* `t_grid` (shared, increasing) only brackets the crossing: use a grid fine enough not to step over a double crossing. The first crossing of each sample
  (in the chosen direction) is then found at its own epoch, by an Illinois iteration on the stored node states of one propagation: one partial RK8
  step per sample and iteration, no re-propagation, and only the arcs up to the event are propagated.
* Derivatives by the implicit function theorem: `dt/dp = -(dg/dx . dx/dp) / (dg/dt along the trajectory)` and `dx_event/dp = dx/dp + f dt/dp`, with
  `dx/dp` the sensitivities at the event epoch (tested against finite differences of re-found events). The epoch column is not supported for events.
* Events are found in the output frame (`output_frame` must be set for the body-relative event functions).

## Automatic arc layout

    prop, info = auto_propagator(eph, x0, t_start, t_end, srp_coeff, near="earth", far="sun", extra_edges=manoeuvre_epochs)

A coarse pilot of the nominal state finds when it leaves the near body's sphere of influence (`sphere_of_influence`, or `switch_km`), arcs of growing length
are laid on both sides (`geometric_edges`; the central body changes at the crossing), the first guess of the steps comes from the orbital rate, and
`Propagator.tune` sets them to the tolerance. `info` has `t_switch`, `switch_km` and the final `StepReport`. Only the first outward crossing is handled;
a return or a flyby needs arcs chosen by hand. Cost: the tune iterations change step counts, which the default engine runs without compiling; the
deep-space release (21 arcs, 183 days) builds in about 4 s on a cold start (it was about 28 s with the earlier engine).


## Compile-once engine

Measured on the 21-arc, 183-day deep-space release (2 cores, cold start, no persistent cache), first call and then repeated calls:

| | first call, earlier engine | first call, default | repeated, earlier | repeated, default |
|---|---|---|---|---|
| `auto_propagator` | 28 s | 3.7 s | | |
| 200 samples, 183 outputs | 20 s | 3.5 s | 0.28 s | 0.45 s |
| sensitivities, 6 columns, 1 sample | 51 s | 6.5 s | 14 ms | 42 ms |
| sensitivities with the epoch column | 69 s | 8.3 s | 16 ms | 60 ms |
| events, 200 samples | 9 s | 2.4 s | 0.5 s | 0.74 s |
| events, 200 samples, 6 derivative columns | 27 s | 7.6 s | 0.9 s | 1.0 s |

The default engine trades a 1.1-3 times slower repeated call (host loop, one kernel call per arc and 32 steps) for a first call 3-6 times cheaper and for
nothing compiling when the mission changes. Where one layout is run thousands of times and nothing else changes, `JitPropagator` is faster per call.
Agreement of the two engines: positions to 1 cm and velocities to 1 um/s on trajectories at 1.5e8 km from the Sun (a relative 2e-13: the stage epochs
are formed in another operation order, and one ulp of a 3e8 s epoch times the Earth's 30 km/s is 2e-6 km); derivative columns to 1e-9 relative.
The embedded error estimates and the event epochs and states agree likewise (`tests/test_kernels.py`).
