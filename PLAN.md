# Orbit propagator: project plan

Working name: `didi`. A fast, differentiable, batched numerical orbit propagator in JAX, built from parts of gogo.
Status: plan agreed in discussion on 2026-11-20; nothing beyond data extraction is built yet.

## 1. Goal

Propagate **thousands of initial states together** through Earth, cislunar, lunar and interplanetary space to a
position accuracy of **hundreds of metres** within a documented validity range, with impulsive manoeuvres,
solar radiation pressure, and **exact derivatives** (state transition matrix, sensitivities to parameters and manoeuvres).

Out of scope for now: LEO (drag, high-degree Earth field), relativity, attitude-dependent SRP, estimation (that stays in gogo).

## 2. Decisions taken

| Topic | Decision |
|---|---|
| Regimes | Earth orbit at high altitude, cislunar, lunar (not low), interplanetary. No LEO. |
| Accuracy target | Hundreds of metres, inside a validity range that is measured and documented (altitude and duration limits of the 8x8 fields). |
| Ephemeris | JPL DE440 Chebyshev coefficients, 2000-01-01 to 2100-01-01, extracted to `data/de440_2000_2100.npz`. Sun, Mercury to Pluto barycentres, Earth-Moon barycentre, Earth, Moon, Mercury, Venus. |
| GM values | `data/gm_de431.json` (from `gm_de431.tpc`). Mismatch with DE440 positions is tiny; replace by `gm_de440.tpc` if available. |
| Gravity | Point masses for Sun and planets (third-body direct and indirect terms). Normalised spherical harmonics, **8x8**, for Earth (EGM96-class), Moon (LP100K-class) and Mars. Files are PDS SHADR. |
| Orientation | Simple IAU models (pole and prime meridian as polynomials, plus the IAU periodic terms for the Moon). Hoisted into the rotation table. |
| SRP | Cannonball, `a = Cr (A/m) P0 (1 AU / d)^2`, with a smooth shadow function for Earth and Moon. |
| Relativity | None. |
| Epochs | **Case A**: all samples share one start epoch and one output grid, so one ephemeris and rotation table serves the whole ensemble. |
| Integrator | Fixed-step RK8 in `lax.scan`, one step per arc chosen from the orbital rate, Hermite dense output. |
| Manoeuvres | Impulses are arc boundaries; per-sample dv (execution error) is a plain array. Finite burns later. |
| Frames | Integrate in the frame of the arc's central body; the central body changes only at arc boundaries. Output in ICRF (DE frame) axes. |
| Units and time | km, s, kg. Time is TDB seconds past J2000. float64 throughout. |
| Derivatives | AD through the integrator (`jacfwd`) as the default; variational equations kept as an oracle. |

## 3. Inputs received and still missing

| Input | Status |
|---|---|
| DE440 SPK (`de440.bsp`) | received, extracted |
| GM values (`gm_de431.tpc`) | received, parsed |
| Earth 8x8 field (EGM96-class, file has n<=80, header says 360) | received |
| Moon 8x8 field (LP100K-class, file cut to n<=8, header says 100) | received; frame (mean Earth or principal axis) to be recorded |
| Mars 8x8 field (file cut to n<=8, header says 75) | received |
| `gm_de440.tpc` | optional, for consistency with DE440 |
| Reference trajectories (GODOT or SPICE) for end-to-end validation | wanted before phase 7 |

## 4. Architecture

```
didi/
  ephemeris/   Chebyshev loader; JAX evaluation; hoisted table builder (positions, rotations at every stage time)
  gravity/     SHADR loader; normalised harmonics (Pines/Cunningham recursion); point masses; third-body terms
  orientation/ simple IAU pole and prime meridian per body
  forces/      SRP with smooth shadow; thrust (later)
  integrate/   RK8 scan per arc; dense output; step selection; arcs and impulses
  ensemble/    vmap over states and parameters; chunking; output sampling
  validate/    DOP853 oracle; SPICE/GODOT comparison; harmonic truncation study
  tools/       extract_chebyshev.py, read_gm.py
  data/        de440_2000_2100.npz, gm_de431.json, gravity fields
```

The ephemeris and rotations do not depend on the spacecraft state, so they are computed **once**, as arrays of shape
`(steps, stages, bodies, ...)`, and passed into the scan as constants. Every sample reads the same table.

```mermaid
flowchart TB
  subgraph DATA["data/ (inputs, extracted once)"]
    SPK["de440.bsp"]
    GMF["gm_de431.tpc"]
    SH["SHADR fields: Earth, Moon, Mars (8x8)"]
    NPZ["de440_2000_2100.npz"]
    GMJ["gm_de431.json"]
  end

  subgraph TOOLS["tools/"]
    EX["extract_chebyshev.py"]
    RG["read_gm.py"]
  end
  SPK --> EX --> NPZ
  GMF --> RG --> GMJ

  subgraph PRE["Built once per scenario (state independent, shared by all samples)"]
    EPH["ephemeris: Chebyshev evaluation in JAX"]
    ORI["orientation: simple IAU pole and prime meridian"]
    TAB["hoisted table: body positions and rotations at every stage time"]
    GRAV["gravity: SHADR loader, normalised coefficients"]
  end
  NPZ --> EPH
  EPH --> TAB
  ORI --> TAB
  SH --> GRAV
  GMJ --> GRAV

  subgraph CFG["Scenario configuration"]
    ARCS["arcs: central body, active terms, step"]
    IMP["impulses: time, dv"]
    ENS["ensemble: N initial states, parameters Cr, A/m, dv"]
    GRID["output times, shared start epoch"]
  end

  subgraph FORCE["forces (one acceleration function per arc)"]
    PM["central point mass"]
    TB["third bodies: direct + indirect"]
    HARM["harmonics: central body, Moon near it"]
    SRP["cannonball SRP + smooth shadow"]
  end
  TAB --> TB
  TAB --> HARM
  TAB --> SRP
  GRAV --> HARM
  ARCS --> FORCE
  PM --> ACC["acceleration a(t, x, theta)"]
  TB --> ACC
  HARM --> ACC
  SRP --> ACC

  subgraph INT["integrate (JAX, jit)"]
    SCAN["RK8 in lax.scan, one scan per arc, padded to longest arc"]
    ABND["arc boundaries: apply dv, switch central body"]
    DENSE["Hermite dense output at requested times"]
  end
  ACC --> SCAN
  IMP --> ABND
  SCAN --> ABND --> SCAN
  SCAN --> DENSE
  GRID --> DENSE

  subgraph ENSEMBLE["ensemble (vmap, chunked)"]
    VM["vmap over initial states and parameters"]
    AD["jacfwd: STM and sensitivities"]
  end
  ENS --> VM
  VM --> INT
  DENSE --> OUT["states at output times, shape (N, T, 6)"]
  INT -.-> AD
  AD -.-> OUT2["STM and sensitivities"]

  subgraph VAL["validate/"]
    DOP["DOP853 oracle"]
    REF["SPICE / GODOT reference trajectories"]
    TRU["harmonic truncation study"]
  end
  OUT --> DOP
  OUT --> REF
  GRAV --> TRU
```

Solid arrows: data flow. Dotted arrows: the optional derivative mode. The "built once" block is computed once per scenario and shared by all samples (Case A, one shared start epoch).

Reuse from gogo: `Force` and the RK8 scan (`core/numeric.py`), arc-wise propagation with impulses (`propagate_arcs`),
Hermite interpolation, `grid_step` and `nominal_step`, `kepler_propagate`, `monte_carlo_states`, the DOP853 oracle,
the persistent compile cache (`gogo.enable_cache`).

API style: names only, explicit configuration in every example, no positional magic.

## 5. Phases

Each phase ends with passing tests, a short doc page, and a zip.

**Phase 0: skeleton (done).** Package, `pyproject`, JAX x64 switch, compile cache on in the test conftest, `tools/` and `data/` in place,
CI-style test command. *Done when:* an empty test suite runs and the cache directory is used.

**Phase 1: gravity (done, `docs/gravity.md`).** SHADR loader keyed by (n, m), tolerant of junk header lines, wrong header degree and either row order;
truncation to a requested degree; normalised acceleration from the Cartesian recursion.
*Tests:* C20 gives the right J2 per body; degree 0 equals point mass; analytic J2 acceleration; acceleration equals the finite-difference
gradient of the potential; invariance under a rotation about the pole for zonal-only fields; no singularity at the poles.

**Phase 2: orientation (done, `docs/orientation.md`).** Pole right ascension and declination, prime meridian, rotation matrix, for Earth, Moon, Mars.
*Tests:* published values at J2000; sidereal rate; orthogonality; derivative consistency. Constants checked against a SPICE PCK
if one is supplied.

**Phase 3: ephemeris (done, `docs/ephemeris.md`).** Load the `.npz`, evaluate Chebyshev series in JAX (position, and velocity from the derivative series), build the
hoisted table on a step grid, add Earth and Moon from the barycentre.
*Tests:* against `jplephem` at random epochs (target: sub-metre for planets, below 1 cm for the Moon and Earth); table lookup equals direct
evaluation; record boundaries and window ends.

**Phase 4: dynamics (done, `docs/forces.md`).** Acceleration in the central-body frame: central point mass, third bodies (direct plus indirect), harmonics of the
central body and, near it, of the Moon; cannonball SRP with the smooth shadow. Arc configuration lists which terms are active.
*Tests:* two-body energy and angular momentum; third-body acceleration against an independent NumPy implementation; SRP magnitude at 1 AU;
shadow function limits (full light, full shadow, penumbra continuity).

**Phase 5: integrator (done, `docs/integrate.md`; dense output is a partial RK8 step from the node, not Hermite).** RK8 `lax.scan` per arc, padded to the longest arc; arcs split at impulses; per-sample dv; dense output at requested
times; step choice from the orbital rate.
*Tests:* Kepler orbit against the analytic solution; order of convergence under step halving; impulses against a split integration;
agreement with DOP853 on a cislunar trajectory using the same force model.

**Phase 6: ensemble, derivatives, speed (done, `docs/ensemble.md`, `tools/benchmark.py`).** `vmap` over initial states and parameters (Cr, A/m, dv); output only at requested times;
chunking for memory; STM and parameter sensitivities with `jacfwd`; shared-table benchmark.
*Tests:* STM against finite differences and against the variational equations; ensemble result equals the sample-by-sample result.
*Benchmark:* samples per second for forward-only and with derivatives, on this 2-core machine; the same on a GPU if available. Targets are set
after the first measurement.

**Phase 7: validation and limits.** Compare against SPICE or GODOT reference trajectories (cislunar, lunar flyby, interplanetary cruise).
Study the harmonic truncation: error against altitude and duration for Earth and Moon, giving the documented validity table.
*Done when:* the hundreds-of-metres claim is demonstrated, with its limits, on real cases.

**Later (not scheduled):** per-sample epochs through an aligned first step on a global grid; finite burns; drag and a higher-degree
Earth field (LEO); relativity; attitude-dependent SRP.

## 6. Risks and how they are handled

| Risk | Handling |
|---|---|
| Lunar orientation from the simple IAU model is less accurate than DE libration | Measure its effect in phase 7; use ephemeris libration angles later if needed. |
| Moon field frame (mean Earth or principal axis) unknown | Record it; the difference is about a minute of arc, comparable to the IAU model error. |
| 8x8 fields limit low-altitude and long-dwell accuracy | The validity table of phase 7 is a deliverable, not an afterthought. |
| SRP shadow discontinuity hurts RK8 order and derivatives | Smooth shadow function by default; step splitting as an option. |
| Close planetary or lunar encounters inside a fixed-step arc | Step chosen per arc from the nearest approach; allow shorter steps, or split the arc. |
| Table memory for long arcs and many bodies | Table depends on the step grid, not on N; chunk the time axis if needed. |
| JAX compile time per array shape | Pad arcs, fix ensemble sizes, keep the persistent cache on. |
| GM from DE431 with DE440 positions | Negligible at the target; swap in `gm_de440.tpc` when available. |
| Memory of reverse-mode AD through `scan` | Default to forward mode; add checkpointing before using reverse mode. |
| Only 2 CPU cores here | Benchmark early; do not extrapolate GPU performance from CPU numbers. |

## 7. Open questions

1. Reference trajectories (GODOT or SPICE) for phase 7: which cases and in what format?
2. Replace the DE431 GM values by `gm_de440.tpc`?
3. Epoch spread across an ensemble, for the later per-sample-epoch step (a few days, or years)?
4. Project name and home: a separate repository, or a package inside the gogo tree?

## Step-size control (added after phase 6)
- [x] Embedded DOP853 error estimate per step, `Propagator.check` (local estimate + half-step comparison), `Propagator.tune` (steps per arc to a tolerance); see docs/integrate.md. 129 tests.

## Mission-design features (added after phase 6)
- [x] Derivatives with respect to the impulse times (tau) and the epoch; differentiable events (distance, closest approach, plane, any g(y, t)); auto_propagator (change of central body from the trajectory, tuned steps). 142 tests; see docs/integrate.md.

## Compile-once engine (done)

`integrate/kernels.py` + `integrate/kprop.py`: the universe (ephemeris, gravity, constants, force-model structure) lives in a few shared compiled kernels
(ephemeris rows of 32 steps; 32 masked RK8 steps with a real conditional; partial output step of fixed width 16; frame shift + impulse; tangent
versions by `jvp` over the derivative columns); the mission is runtime data driven by a host loop. `Propagator` is this engine, `JitPropagator` the earlier
fully jitted one (needed when a caller traces through the propagation). Same API, including `sensitivities` (epoch and tau columns), `step_errors`,
`check`, `tune`, `events` (values and derivatives) and `auto_propagator`. `tests/test_kernels.py` checks agreement and that nothing recompiles.
Trade-off measured in docs/integrate.md: first calls 3-8x cheaper, repeated calls 1.1-3x slower.

## OEM validation and Apophis (done)

`examples/spacecraft_oem_validation.ipynb` validates the propagator against a spacecraft OEM (manoeuvres from state jumps, SRP calibration with mass depletion via
`Arc.srp_scale`, chains through the burns, harmonic degree, arrival at Apophis). `didi.ephemeris.oem` reads OEM files and fits them to Chebyshev segments;
`Ephemeris.with_segment` adds them as bodies; `with_apophis()` ships the Apophis segment (ends 2029-04-11, before the unresolved encounter). Still open: the unexplained 4 % SRP
factor, the 3 km / 2 mm/s state error at the Earth exit, and a piecewise segment for the 2029 encounter.

## Guidance analysis (planned, not started)

Goal: use J (with gogo knowledge covariances) to build guidance matrices to targets and to assess delivery and delta-v statistics.

Already there: J w.r.t. x0, srp, dvN, taus (forward-mode AD); batched states and impulses (so closed-loop MC is cheap); `examples/manoeuvres_simple.py` / `manoeuvres_sens.py`
show the API. Measured: over 1 cm/s execution errors the per-sample J differs from the nominal by about 1e-6, so linear covariance analysis is sound in cruise (not
near close approaches). Per-sample J by batching `sensitivities` costs 2 s for N=100; a first-order model of J in the dv deviations (6 central differences) reproduces it.

To do, in order:
1. State sensitivities at the burn epoch (position part too): column group `stateN` (state at the start of arc N) or chaining Phi between nodes. Needed first.
2. Target layer: differentiable g(x(t_target), eph) with Jacobian (frame position/velocity, relative state to an ephemeris body such as Apophis, B-plane).
3. Guidance matrix G = -(dT/ddv)^+ dT/dx; delivery covariance Phi P Phi^T + execution error; dv statistics (dv99) with an MC cross-check.
4. Execution-error model (magnitude, pointing, fixed) in burn-aligned frames; fold in the `Manoeuvre(epoch, dv, frame, isp)` object (arcs, impulses, mass via srp_scale).
5. gogo interface: agree state/parameter ordering, units (km, km/s, ICRF), epochs (TDB s), estimated vs consider parameters (SRP); P_k(t) at each burn from gogo.
6. Closed-loop validation: draw knowledge errors from P_k, apply the linear guidance, propagate the full dynamics in a batch, compare with the linear prediction (the check that matters near the Apophis encounter).
7. Later: several targets and sequential TCMs together, burn timing via taus, second-order or iterated corrections.

Risk: the Apophis ephemeris segment ends 2 days before the 2029 encounter; targets at or after the Earth encounter need the piecewise segment. Rendezvous targets are fine.
Effort guess: 1-3 about 1-2 days, 4 about 1 day, 5 a design decision, 6 1-2 days.

## Rename to didi (MIGRATION.md step 0, done 2026-11-27)

The project orbprop is now didi: package `didi/`, distribution `didi`, environment variables `DIDI_JAX_CACHE`, `DIDI_NO_CACHE`, `DIDI_DE`, cache folder `~/.cache/didi`.
Done with `tools/rename_to_didi.py` (39 files). No `orbprop` remains outside git history. There is no CI configuration to update. Delete `~/.cache/orbprop` by hand.
Test files run one at a time after the rename: 172 passed, 1 skipped, 1 failed. The failure is
`test_ensemble.py::test_chunked_ensemble_equals_the_unchunked_one_including_the_padded_last_chunk` and fails the same way before the rename (JAX 0.12.1):
chunked and unchunked positions differ by 1.8e-12 km at 14 100 km, one float64 spacing, against an absolute tolerance of 1e-12. Fixed: the state comparisons in test_ensemble.py are now relative (1e-15 of the largest value).

## DBE-P adapter (MIGRATION.md step 1, done 2026-11-27)

`didi/dbep_adapter.py`: `Adapter(model, step_s, state=, differentiate=, dv_frame=, acc_intervals=, n_steps=)` makes one `ForceModel` a DBE-P back-end
(didi has no `Spec` object: the force model is the specification). A step is fixed-step RK8 over [t, t + dt] in `round(dt / step_s)` steps, with the
ephemeris evaluated at the stage epochs inside the step (not hoisted), so the step is a pure function of `t` and `dt` and every block, including the
time blocks `J["t"]` and `J["dt"]` that were missing, comes from `jacfwd`. State `r`, `v` relative to the central body, ICRF; other centres are refused
until step 3. Controls `dv` (ICRF or RTN, at the start) and `acc` (ICRF, piecewise constant on equal sub-intervals ending on RK8 steps). Parameters
`gm:<BODY>` (central and third bodies; `ForceModel.bind(table, gm=)` now takes GM overrides) and `cr_a_m` [km^2/kg] (didi's `srp_coeff` is in m^2/kg).
Status bits 3 (outside the ephemeris window) and 5 (non-finite). Capability level 0 until dense output (step 2).
Checks (`tests/test_dbep_conformance.py`, dbep 0.6.2): `check_meta` and `check_step_jacobians` on an Earth-orbit case (GEO, 8x8, Sun, Moon, SRP with
shadow, RTN impulse) and a cislunar case, at a 2026 epoch, every block to 1e-6 in dbep's scale-free measure (measured 2e-8 or better); the step equals
the Propagator's arc to 1e-9 km; RTN impulse, piecewise acceleration, refusals and status bits tested. Cost: about 10 s to compile, 1 ms per step after.
Found on the way: dbep 0.6.1 checked small Jacobian blocks of large parameters absolutely (fixed in dbep 0.6.2).
DBE-P 0.7 (2026-11-27): the adapter declares the frame of its controls (`Control.frame`): `dv` is "ICRF" or "RTN:<CENTRAL BODY>", `acc` "ICRF".

## Dense output (MIGRATION.md step 2, done 2026-11-27)

`Adapter` step results have `dense(t_vec, partials)`: the RK8 nodes of the step are recomputed and each epoch is one partial RK8 step from the
node before it (as `Propagator` does), so dense output is as accurate as the nodes and equals the step at its end. `partials=False` propagates
no tangent; `partials=True` carries the node tangents in one forward pass for all epochs, and J["dt"] (derivative with respect to each epoch's
offset) comes from one jvp. Capability level 2. Memory bound in the module docstring: (n + 1) x 6 node states, times the number of
differentiated columns with partials. Checks (`tests/test_dbep_conformance.py`, dbep 0.7.2): `check_dense` and `check_chaining` on both cases
with the tolerance taken from the step's measured accuracy (1000 times the step-halving change, at least 1e-12; measured differences 4e-16
relative per block); dense states equal separate steps on node epochs; J["dt"] of dense output against finite differences.
Found on the way: dbep's `check_dense` used one absolute tolerance and compared piecewise controls at the half step (fixed in dbep 0.7.2).

## Requested coordinates and the ephemeris provider (MIGRATION.md step 3, done 2026-11-28)

`didi/dbep_ephemeris.py`: `DidiEphemeris`, DE440 as a `dbep.EphemerisProvider` (id "de440"; DBE-P open question 8: didi provides it). Bodies
under DBE-P's upper-case names, plus those added with `Ephemeris.with_segment`; SSB is the origin; `coverage(body)` gives the extracted window (DBE-P 0.8).
`make_backend(model, step_s, state=)` returns the `Adapter` for a request in the model's own centre, else `dbep.Converted` over it with `DidiEphemeris`
(no second conversion in didi); a centre the ephemeris does not have, or other axes, is refused at construction. `Converted` sets status bit 3 when a
step leaves the ephemeris window. Central-body change (DBE-P 0.8, section 8.2 rule 10, option A): a switch is a step boundary, one back-end per arc;
`arc_backends(arcs, state)` builds them from didi `Arc`s with one common request, for the consumer to chain.
Checks (`tests/test_dbep_conversion.py`, dbep 0.8.0): a Moon-centred cislunar model requested relative to EARTH, SUN and SSB (and GEO about the
Earth relative to the MOON, to 1e-6) passes `check_meta`,
`check_step_jacobians` (EARTH to 1e-6; SUN and SSB to 1e-5, the floor of finite differences on an 8000 km orbit carried in a 1.5e8 km state, about
1e-6 whatever the step; the Jacobians are exact), `check_dense` and `check_chaining` to 1e-9; the converted state is the native one moved by DE440 to
1e-6 km; the coverage bit is set past 2100; an Earth arc then a Moon arc chained through `arc_backends` equals the two-arc `Propagator` to 1e-6 km,
and the chained transition matrix agrees with finite differences to 1e-7.

## DBE-P 0.9: the environment, any frame, the hidden switch (MIGRATION.md step 3b, done 2026-11-28)

`didi/dbep_environment.py`: `DidiEnvironment`, a `dbep.TreeEnvironment` over the DE440 segments (id "de440+pck00011"; "de440+pck00011+era-p76" since the Earth model below). The tree follows the kernel
(EARTH and MOON hang from BARY:EARTH), so the Moon relative to the Earth is summed below the Earth-Moon barycentre (equal to the two segments to
1e-12 km), never from SSB states. Planets and barycentres are named apart: the shipped kernel has the Mars and outer-planet system barycentres only,
so they are BARY:MARS ... BARY:PLUTO, `MARS` is refused, and the adapter's third-body GMs are gm:BARY:MARS etc. (before, `MARS` silently meant the
barycentre). Axes BODY:EARTH, BODY:MOON, BODY:MARS from `didi.orientation.iau` (pck00011, the Moon's 13 libration terms; not the DE440 lunar
principal axes, which the shipped kernel does not carry), with parameters orient:<B>:ra0, dec0, W0 [rad], rate [rad/s] whose defaults are the IAU
values; the quaternions equal the transposed IAU rotation matrices to 1e-10 at angles of 1e4 rad. `didi/dbep_ephemeris.py` is removed.
`Adapter.environment()`; `make_backend` honours any frame the environment knows through `dbep.Converted` (body-fixed included).
`didi/dbep_switching.py`: `SwitchingBackend` and `layout_backend(arcs, state)`: one back-end whose centre of integration changes at fixed epochs,
inside a step if need be (DBE-P 0.9 section 8.2 rule 10); replaces `arc_backends`. Limits: concrete t and dt (jit=False), forward steps across a
switch, impulses only.
Checks (dbep 0.9.0):
  * `tests/test_dbep_environment.py`: `check_environment` and `check_transform` (EARTH, MOON, MARS axes, barycentres, ECLIPJ2000); MARS refused;
    a low lunar orbiter requested in BODY:MOON equals the native state transformed (1e-8 km) and passes the finite-difference check of every block,
    orientation parameters included (rate to 1e-5: two rotations of 8.5e8 s x h nearly cancel; measured floor 4e-6), dense and chaining.
  * `tests/test_dbep_switching.py`: Earth arc then Moon arc requested relative to the Earth, one step across the switch: equals the two-arc
    `Propagator` to 1e-6 km; `check_step_jacobians` (h_time 1 s), `check_dense` (1e-8, the switch at the half step) and `check_chaining` (the switch
    inside the second step) pass; a dense epoch after the switch against finite differences; a step that does not cross a switch is its arc's
    back-end exactly. A composition without the shortening of the first piece in J["t"] fails the check (78 % error).
  * `tests/test_dbep_conversion.py` (EARTH, SUN, SSB requests) and `tests/test_dbep_conformance.py` pass with the environment.

## Integrated body in the state (MIGRATION.md step 4, done 2026-11-29)

`didi/dbep_bodies.py`: `IntegratedBody(name, central, perturbers, gm, gm_in)` and `BodyAdapter(body, step_s, third_bodies=, srp=)`, a subclass
of `Adapter` (its grid, dense output, Jacobians and status bits). Native state: the spacecraft relative to the body (`r`, `v`, centre `<B>`), the
body relative to its central body (`r:<B>`, `v:<B>`, centre e.g. SUN), and `gm:<B>` when `gm_in="state"` (else the parameter `gm:<B>`). One
RK8 step (`rk8_step_n`, the DOP853 tableau for any state size) integrates both: the body is a point mass of its central body plus perturbers;
the spacecraft is didi's `ForceModel` centred on the body (its GM, third bodies of the ephemeris relative to the body at each stage, cannonball
SRP); no back-reaction. `make_body_backend(..., state=)` gives other frames through `dbep.Converted` (the body is an entity of z).
Checks (`tests/test_dbep_bodies.py`, dbep 0.9.0; an Eros-like body, GM 4.46e-4 km^3/s^2, at 1.46 AU, the spacecraft at 50 km, 6 h steps):
  * the motion against scipy DOP853 on pure numpy right-hand sides: body 1e-4 km at 2.2e8 km, spacecraft relative position 1e-8 km;
  * the native J["z"] block lower triangular (exact zeros); `check_step_jacobians`, `check_dense`, `check_chaining` (with the measured steps:
    the body's GM 1e-5 of it, Jupiter's 0.5 of it, see the test), also with SRP and Jupiter perturbing both;
  * requests relative to the SUN and the EARTH: the state equals native r + r:<B> + the Sun's offset (1e-6 km), J["z"] equals T J T^-1 with T
    the entity conversion (1e-12), J["p"] equals T J["p"], dense consistent. Not by finite differences: a 50 km orbit in a 2.2e8 km state has no
    step that is both above float64 noise and inside the linear range;
  * the GM as a state slice or a parameter: the same state exactly and the same sensitivity (DBE-P section 12, rule 5);
  * a coupling that ignores the body's stage state fails five of the tests.
Not yet: occultation by the integrated body (no radius), a gravity field of the body, several integrated bodies.

## The Earth's rotation (2026-11-29)

`didi/orientation/earth.py` replaces the IAU polynomials for the Earth (0.3 deg off at J2000, 0.9 deg in 2040: they leave out UT1 - TT) with the
Earth rotation angle at UT1 = UTC and the IAU 1976 precession, no nutation (the terms left out amount to up to about 0.005 deg by their published amplitudes; not measured here). The leap seconds and TDB - TT are in
`didi/timescales.py`. It is the one Earth model: `BODY:EARTH` of `DidiEnvironment` (id "de440+pck00011+era-p76") and the rotation of the Earth's
gravity field. The `orient:EARTH:*` parameters keep their meaning (constant terms of the pole, constant and linear terms of W). Checked against
SOFA's iauPmat76 and iauEra00 test values and the IAU 1982 GMST (`tests/test_earth_rotation.py`). Needed by gogo's step G3, whose stations sit in
`BODY:EARTH`. A modern model (IAU 2006/2000A with tabulated EOP) is for later.
