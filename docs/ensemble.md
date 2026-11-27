# Ensembles, derivatives, speed (phase 6)

```python
states = prop(X0, srp_coeff=k, dv=[dv1], t_out=t, chunk=256)            # (N, T, 6)
states, jac = prop.sensitivities(X0, srp_coeff=k, dv=[dv1], t_out=t)     # jac: (N, T, 6, P)
prop.sensitivity_columns   # ('x','y','z','vx','vy','vz','srp_coeff','dv1_x', ...)
prop.sensitivities(..., columns=("state", "srp", "dv1"))      # only some columns: the cost is proportional to their number
```

## Ensemble

All samples share the epochs (arc boundaries, impulses, outputs) and the ephemeris table; the initial states, `srp_coeff` and impulses are per
sample. The compiled function is a `vmap` over samples. `chunk=` runs `chunk` samples per compiled call; the last chunk is padded by repeating its final
sample, so there is one compiled shape and the result equals the unchunked one exactly (tested). Memory per sample is about `n_steps x 6` floats
for the node states of each arc, plus the outputs, so `chunk` is only needed for very large ensembles.

## Derivatives

`sensitivities` is forward-mode AD through the whole propagation: the 6 columns of the initial state are the **state transition matrix** at
each output epoch, then the SRP coefficient, then each impulse vector (the derivative of a later state with respect to an impulse is taken after
the impulse; at the boundary itself it is [0; I]). It is exact for the discrete integrator (so it differentiates what the code computes), and it
follows frame changes and impulses automatically.

| check | result |
|---|---|
| all columns vs central differences of the propagator (two arcs, harmonics, SRP with shadow) | 1e-6 relative |
| STM vs the variational equations integrated with DOP853 (rtol 1e-12; `jacfwd` of the force model, no AD through the integrator) | 1e-8 relative |
| det of the STM | 1 to 1e-6 (the flow is Hamiltonian) |
| linear prediction x0 + d: error halves by 4 when d halves | yes |
| SRP column vs the effect of the coefficient | within 1% |
| chunked vs unchunked (forward and derivatives) | 1e-12 |

## Compile time: the stages are a scan

The twelve RK stages run in a `lax.scan` over a (12, 6) array of stage derivatives, not as twelve unrolled copies. The force model is then traced once per
step instead of twelve times: the compile of the derivatives for the full Earth model (degree 8, SRP, shadow) fell from more than 10 minutes
(it did not finish in one test run) to about 9 s, and of the forward run from about 20 s to 4 s, for a run time that is at most 10 to 30 % longer in these (noisy,
2-core) measurements. `stage_unroll=12` restores the unrolled form: bit-identical results, no faster here (1.9 s against 1.5 s for 1000 samples), 3.5x slower to compile.

## Benchmark (`python tools/benchmark.py`)

2-core CPU, no GPU, one shared epoch, 1000 samples, 5 days, 341 steps at step factor 0.1 for a 40000 km orbit, 11 output epochs, steady state
(compile excluded). Derivatives: 200 samples, 7 columns (state and SRP).

| force model | first call [s] | forward: samples/s | with derivatives: samples/s |
|---|---|---|---|
| point mass + Sun + Moon | 1.0 | 1960 | 120 |
| + SRP with shadow (Earth, Moon occulters) | 1.6 | 1090 | 91 |
| + harmonics 2x2 | 2.5 | 630 | 67 |
| + harmonics 8x8 | 4.7 | 555 to 685 | 47 |

That is 2e5 to 2.5e5 sample-steps per second (12 force evaluations each) for the full model: thousands of samples over a few days in
seconds, and the derivatives cost about 12x a forward run. The shadow (two occulters) costs as much as the Sun and Moon; the 8x8 harmonics as much
again. The scan structure is not the bottleneck; if more is needed the next levers are: fewer occulter evaluations (skip the Moon far from it by arc
design), a lower harmonic degree where the orbit allows, larger steps (factor 0.15 to 0.2 is still good to 1e-5 km for moderate eccentricity), and a GPU
(the code is plain batched array arithmetic; not measured here).
