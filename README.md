# orbprop

Fast, differentiable, batched numerical orbit propagation in JAX. Plan, decisions and phases: `PLAN.md`.

    pip install -e .[test]
    python -m pytest -q                 # tests (compile cache in .jax_cache; ORBPROP_NO_CACHE=1 for a cold run)

Data (`data/`): DE440 Chebyshev coefficients 2000-2100 and DE431 GM values, extracted with `tools/extract_chebyshev.py` and `tools/read_gm.py`.
Conventions: km, s, kg; time is TDB seconds past J2000; axes are those of the DE ephemeris (ICRF).


## Example

`examples/gto_to_l2.ipynb` (executed, with outputs): GTO, one revolution, a burn that sends the spacecraft towards the Sun-Earth L2 distance in 15 days, a differentiable targeting loop for the burn, 1000 dispersed trajectories (burn magnitude and pointing, initial state, SRP) propagated together, the same dispersion from the sensitivities, and the step-size and harmonic-truncation checks.


## L2 staged optimisation

`examples/04_l2_staged.ipynb` (executed): staged search for the minimum-dv route to a bounded Sun-Earth L2 orbit for two launch scenarios (A: escape-type launch + correction, B: GTO perigee burn) over one lunation of launch epochs. Code: `examples/l2_staged.py` (module: L2 linear model, scenarios, linear epoch scan, multi-start least-squares refinement, Monte Carlo polish, correction sizing) and `examples/l2_run.py` (driver).

    cd examples
    python l2_run.py A 1      # scenario A, correction 1 d after perigee: ~430 s
    python l2_run.py B        # scenario B, burn 120 s after perigee:   ~520 s
    python build_l2_notebook.py && jupyter nbconvert --to notebook --execute --inplace 04_l2_staged.ipynb

Each run writes `l2_results_<A|B>.json` (burn, epoch, gate time, scan, Monte Carlo history, correction sizes) and `.npz` (trajectory, distance from L2). Results: A |dv| 4.68 m/s, B 750.3 m/s. Launcher limits are invented and bounded means within 1.5e6 km of L2 for 190 d after the gate; see the notebook for caveats.
