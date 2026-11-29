# didi: rename and DBE-P adapter (do in this order)

Each step ends with passing tests and a short note in `PLAN.md`. Do not start a step before the previous one passes.

## 0. Rename orbprop to didi

```bash
python tools/rename_to_didi.py --dry-run    # review the list
python tools/rename_to_didi.py              # edits text files, renames the package directory orbprop/ -> didi/
pip install -e .                            # pyproject now says didi
```
Then: run the test files one at a time, check that environment variables are now `DIDI_JAX_CACHE`, `DIDI_NO_CACHE`, `DIDI_DE`, update the CI configuration and any notebook output that names the old package.
The script was tested on a copy of the tree: 39 files edited and the package and layout tests passed. Done when the full suite is green and no `orbprop` remains outside `.jax_cache` and git history.

## 1. Depend on dbep, write the descriptor

Add `dbep` to the dependencies. Create `didi/dbep_adapter.py` with `Adapter(spec, state=StateRequest, differentiate=(...))`. Start with the **native** coordinates only (spacecraft `r`, `v`
relative to the arc's central body), the controls `Impulse("dv", frame=...)` and `PiecewiseAccel("acc", n=...)`, parameters `cr_a_m` and `gm:<body>`,
and `describe()` with the realised `meta`. Check what the propagator already returns (STM, parameter sensitivities, manoeuvre sensitivities) and what is missing:
the **time blocks** `J["t"]` (explicit time dependence: ephemerides, orientation, time-tagged forces) and `J["dt"]` (flow derivative at the end state) must be added.
*Done when:* the conformance checks `check_meta` and `check_step_jacobians` pass on the adapter for a cislunar and an Earth-orbit case, with the tolerance stated.

## 2. Dense output with partials

`res.dense(t_vec, partials=False|True)`. Check how the current dense output works (the plan says a partial RK8 step from the node, not an interpolant) and what it costs with the variational states.
The `partials=False` path must skip all variational work. State the interpolation order and error in the docs. *Done when:* `check_dense` and `check_chaining` pass, with
tolerances taken from the stated accuracy (not a fixed number), and the dense buffer's memory bound is documented (`max_steps`, number of differentiated columns).

## 3. Requested coordinates and the ephemeris provider

Implement `dbep.EphemerisProvider` on the Chebyshev ephemeris (state of a body relative to the SSB, differentiable in `t`). Wrap the adapter with `dbep.Converted`.
*Done when:* a request for the spacecraft relative to Earth, the Moon, the Sun and the SSB works while integrating relative to another centre, the finite-difference check passes **on the converted model**
(this exercises the time terms), and an unsupported centre is refused at construction.

## 3b. DBE-P 0.9: the environment, any frame, the hidden switch (done 2026-11-28)

`DidiEnvironment` (DE440 tree, barycentres named apart, IAU orientation as `BODY:` axes) replaces `DidiEphemeris`; `make_backend` honours any frame the environment knows;
`SwitchingBackend` / `layout_backend` change the centre of integration inside a step and replace `arc_backends` (DBE-P 0.9 replaced the rule "a central-body change is a step boundary").
This also does step 5 below: orientation is the environment's `BODY:<B>` axes, not a separate capability.

## 4. Integrated asteroid and statics in the state (done 2026-11-29: `didi/dbep_bodies.py`, `BodyAdapter(IntegratedBody(...))`)

`bodies={"EROS": IntegratedBody(central="SUN", perturbers=..., gm="state"|"param")}` adds `r:EROS`, `v:EROS` and optionally `gm:EROS`. No back-reaction in v1, so the native `J["z"]` is block lower triangular.
*Done when:* a request for the spacecraft relative to the integrated body passes the conversion and finite-difference checks (the centre is an entity in `z`; `J["z"]` is not the native one).
State/parameter equivalence (DBE-P section 12, rule 5) is tested.

## 5. Orientation (done in step 3b)

DBE-P 0.9 made orientation part of the environment: `BODY:EARTH`, `BODY:MOON`, `BODY:MARS` axes of `DidiEnvironment`, from `didi.orientation.iau` (the Moon with its periodic terms),
with `orient:<B>:ra0, dec0, W0, rate`. `dbep.check_environment` passes for each. Still to do: forces that use the orientation (a gravity field in body-fixed axes) read the same
`orient:` parameters, when such a force is differentiated with respect to them.

## 6. Mass, finite burns

Mass `m` in the state when needed, `PiecewiseThrust`, finite burns: later, after gogo's first migration step runs on steps 1 to 5.

## Later

Tumbling rotation, numeric small-body centre dynamics beyond v1, reverse mode (adjoint). Kepler as a second back-end: where it lives is decided by the user (the plan below assumes didi).
