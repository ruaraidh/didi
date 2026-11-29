# didi: guide for Claude Code

didi (formerly orbprop) is a fast, differentiable, batched numerical orbit propagator in JAX. Its role in the wider project is to **provide DBE-P back-ends**: the
dynamics back-end protocol defined in the `dbep` package. gogo consumes back-ends through that protocol; didi never imports gogo.

Read first: `PLAN.md` (propagator plan and decisions), `MIGRATION.md` (rename and DBE-P adapter, in order), and `dbep/docs/DBE-P.md` plus its companion.

## Rules

* **Protocol compliance is the goal of the adapter.** The adapter must pass the `dbep` conformance suite (meta consistency, requested coordinates, finite-difference Jacobians of every leaf,
  dense consistency, chaining) at every capability level it claims. Run it before you say a step is done.
* **didi owns the variational equations.** The adapter returns every Jacobian block, with no per-call selection: `z`, every control in `u`, every parameter flagged `differentiated`, `t` and `dt`.
  What is differentiated is chosen when the adapter is built, so the Jacobian tree is fixed and a jitted function compiles once per model.
* **The state is the consumer's.** The adapter takes a `dbep.StateRequest` at construction and returns exactly those coordinates (centre, axes, unit), through `dbep.Converted` (do not
  write a second conversion). A request it cannot meet is refused at construction with `DBEPUnsupported`.
* **Pure and jittable.** `step` and `dense` are pure functions of their inputs. No exceptions inside jit: set `status` bits (max steps, underflow, outside ephemeris coverage, impact, non-finite).
* **Units and time:** km, s, kg (and derived units; no metres, no Newtons). TDB seconds past J2000. float64.
* **Names:** no `.` or `,`; `:` separates qualifiers (`gm:EROS`, `orient:MOON:ra0`).
* **Environment (DBE-P 0.9, section 8.7):** didi's models are one `DidiEnvironment` (`didi/dbep_environment.py`): DE440 as a tree, with planets and barycentres named apart
  (`MARS` is refused: the shipped kernel has `BARY:MARS`), and the orientation of Earth (rotation angle with UT1 = UTC, IAU 1976 precession: `didi/orientation/earth.py`), Moon (IAU, with its periodic terms) and Mars (IAU) as `BODY:<B>` axes with `orient:<B>:<sub>`
  parameters. Every adapter's `environment()` returns it and its id is `meta.ephemeris`. Never add a second ephemeris or orientation model elsewhere.
* **Centre of integration:** invisible to the consumer (DBE-P section 8.2, rule 10). A change of central body inside a step is `SwitchingBackend` (`didi/dbep_switching.py`).
* **Integrated bodies:** a body whose state the consumer estimates is in the state (`BodyAdapter`, `didi/dbep_bodies.py`): `r`, `v` relative to it, `r:<B>`, `v:<B>` relative to its central body,
  its GM a parameter or a state slice (the same numbers). No back-reaction: the native J["z"] is block lower triangular (tested).
* A change that affects the protocol (a Jacobian definition, a shape, a unit) is not made here: it goes through the `dbep` spec.
* Accuracy claims need their measured validity range (altitude, duration), as in `PLAN.md`. Do not state an accuracy without the test that shows it.

## Checks before you finish

```bash
python -m pytest -q tests/<one file>      # one pytest process per test file; do not edit code while the suite runs
python -m pytest -q tests/test_dbep_conformance.py     # once the adapter exists
python tools/benchmark.py                 # when the integrator or the derivative path changed
```
