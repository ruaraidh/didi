"""The hidden central-body switch (DBE-P 0.9, section 8.2 rule 10): one back-end for an Earth arc then a Moon arc, requested relative to the
Earth, stepped across the switch epoch as if it were not there.

Checks: the dbep conformance suite with the switch inside the step tested (finite differences of every block, dense output across the switch,
chaining with the switch inside the second step); agreement with didi's own two-arc Propagator; a step that does not cross a switch equals the
back-end of its arc.

Steps and tolerances. h_time 1 s: J["t"] of the switching step is the difference of large terms (the shortening of the first piece), and its
finite-difference error falls from 4e-6 to 3e-9 as the time step grows from 1e-3 s to 1 s (rounding noise; measured on the prototype).
check_dense to 1e-8: at t + dt/2, the switch epoch, dense output starts the Moon arc while the half-length step ends the Earth arc; their
J["dt"] differ by the integrators' truncation (1e-12 of a block of size 1), which J["t"] (of size 2.5e-4) carries as 2.7e-9 of itself.
"""
import numpy as np
import pytest

import dbep
from didi.dbep_adapter import make_backend
from didi.dbep_switching import SwitchingBackend, layout_backend
from didi.ephemeris import body_gm
from didi.forces import ForceModel
from didi.integrate import Arc
from didi.integrate.propagator import Propagator

T0 = 8.5e8
T_SW, T_END = T0 + 86400.0, T0 + 2 * 86400.0
EARTH = dbep.StateRequest((dbep.SliceRequest("r", centre="EARTH", axes="ICRF", unit="km"),
                           dbep.SliceRequest("v", centre="EARTH", axes="ICRF", unit="km/s")))
ARCS = [Arc(ForceModel("earth", ("moon", "sun")), T0, T_SW, step=600.0), Arc(ForceModel("moon", ("earth", "sun")), T_SW, T_END, step=300.0)]
Z0 = np.array([-300000.0, 50000.0, 10000.0, -0.2, -0.85, 0.05])
U = {"dv": np.array([1e-3, 0.0, -5e-4])}


@pytest.fixture(scope="module")
def backend():
    return layout_backend(ARCS, EARTH)


def test_descriptor(backend):
    d = backend.describe()
    assert isinstance(backend, SwitchingBackend) and backend.switches == (T_SW,)
    assert [(s.centre, s.axes) for s in d.state] == [("EARTH", "ICRF")] * 2 and not d.capabilities.jit
    assert {q.name for q in d.params} == {"gm:EARTH", "gm:MOON", "gm:SUN"} and d.ephemeris == backend.environment().id
    dbep.check(dbep.Requires("orbital/1", level=2, dense=True, state=EARTH, environment=d.ephemeris), d)


def test_equals_didis_two_arc_propagator(backend):
    res = backend.step(Z0, {}, T0, T_END - T0, {})
    ref = np.asarray(Propagator(ARCS, output_frame="earth")(Z0[None], t_out=np.array([T_END])))[0, -1]
    assert np.max(np.abs(np.asarray(res.z) - ref)) < 1e-6                   # km


def test_conformance_with_the_switch_inside_the_step(backend):
    dt = T_END - T0
    dbep.check_meta(backend, Z0, U, T0, dt, {})
    errs = dbep.check_step_jacobians(backend, Z0, U, T0, dt, {}, h_time=1.0,
                                     h={"default": 1e-6, "p.gm:SUN": 1e-3 * body_gm("sun"), "p.gm:MOON": 1e-3 * body_gm("moon")})
    assert set(errs) == {"z", "t", "dt", "u.dv", "p.gm:EARTH", "p.gm:MOON", "p.gm:SUN"}
    dbep.check_dense(backend, Z0, U, T0, dt, {}, tol=1e-8)
    dbep.check_chaining(backend, Z0, U, T0, 0.3 * 86400.0, 1.7 * 86400.0, {}, tol=1e-9)        # the switch inside the second step


def test_dense_after_the_switch_against_finite_differences(backend):
    """A dense epoch in the Moon piece: its J['z'] and J['t'] (the epoch moves with the start, the switch stays) against finite differences."""
    dt, ti = T_END - T0, T_SW + 0.4 * 86400.0
    d = backend.step(Z0, U, T0, dt, {}).dense(np.array([ti]), partials=True)
    f = lambda z, t: np.asarray(backend.step(z, U, t, dt, {}).dense(np.array([ti + (t - T0)])).z[0])
    h = np.array([1e-3] * 3 + [1e-6] * 3)
    fd = np.stack([(f(Z0 + h[j] * np.eye(6)[j], T0) - f(Z0 - h[j] * np.eye(6)[j], T0)) / (2 * h[j]) for j in range(6)], axis=1)
    assert np.max(np.abs(np.asarray(d.J["z"][0]) - fd)) / np.max(np.abs(fd)) < 1e-7
    fdt = (f(Z0, T0 + 1.0) - f(Z0, T0 - 1.0)) / 2.0
    # J["t"] (about 6e-4) is the difference of terms of the size of the velocity (J["dt"], about 1 km/s), so it is measured against that size:
    # the dense grid of each piece scales with its length, which a finite difference in t sees and the Jacobian (on the step's grid) does not, at
    # the integrator's truncation level (measured 3e-9 of J["dt"])
    assert np.max(np.abs(np.asarray(d.J["t"][0]) - fdt)) / np.max(np.abs(np.asarray(d.J["dt"][0]))) < 1e-7


def test_a_step_without_a_switch_is_its_arcs(backend):
    alone = make_backend(ARCS[1].model, 300.0, state=EARTH)
    a, b = backend.step(Z0, U, T_SW + 3600.0, 7200.0, {}), alone.step(Z0, U, T_SW + 3600.0, 7200.0, {})
    assert np.max(np.abs(np.asarray(a.z) - np.asarray(b.z))) == 0.0
    assert np.max(np.abs(np.asarray(a.J["z"]) - np.asarray(b.J["z"]))) == 0.0


def test_refusals():
    with pytest.raises(ValueError, match="consecutive"):
        layout_backend([ARCS[0], Arc(ARCS[1].model, T_SW + 10.0, T_END, step=300.0)], EARTH)
    with pytest.raises(ValueError, match="StateRequest"):
        layout_backend(ARCS, None)
    with pytest.raises(NotImplementedError):
        layout_backend(ARCS, EARTH).step(Z0, {}, T_END, -(T_END - T0), {})
