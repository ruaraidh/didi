"""didi's DBE-P environment (DBE-P 0.9, section 8.7): DE440 as a tree with barycentres named apart, and the IAU orientation of the Earth, the
Moon and Mars, with the dbep conformance checks; and a body-fixed request through `make_backend`.

Finite differences: dbep's checks take a few steps and keep the best (the rotation angle of the Earth is about 6e4 rad in 2026, so rounding
noise grows as the time step shrinks). Tolerance 1e-6 as dbep's default.

Orientation-parameter steps of the body-fixed step check: 1e-4 rad for ra0, dec0, W0 (measured on the W0 block: the error falls as 1/h, from 8e-4
at 1e-8 rad to 3.5e-7 at 1e-4 rad, then truncation sets in, 7e-7 at 1e-3 rad: the integrator's rounding, about 1e-11 relative on a low lunar
orbit, against a column whose effect at 1e-6 rad is metres), and 1e-12 rad/s for the rate (a rotation of 8.5e-4 rad at t = 8.5e8 s; dbep's
default, 1e-6 rad/s, would turn the body by 850 rad). The rate block is checked to 1e-5: the rate turns the frame by rate x t at both ends of the
step, two rotations of 8.5e8 s x h that nearly cancel through the dynamics, and the finite difference of what is left has a floor of 4e-6
(measured: 1.3e-2, 6e-4, 1e-4, 2.1e-5, 3.9e-6, 6.3e-5 for steps of 1e-16 to 1e-11 rad/s; rounding below 1e-12, truncation above).
"""
import jax.numpy as jnp
import numpy as np
import pytest

import dbep
from dbep import Frame
from dbep.helpers import quat_to_matrix
from didi.dbep_adapter import Adapter, make_backend
from didi.dbep_environment import DidiEnvironment, dbep_name
from didi.ephemeris import Ephemeris
from didi.forces import ForceModel
from didi.orientation.iau import iau_model

T0 = 8.5e8
ENV = DidiEnvironment()


def test_environment_conformance():
    frames = [Frame("SSB"), Frame("EARTH", "BODY:EARTH"), Frame("MOON", "BODY:MOON"), Frame("BARY:EARTH", "ECLIPJ2000"), Frame("SUN"),
              Frame("BARY:MARS", "BODY:MARS"), Frame("VENUS")]
    errs = dbep.check_environment(ENV, frames, T0)
    assert max(errs.values()) < 1e-6


@pytest.mark.parametrize("src,dst", [(Frame("MOON"), Frame("MOON", "BODY:MOON")), (Frame("EARTH"), Frame("EARTH", "BODY:EARTH")),
                                     (Frame("BARY:EARTH", "ECLIPJ2000"), Frame("MOON", "BODY:MOON"))])
def test_transform_conformance(src, dst):
    dbep.check_transform(ENV, src, dst, np.array([1800.0, -400.0, 300.0, 0.2, 1.5, -0.1]), T0)


def test_barycentres_are_named_apart():
    """didi's kernel has the Mars system barycentre, not Mars: MARS is refused, never replaced by BARY:MARS. Earth and Moon hang from BARY:EARTH."""
    with pytest.raises(KeyError):
        ENV.pose(Frame("MARS"), Frame("SSB"), T0)
    eph = Ephemeris.load()
    for didi_name, frame in (("mars", "BARY:MARS"), ("earth", "EARTH"), ("emb", "BARY:EARTH"), ("venus", "VENUS")):
        got = np.asarray(ENV.pose(Frame(frame), Frame("SSB"), T0).offset)
        assert np.max(np.abs(got - np.asarray(eph.state(didi_name, T0)))) < 1e-6, frame
    assert dbep_name("mars") == "BARY:MARS" and dbep_name("earth") == "EARTH"
    d = Adapter(ForceModel("earth", ("sun", "moon", "mars")), 600.0).describe()
    assert "gm:BARY:MARS" in {q.name for q in d.params}                     # the GM of the Mars system, at its barycentre


def test_moon_relative_to_earth_is_summed_below_the_earth_moon_barycentre():
    """The tree gives the Moon relative to the Earth from the two segments below BARY:EARTH, without SSB states of 1.5e8 km."""
    eph = Ephemeris.load()
    for t in T0 + np.array([0.0, 3.3e5, 7.1e6]):
        got = np.asarray(ENV.pose(Frame("MOON"), Frame("EARTH"), t).offset)
        below = np.asarray(jnp.concatenate([eph.segment(3, 301).position(t) - eph.segment(3, 399).position(t),
                                            eph.segment(3, 301).velocity(t) - eph.segment(3, 399).velocity(t)]))
        assert np.max(np.abs(got - below)) < 1e-12


@pytest.mark.parametrize("body", ["EARTH", "MOON", "MARS"])
def test_body_axes_are_didis_iau_model(body):
    """The quaternion of BODY:<B> is the transpose of `iau_model(b).rotation` (which maps ICRF to body-fixed), to rounding of angles of 1e4 rad,
    and the default orientation parameters reproduce the model."""
    for t in (0.0, T0, 2.0e9):
        q = ENV.axes(f"BODY:{body}", t)
        R = np.asarray(iau_model(body).rotation(t))
        assert np.max(np.abs(np.asarray(quat_to_matrix(q)) - R.T)) < 1e-10
    names = {q.name for q in ENV.params()}
    assert {f"orient:{body}:{s}" for s in ("ra0", "dec0", "W0", "rate")} <= names


BODY_MOON = dbep.StateRequest((dbep.SliceRequest("r", centre="MOON", axes="BODY:MOON", unit="km"),
                               dbep.SliceRequest("v", centre="MOON", axes="BODY:MOON", unit="km/s")))
MOON_MODEL = ForceModel("moon", ("earth", "sun"))


def test_body_fixed_request_on_a_lunar_orbiter():
    """A Moon-centred model requested in the Moon's body-fixed axes: the state is the native one transformed with the environment, and every
    block (with the rotation terms in J['t'], J['dt'] and the orientation parameters of BODY:MOON) passes the finite-difference check."""
    b = make_backend(MOON_MODEL, 120.0, state=BODY_MOON)
    d = b.describe()
    assert [(s.centre, s.axes) for s in d.state] == [("MOON", "BODY:MOON")] * 2 and d.ephemeris == ENV.id
    assert {f"orient:MOON:{s}" for s in ("ra0", "dec0", "W0", "rate")} <= {q.name for q in d.params}
    x = np.array([1900.0, 300.0, 200.0, -0.2, 1.4, 0.5])                    # ICRF, relative to the Moon: a low lunar orbit
    env = b.environment()
    z = np.asarray(dbep.transform(x, Frame("MOON"), Frame("MOON", "BODY:MOON"), T0, env))
    dt = 3600.0
    res = b.step(z, {}, T0, dt, {})
    native = Adapter(MOON_MODEL, 120.0).step(x, {}, T0, dt, {})
    expect = np.asarray(dbep.transform(np.asarray(native.z), Frame("MOON"), Frame("MOON", "BODY:MOON"), T0 + dt, env))
    assert np.max(np.abs(np.asarray(res.z) - expect)) < 1e-8
    dbep.check_meta(b, z, {}, T0, dt, {})
    steps = {"default": 1e-6, "p.gm:EARTH": 1e-3 * 398600.0, "p.gm:SUN": 1e-3 * 1.327e11, "p.orient:MOON:rate": 1e-12,
             **{f"p.orient:MOON:{s}": 1e-4 for s in ("ra0", "dec0", "W0")}}
    errs = dbep.check_step_jacobians(b, z, {}, T0, dt, {}, h=steps, h_time=0.1, tol={"default": 1e-6, "p.orient:MOON:rate": 1e-5})
    assert {"p.orient:MOON:W0", "p.orient:MOON:rate", "t", "dt"} <= set(errs)
    dbep.check_dense(b, z, {}, T0, dt, {}, tol=1e-9)
    dbep.check_chaining(b, z, {}, T0, dt / 3, 2 * dt / 3, {}, tol=1e-9)
