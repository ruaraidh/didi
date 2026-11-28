"""MIGRATION.md step 3: requested coordinates and the DE440 ephemeris provider.

A Moon-centred force model requested relative to EARTH, SUN and SSB, and an Earth-centred one relative to the MOON (`make_backend`: `dbep.Converted` over the `Adapter` with `DidiEphemeris`):
the converted state is the native one moved by the DE440 states of the two centres, the finite-difference check passes on the converted model
(its time terms are those of the moving centres), dense output and chaining hold, and an unsupported centre is refused at construction.
Option A of the central-body decision (DBE-P section 8.2, rule 10): one back-end per arc, chained at the switch epoch (`arc_backends`).

Tolerances. Every block to 1e-6 for the EARTH request. For SUN and SSB 1e-5: the converted step recovers an 8000 km lunar orbit from a
1.5e8 km heliocentric state, so float64 rounding (about 3e-8 km) is amplified by the orbit and the finite differences have a floor of 1e-7
to 1e-6 that does not fall with the step (measured: 5e-7 / 8e-7 for state steps of 1e-2 / 1e-3). The Jacobians themselves come from automatic
differentiation. Steps: state 1e-3 (dbep's default, 1e-6 of a 1.5e8 km slice, is 150 km), time 0.1 s, third-body GMs 1e-3 of the GM.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dbep
from didi.dbep_adapter import Adapter, arc_backends, make_backend
from didi.dbep_ephemeris import DidiEphemeris
from didi.ephemeris import Ephemeris, body_gm
from didi.forces import ForceModel
from didi.integrate import Arc
from didi.integrate.propagator import Propagator

T0, DT = 8.5e8, 21600.0
EPH = DidiEphemeris()
MOON_MODEL = ForceModel("moon", ("earth", "sun"), None, True, ("moon", "earth"))
X_MOON = np.array([8000.0, 1000.0, 500.0, 0.1, 0.75, 0.1])                            # relative to the Moon, ICRF
U, P = {"dv": np.array([1e-4, -2e-4, 5e-5])}, {"cr_a_m": 1e-8}
STEPS = {"default": 1e-6, "z": 1e-3, "p.gm:SUN": 1e-3 * body_gm("sun"), "p.gm:EARTH": 1e-3 * body_gm("earth")}
TOL = {"EARTH": 1e-6, "SUN": 1e-5, "SSB": 1e-5}


def state_request(centre):
    return dbep.StateRequest((dbep.SliceRequest("r", centre=centre, axes="ICRF", unit="km"),
                              dbep.SliceRequest("v", centre=centre, axes="ICRF", unit="km/s")))


def relative(centre, t):
    """State of the Moon relative to `centre` at t (DE440)."""
    return np.asarray(EPH.state("MOON", t) - EPH.state(centre, t))


@pytest.fixture(scope="module", params=["EARTH", "SUN", "SSB"])
def converted(request):
    c = request.param
    return c, make_backend(MOON_MODEL, 300.0, state=state_request(c))


def test_provider():
    assert EPH.id == "de440"
    x = np.asarray(EPH.state("MOON", T0))
    assert 3.5e5 < np.linalg.norm(x[:3] - np.asarray(EPH.state("EARTH", T0))[:3]) < 4.1e5              # km: the Moon from the Earth
    v_ad = np.asarray(jax.jacfwd(lambda t: EPH.state("MOON", t)[:3])(jnp.asarray(T0)))
    assert np.max(np.abs(v_ad - x[3:])) < 1e-9 * np.max(np.abs(x[3:]))                                # velocity = d position / dt
    with pytest.raises(KeyError):
        EPH.state("PHOBOS", T0)
    a, b = EPH.coverage("EARTH")
    assert a <= 0.0 and b > 3.0e9                                                                     # the 2000-2100 window


def test_requested_coordinates(converted):
    c, b = converted
    d = b.describe()
    dbep.check(dbep.Requires("orbital/1", level=2, dense=True, state=state_request(c), control_frames=(("dv", "ICRF"),)), d)
    assert [s.centre for s in d.state] == [c, c] and d.ephemeris == "de440"
    z = X_MOON + relative(c, T0)
    res = b.step(z, U, T0, DT, P)
    native = Adapter(MOON_MODEL, 300.0).step(X_MOON, U, T0, DT, P)
    expect = np.asarray(native.z) + relative(c, T0 + DT)
    assert np.max(np.abs(np.asarray(res.z) - expect)) < 1e-6                                            # km: the conversion, nothing else
    assert np.allclose(np.asarray(res.J["z"]), np.asarray(native.J["z"]), rtol=0, atol=1e-9 * np.abs(np.asarray(native.J["z"])).max())
    assert np.max(np.abs(np.asarray(res.J["dt"]) - np.asarray(native.J["dt"]))) > 1e-3                 # the moving centre's time terms


def test_conformance_on_the_converted_model(converted):
    c, b = converted
    z = X_MOON + relative(c, T0)
    dbep.check_meta(b, z, U, T0, DT, P)
    errs = dbep.check_step_jacobians(b, z, U, T0, DT, P, h=STEPS, h_time=0.1, tol=TOL[c])
    assert set(errs) == {"z", "t", "dt", "u.dv", "p.cr_a_m", "p.gm:MOON", "p.gm:EARTH", "p.gm:SUN"}
    dbep.check_dense(b, z, U, T0, DT, P, tol=1e-9)
    dbep.check_chaining(b, z, U, T0, DT / 3, 2 * DT / 3, P, tol=1e-9)


def test_unsupported_centre_is_refused():
    for c in ("EROS", "PHOBOS"):
        with pytest.raises(dbep.DBEPUnsupported, match="no ephemeris"):
            make_backend(MOON_MODEL, 300.0, state=state_request(c))
    with pytest.raises(dbep.DBEPUnsupported):                                                         # axes are not converted
        make_backend(MOON_MODEL, 300.0, state=dbep.StateRequest((dbep.SliceRequest("r", centre="EARTH", axes="EME2000"),)))


def test_native_request_needs_no_conversion():
    assert isinstance(make_backend(MOON_MODEL, 300.0, state=state_request("MOON")), Adapter)
    assert isinstance(make_backend(MOON_MODEL, 300.0), Adapter)


def test_outside_the_ephemeris_window_sets_the_coverage_bit():
    b = make_backend(MOON_MODEL, 300.0, state=state_request("SUN"))
    end = Ephemeris.load().coverage("moon")[1]
    z = X_MOON + relative("SUN", end - 3600.0)
    assert int(b.step(z, {}, end - 3600.0, 7200.0, P).status) & (1 << 3)
    assert int(b.step(X_MOON + relative("SUN", T0), {}, T0, 3600.0, P).status) == 0


def test_one_back_end_per_arc_chains_across_a_change_of_central_body():
    """Option A (DBE-P section 8.2, rule 10): an Earth-centred arc then a Moon-centred one, both requested relative to EARTH, chained at the
    switch epoch, equal didi's own two-arc Propagator (which changes the central body inside)."""
    t_sw, t_end = T0 + 86400.0, T0 + 2 * 86400.0
    arcs = [Arc(ForceModel("earth", ("moon", "sun")), T0, t_sw, step=600.0), Arc(ForceModel("moon", ("earth", "sun")), t_sw, t_end, step=300.0)]
    legs = arc_backends(arcs, state_request("EARTH"))
    assert [(a, b) for a, b, _ in legs] == [(T0, t_sw), (t_sw, t_end)]
    z0 = np.array([-300000.0, 50000.0, 10000.0, -0.2, -0.85, 0.05])
    z, Phi = z0, np.eye(6)
    for a, b, be in legs:
        r = be.step(z, {}, a, b - a, {})
        z, Phi = r.z, np.asarray(r.J["z"]) @ Phi
    ref = Propagator(arcs, output_frame="earth")
    assert np.max(np.abs(np.asarray(z) - np.asarray(ref(z0[None], t_out=np.array([t_end])))[0, -1])) < 1e-6      # km
    def chain(x):
        for a, b, be in legs:
            x = be.step(x, {}, a, b - a, {}).z
        return np.asarray(x)
    h = np.array([1e-3] * 3 + [1e-6] * 3)
    fd = np.stack([(chain(z0 + h[j] * np.eye(6)[j]) - chain(z0 - h[j] * np.eye(6)[j])) / (2 * h[j]) for j in range(6)], axis=1)
    assert np.max(np.abs(Phi - fd)) / np.max(np.abs(fd)) < 1e-7


def test_moon_request_on_an_earth_centred_model():
    """The fourth centre of MIGRATION.md step 3: the state relative to the MOON while integrating about the Earth (a GEO orbit)."""
    model = ForceModel("earth", ("moon", "sun"))
    b = make_backend(model, 300.0, state=state_request("MOON"))
    assert isinstance(b, dbep.Converted)
    x_e = np.array([42164.0, 0.0, 100.0, 0.0, 3.0746, 0.01])
    z = x_e + np.asarray(EPH.state("EARTH", T0) - EPH.state("MOON", T0))
    dbep.check_meta(b, z, U, T0, DT, P)
    dbep.check_step_jacobians(b, z, U, T0, DT, P, h={"default": 1e-6, "z": 1e-3, "p.gm:SUN": 1e-3 * body_gm("sun"),
                                                    "p.gm:MOON": 1e-3 * body_gm("moon")}, h_time=0.1, tol=1e-6)
    native = Adapter(model, 300.0).step(x_e, U, T0, DT, P)
    expect = np.asarray(native.z) + np.asarray(EPH.state("EARTH", T0 + DT) - EPH.state("MOON", T0 + DT))
    assert np.max(np.abs(np.asarray(b.step(z, U, T0, DT, P).z) - expect)) < 1e-6
