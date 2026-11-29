"""MIGRATION.md step 4: a spacecraft near an integrated body (an Eros-like asteroid at 1.46 AU), the body's state in the DBE-P state.

Checks: the dbep conformance suite on the native model; requests relative to the SUN and the EARTH (the body is an entity of z, so J["z"] is
not the native one: it is T J_native T^-1 with T the conversion of the entity, checked exactly); the motion against independent integrations (scipy DOP853, pure numpy right-hand sides: the body about the Sun, the
spacecraft about the body with the Sun's tide); the block lower-triangular native J["z"] (no back-reaction); the GM as a state slice or as a
parameter gives the same numbers (DBE-P section 12, rule 5).

Finite-difference steps (native model): dbep's defaults, the Sun's GM 1e-3 of it (its effect is linear), the body's GM 1e-5 of it (measured on the
block: 2.0e-5, 2.0e-7, 2.0e-9, 7.9e-11, 9.9e-10 for steps of 1e-2 ... 1e-6 of the GM: truncation, then rounding; dbep's default, 1e-6 km^3/s^2, is
0.2 % of the GM). The converted models are not checked by finite differences: the 50 km orbit is carried in a 2.2e8 km heliocentric state, so a
step that is above float64 noise (1e-6 km and more) leaves the linear range of the relative motion, as does dbep's default (220 km). Their
dynamics is the native model's (checked above); what the conversion adds is checked exactly, and dbep's own suite checks `Converted` with an
entity centre.
"""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

import dbep
from didi.dbep_bodies import BodyAdapter, IntegratedBody, make_body_backend
from didi.ephemeris import body_gm

T0, DT = 8.5e8, 6 * 3600.0
MU_SUN = body_gm("sun")
GM_EROS = 4.46e-4
X_AST = np.array([2.18e8, 1.0e6, -3.0e6, -0.3, 24.6, 2.0])                 # km, km/s relative to the Sun
X_SC = np.array([50.0, 3.0, -2.0, 1e-4, 2.9e-3, 3e-4])                    # relative to the body
Z0 = np.concatenate([X_SC, X_AST])
U = {"dv": np.array([1e-5, -2e-5, 5e-6])}
EROS = IntegratedBody("eros", central="sun", gm=GM_EROS)


def request(centre):
    return dbep.StateRequest((dbep.SliceRequest("r", centre=centre, axes="ICRF", unit="km"),
                              dbep.SliceRequest("v", centre=centre, axes="ICRF", unit="km/s")))


@pytest.fixture(scope="module")
def native():
    return BodyAdapter(EROS, 600.0, third_bodies=("sun",))


def test_descriptor_and_triangular_state_jacobian(native):
    d = native.describe()
    assert [(s.name, s.centre) for s in d.state] == [("r", "EROS"), ("v", "EROS"), ("r:EROS", "SUN"), ("v:EROS", "SUN")]
    assert {q.name for q in d.params} == {"gm:EROS", "gm:SUN"} and d.ephemeris == native.environment().id
    J = np.asarray(native.step(Z0, U, T0, DT, {}).J["z"])
    assert np.max(np.abs(J[6:12, :6])) == 0.0                                   # the body does not feel the spacecraft
    assert np.max(np.abs(J[:6, 6:12])) > 0.0                                    # the spacecraft feels the body's state (the Sun's tide)


def test_motion_against_independent_integrations(native):
    """The body on its two-body orbit about the Sun; the spacecraft about the body (GM of the body) with the Sun as a third body (direct minus
    indirect term, the Sun at -r_body from the body). Pure numpy right-hand side, scipy DOP853 at tight tolerances."""
    def rhs(_, y):
        r, ra = y[:3], y[6:9]
        rs = -ra                                                                # the Sun relative to the body
        a_sc = -GM_EROS * r / np.linalg.norm(r) ** 3 + MU_SUN * ((rs - r) / np.linalg.norm(rs - r) ** 3 - rs / np.linalg.norm(rs) ** 3)
        a_b = -MU_SUN * ra / np.linalg.norm(ra) ** 3
        return np.concatenate([y[3:6], a_sc, y[9:12], a_b])
    z_in = Z0.copy(); z_in[3:6] += U["dv"]
    ref = solve_ivp(rhs, (0.0, DT), z_in, method="DOP853", rtol=1e-13, atol=1e-14).y[:, -1]
    got = np.asarray(native.step(Z0, U, T0, DT, {}).z)
    assert np.max(np.abs(got[6:9] - ref[6:9])) < 1e-4                          # km at 2.2e8 km (5e-13 relative)
    assert np.max(np.abs(got[:3] - ref[:3])) < 1e-8                            # km: the relative motion
    assert np.max(np.abs(got[3:6] - ref[3:6])) < 1e-12


def test_conformance_native(native):
    dbep.check_meta(native, Z0, U, T0, DT, {})
    errs = dbep.check_step_jacobians(native, Z0, U, T0, DT, {}, h={"default": 1e-6, "p.gm:SUN": 1e-3 * MU_SUN, "p.gm:EROS": 1e-5 * GM_EROS},
                                     h_time=1.0)
    assert set(errs) == {"z", "t", "dt", "u.dv", "p.gm:EROS", "p.gm:SUN"}
    dbep.check_dense(native, Z0, U, T0, DT, {}, tol=1e-9)
    dbep.check_chaining(native, Z0, U, T0, DT / 3, 2 * DT / 3, {}, tol=1e-9)


@pytest.mark.parametrize("centre", ["SUN", "EARTH"])
def test_spacecraft_requested_relative_to_another_centre(native, centre):
    """The body is an entity of z: the converted state of the spacecraft is r + r:EROS (+ the Sun relative to the centre), and J["z"] differs from
    the native one."""
    b = make_body_backend(EROS, 600.0, state=request(centre), third_bodies=("sun",))
    env = native.environment()
    sun = np.asarray(env.pose(dbep.Frame("SUN"), dbep.Frame(centre), T0).offset)
    z = Z0.copy(); z[:6] = Z0[:6] + Z0[6:12] + sun
    res = b.step(z, U, T0, DT, {})
    n = native.step(Z0, U, T0, DT, {})
    sun1 = np.asarray(env.pose(dbep.Frame("SUN"), dbep.Frame(centre), T0 + DT).offset)
    assert np.max(np.abs(np.asarray(res.z)[:6] - (np.asarray(n.z)[:6] + np.asarray(n.z)[6:12] + sun1))) < 1e-6
    assert np.max(np.abs(np.asarray(res.J["z"]) - np.asarray(n.J["z"]))) > 1e-3
    T = np.eye(12); T[:6, 6:12] = np.eye(6)                                     # spacecraft (requested) = spacecraft (native) + body
    Jz = T @ np.asarray(n.J["z"]) @ np.linalg.inv(T)
    assert np.max(np.abs(np.asarray(res.J["z"]) - Jz)) < 1e-12 * np.max(np.abs(Jz))
    for name in ("gm:EROS", "gm:SUN"):                                          # parameters move the end state only: T J_p
        assert np.max(np.abs(np.asarray(res.J["p"][name]) - T @ np.asarray(n.J["p"][name]))) <= 1e-12 * np.max(np.abs(T @ np.asarray(n.J["p"][name])))
    dbep.check_meta(b, z, U, T0, DT, {})
    dbep.check_dense(b, z, U, T0, DT, {}, tol=1e-9)


def test_gm_as_state_or_parameter_gives_the_same_numbers(native):
    """DBE-P section 12, rule 5: gm:EROS in z (a constant slice) or in p, the same state and the same sensitivity."""
    s = BodyAdapter(IntegratedBody("eros", central="sun", gm=GM_EROS, gm_in="state"), 600.0, third_bodies=("sun",))
    assert s.describe().state[-1].name == "gm:EROS" and "gm:EROS" not in {q.name for q in s.describe().params}
    a = native.step(Z0, U, T0, DT, {})
    b = s.step(np.concatenate([Z0, [GM_EROS]]), U, T0, DT, {})
    assert np.max(np.abs(np.asarray(b.z)[:12] - np.asarray(a.z))) == 0.0 and float(b.z[12]) == GM_EROS
    assert np.max(np.abs(np.asarray(b.J["z"])[:12, 12] - np.asarray(a.J["p"]["gm:EROS"]))) < 1e-15 * np.max(np.abs(np.asarray(a.J["p"]["gm:EROS"])))
    assert np.max(np.abs(np.asarray(b.J["z"])[12])) == 1.0 and np.asarray(b.J["z"])[12, 12] == 1.0


def test_refusals():
    with pytest.raises(ValueError):
        IntegratedBody("eros", central="eros")
    with pytest.raises(ValueError):
        IntegratedBody("eros", gm_in="both")
    with pytest.raises(dbep.DBEPUnsupported):
        make_body_backend(EROS, 600.0, state=request("PHOBOS"))


def test_conformance_with_srp_and_a_perturber():
    """The same with cannonball SRP on the spacecraft and Jupiter perturbing both bodies (third-body terms from DE440's ephemeris)."""
    b = BodyAdapter(IntegratedBody("eros", central="sun", perturbers=("jupiter",), gm=GM_EROS), 600.0, third_bodies=("sun", "jupiter"), srp=True)
    p = {"cr_a_m": 1e-8}
    assert {q.name for q in b.describe().params} == {"gm:EROS", "gm:SUN", "gm:BARY:JUPITER", "cr_a_m"}
    J = np.asarray(b.step(Z0, U, T0, DT, p).J["z"])
    assert np.max(np.abs(J[6:12, :6])) == 0.0
    errs = dbep.check_step_jacobians(b, Z0, U, T0, DT, p, h_time=1.0,
                                     h={"default": 1e-6, "p.gm:SUN": 1e-3 * MU_SUN, "p.gm:EROS": 1e-5 * GM_EROS,
                                        "p.gm:BARY:JUPITER": 0.5 * body_gm("jupiter"), "p.cr_a_m": 1e-10})
    # Jupiter's GM: half the GM. Its effect is linear (a third-body term), so a large step costs no truncation, and over 6 h it moves the body
    # by about 0.1 km in a 2.2e8 km state: measured 3.1e-5, 1.5e-6, 1.4e-7, 6.0e-9 for steps of 1e-3, 1e-2, 1e-1, 0.5 of the GM (rounding noise)
    assert {"p.cr_a_m", "p.gm:BARY:JUPITER"} <= set(errs)
    dbep.check_dense(b, Z0, U, T0, DT, p, tol=1e-9)
