"""The DBE-P adapter (MIGRATION.md step 1): the dbep conformance suite on an Earth-orbit and a cislunar case at a 2026 epoch, and the
behaviour the suite does not see (agreement with the Propagator, the RTN impulse, the piecewise acceleration, refusals, status bits).

Tolerance: every Jacobian block to 1e-6 in dbep's scale-free measure (dbep >= 0.6.2: the error of a column times the size of its input,
relative to the largest such effect of the block). Measured: 2e-8 or better on every block. Finite-difference steps: dbep's defaults
(1e-6 of the size of the input; 1e-3 s for t and dt), except
  * u.acc: 1e-12 km/s^2 (the default 1e-6 km/s^2 is a thousand times the accelerations used and leaves the linear range);
  * gm of a third body: 1e-3 of the GM. The third-body acceleration is linear in its GM, so a large step costs no truncation, and the effect of
    a 1e-6 change (millimetres at GEO over 6 h) is at the rounding level of a 42 000 km state: the error falls from 1e-5 to 2e-8 as the step
    grows from 1e-6 to 1e-3 of the GM."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import dbep
from didi import DATA_DIR
from didi.dbep_adapter import Adapter, rtn_matrix
from didi.ephemeris import Ephemeris, body_gm
from didi.forces import ForceModel
from didi.gravity import load_shadr
from didi.integrate import Arc
from didi.integrate.propagator import Propagator as JitPropagator

T0 = 8.5e8                                         # TDB s past J2000: December 2026
EARTH8 = load_shadr(DATA_DIR / "gravity" / "earth_n80.tab", degree=8, name="earth")
GEO_MODEL = ForceModel("earth", ("sun", "moon"), EARTH8, True, ("earth", "moon"))
CIS_MODEL = ForceModel("earth", ("sun", "moon"), None, True, ("earth", "moon"))
P = {"cr_a_m": 1e-8}                               # km^2/kg (0.01 m^2/kg)

CASES = {
    "earth_orbit": dict(adapter=lambda: Adapter(GEO_MODEL, step_s=600.0, dv_frame="RTN", acc_intervals=2),
                        z=np.array([42164.0, 0.0, 0.0, 0.0, 3.0746, 0.0]), u={"dv": np.array([1e-3, 2e-3, -5e-4]), "acc": np.full((2, 3), 1e-9)},
                        dt=21600.0),
    "cislunar": dict(adapter=lambda: Adapter(CIS_MODEL, step_s=1800.0, acc_intervals=3),
                     z=np.array([250000.0, 80000.0, 20000.0, -0.3, 0.9, 0.1]), u={"dv": np.array([0.0, 1e-3, 0.0]), "acc": np.full((3, 3), 1e-9)},
                     dt=86400.0),
}
STEPS = {"default": 1e-6, "u.acc": 1e-12, "p.gm:SUN": 1e-3 * body_gm("sun"), "p.gm:MOON": 1e-3 * body_gm("moon")}


@pytest.fixture(scope="module", params=list(CASES))
def case(request):
    c = CASES[request.param]
    return c["adapter"](), c["z"], c["u"], c["dt"]


def test_descriptor_and_requirement_check(case):
    a, z, u, dt = case
    d = a.describe()
    native = dbep.StateRequest((dbep.SliceRequest("r", centre="EARTH", axes="ICRF", unit="km"),
                                dbep.SliceRequest("v", centre="EARTH", axes="ICRF", unit="km/s")))
    dbep.check(dbep.Requires("orbital/1", level=2, dense=True, roles=("position", "velocity"), state=native, controls=("dv", "acc"),
                             params=("cr_a_m", "gm:EARTH"), estimated=("cr_a_m", "gm:EARTH", "gm:SUN", "gm:MOON")), d)
    assert d.ephemeris == "de440+pck00011+era-p76" == a.environment().id and d.capabilities.level == 2 and d.capabilities.dense
    frame = "RTN:EARTH" if a.dv_frame == "RTN" else "ICRF"
    assert {c.name: c.frame for c in d.controls} == {"dv": frame, "acc": "ICRF"}
    dbep.check(dbep.Requires("orbital/1", control_frames=(("dv", frame),)), d)
    wrong = "ICRF" if frame != "ICRF" else "RTN:EARTH"
    with pytest.raises(dbep.DBEPMismatch, match="frame"):                  # a consumer that expects the other frame is refused
        dbep.check(dbep.Requires("orbital/1", control_frames=(("dv", wrong),)), d)
    dbep.check_meta(a, z, u, T0, dt, P)


def test_step_jacobians(case):
    a, z, u, dt = case
    errs = dbep.check_step_jacobians(a, z, u, T0, dt, P, h=STEPS, tol=1e-6)
    assert set(errs) == {"z", "t", "dt", "u.dv", "u.acc", "p.cr_a_m", "p.gm:EARTH", "p.gm:SUN", "p.gm:MOON"}


def test_matches_the_propagator():
    """Zero controls: the adapter's step is the Propagator's arc (same RK8 map, same steps); only the ephemeris evaluation differs (inline here,
    hoisted there)."""
    a = Adapter(GEO_MODEL, step_s=600.0)
    z = CASES["earth_orbit"]["z"]
    got = np.asarray(a.step(z, {}, T0, 21600.0, P).z)
    ref = np.asarray(JitPropagator([Arc(GEO_MODEL, T0, T0 + 21600.0, step=600.0)])(z[None], srp_coeff=np.array([P["cr_a_m"] * 1e6]),
                                                                                    t_out=np.array([T0 + 21600.0])))[0, -1]
    assert np.max(np.abs(got - ref)) < 1e-9


def test_rtn_impulse_is_the_rotated_icrf_impulse():
    z = CASES["earth_orbit"]["z"]
    dv_rtn = np.array([1e-3, 2e-3, -5e-4])
    dv_icrf = np.asarray(rtn_matrix(jnp.asarray(z[:3]), jnp.asarray(z[3:])) @ dv_rtn)
    assert np.allclose(rtn_matrix(jnp.asarray(z[:3]), jnp.asarray(z[3:])).T @ rtn_matrix(jnp.asarray(z[:3]), jnp.asarray(z[3:])), np.eye(3))
    r_rtn = Adapter(CIS_MODEL, step_s=600.0, dv_frame="RTN").step(z, {"dv": dv_rtn}, T0, 7200.0, P)
    r_icrf = Adapter(CIS_MODEL, step_s=600.0).step(z, {"dv": dv_icrf}, T0, 7200.0, P)
    assert np.max(np.abs(np.asarray(r_rtn.z) - np.asarray(r_icrf.z))) < 1e-9
    # the frame depends on the state: J["z"] differs from the ICRF model's by the derivative of the rotation
    assert np.max(np.abs(np.asarray(r_rtn.J["z"]) - np.asarray(r_icrf.J["z"]))) > 1e-9


def test_piecewise_acceleration_acts_in_its_interval():
    """Acceleration only in the second of two intervals == a half step without it, then a half step with it (same RK8 nodes)."""
    z, dt, a_vec = CASES["cislunar"]["z"], 21600.0, np.array([2e-9, -1e-9, 5e-10])
    two = Adapter(CIS_MODEL, step_s=1800.0, acc_intervals=2).step(z, {"acc": np.stack([np.zeros(3), a_vec])}, T0, dt, P)
    one = Adapter(CIS_MODEL, step_s=1800.0, acc_intervals=1)
    first = one.step(z, {"acc": np.zeros((1, 3))}, T0, dt / 2, P)
    second = one.step(first.z, {"acc": a_vec[None]}, T0 + dt / 2, dt / 2, P)
    assert np.max(np.abs(np.asarray(two.z) - np.asarray(second.z))) < 1e-9
    assert np.max(np.abs(np.asarray(two.z) - np.asarray(first.z))) > 1e-3          # and it does act


def test_differentiated_parameters_are_fixed_at_construction():
    a = Adapter(CIS_MODEL, step_s=1800.0, differentiate=("gm:EARTH",))
    d = a.describe()
    assert d.differentiated_params() == ("gm:EARTH",)
    z = CASES["cislunar"]["z"]
    r = a.step(z, {}, T0, 3600.0, P)
    assert set(r.J["p"]) == {"gm:EARTH"}
    r2 = a.step(z, {}, T0, 3600.0, {"cr_a_m": 3e-8})                          # a fixed parameter still acts on the state
    assert np.max(np.abs(np.asarray(r2.z) - np.asarray(r.z))) > 0.0
    dbep.check_meta(a, z, {}, T0, 3600.0, P)


def test_refusals():
    for sl in ((dbep.SliceRequest("r", centre="MOON"),), (dbep.SliceRequest("v", axes="EME2000"),), (dbep.SliceRequest("r", unit="m"),),
               (dbep.SliceRequest("m"),)):
        with pytest.raises(dbep.DBEPUnsupported):
            Adapter(CIS_MODEL, step_s=600.0, state=dbep.StateRequest(sl))
    with pytest.raises(ValueError, match="cannot differentiate"):
        Adapter(CIS_MODEL, step_s=600.0, differentiate=("gm:MARS",))
    with pytest.raises(ValueError, match="multiple of acc_intervals"):
        Adapter(CIS_MODEL, step_s=600.0, acc_intervals=3, n_steps=4)
    a = Adapter(CIS_MODEL, step_s=600.0)
    with pytest.raises(TypeError, match="n_steps"):
        jax.jit(lambda dt: a.step(CASES["cislunar"]["z"], {}, T0, dt, P).z)(3600.0)


def test_traced_duration_with_fixed_steps():
    a = Adapter(CIS_MODEL, step_s=600.0, n_steps=6)
    z = CASES["cislunar"]["z"]
    f = jax.jit(lambda dt: a.step(z, {}, T0, dt, P).z)
    assert np.max(np.abs(np.asarray(f(3600.0)) - np.asarray(a.step(z, {}, T0, 3600.0, P).z))) < 1e-12


def test_status_bits():
    a = Adapter(CIS_MODEL, step_s=1800.0)
    z = CASES["cislunar"]["z"]
    assert int(a.step(z, {}, T0, 3600.0, P).status) == 0
    end = Ephemeris.load().coverage("earth")[1]
    assert int(a.step(z, {}, end - 1800.0, 3600.0, P).status) & (1 << 3)            # leaves the ephemeris window
    assert int(a.step(np.full(6, np.nan), {}, T0, 3600.0, P).status) & (1 << 5)      # non-finite


def test_bind_gm_override():
    """ForceModel.bind(gm=...) replaces the point-mass GMs (the adapter's route to differentiating them)."""
    from didi.ephemeris.table import EphemerisTable
    stub = EphemerisTable(None, None, None, ("earth", "sun"), ())
    m = ForceModel("earth", ("sun",))
    r, pos = jnp.array([40000.0, 1000.0, 0.0]), jnp.array([[0.0, 0.0, 0.0], [1.4e8, 3e7, 1e7]])
    base = m.bind(stub)(r, pos)
    assert np.allclose(m.bind(stub, gm={"earth": body_gm("earth"), "sun": body_gm("sun")})(r, pos), base, rtol=1e-15, atol=0)
    assert not np.allclose(m.bind(stub, gm={"sun": 2 * body_gm("sun")})(r, pos), base, rtol=1e-12, atol=0)


def _accuracy(a, z, u, dt):
    """The step's accuracy, measured: relative change of the end state when the step size is halved."""
    half = Adapter(a.model, step_s=a.step_s / 2, dv_frame=a.dv_frame, acc_intervals=a.acc_intervals)
    return float(np.max(np.abs(np.asarray(a.step(z, u, T0, dt, P).z) - np.asarray(half.step(z, u, T0, dt, P).z))) / np.max(np.abs(z)))


def test_dense_output(case):
    """MIGRATION step 2: dense output equals the step at t + dt and a half-length step at t + dt/2, every block, with the tolerance taken from the
    step's measured accuracy (1000 times its step-halving change, at least 1e-12), not a fixed number. Impulses only: a piecewise acceleration
    is defined relative to the step (dbep's check_dense refuses it at the half step)."""
    a, z, u, dt = case
    u = {"dv": u["dv"]}
    tol = max(1e-12, 1e3 * _accuracy(a, z, u, dt))
    errs = dbep.check_dense(a, z, u, T0, dt, P, tol=tol)
    assert max(errs.values()) < tol
    dbep.check_chaining(a, z, u, T0, dt / 3, 2 * dt / 3, P, tol=tol)


def test_dense_epochs_and_partials():
    """Dense states at many epochs equal separate steps on the same grid; the J["dt"] of dense output is the derivative with respect to each epoch's
    offset (finite differences of the dense state); partials=False returns states only."""
    a = Adapter(CIS_MODEL, step_s=1800.0)
    z, u, dt = CASES["cislunar"]["z"], {"dv": np.array([0.0, 1e-3, 0.0])}, 86400.0
    res = a.step(z, u, T0, dt, P)
    taus = np.array([0.0, 900.0, 1800.0, 30000.0, 43200.0, 86400.0])
    dn = res.dense(T0 + taus, partials=True)
    assert res.dense(T0 + taus).J is None and np.allclose(np.asarray(res.dense(T0 + taus).z), np.asarray(dn.z), rtol=0, atol=0)
    for k in (2, 4, 5):                                               # epochs on nodes: a separate step of that length on the same grid
        step_k = a.step(z, u, T0, taus[k], P)
        assert np.max(np.abs(np.asarray(dn.z[k]) - np.asarray(step_k.z))) <= 1e-12 * np.max(np.abs(z))
    assert np.max(np.abs(np.asarray(dn.z[0]) - (z + np.concatenate([np.zeros(3), u["dv"]])))) < 1e-12      # at t: after the impulse
    h = 1.0
    fd = (np.asarray(res.dense(T0 + taus[1:4] + h).z) - np.asarray(res.dense(T0 + taus[1:4] - h).z)) / (2 * h)
    assert np.max(np.abs(fd - np.asarray(dn.J["dt"][1:4]))) / np.max(np.abs(fd)) < 1e-8
