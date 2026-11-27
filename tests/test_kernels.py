"""The compile-once engine: agrees with the fully jitted engine, and layout / epoch / step count / output count do not compile again."""
import numpy as np

from orbprop.forces import ForceModel
from orbprop.integrate import Arc, JitPropagator, Propagator
from orbprop.integrate import kernels as K

from test_integrate import EPH, T0, x_ecc

M_E = ForceModel("earth", third_bodies=("sun", "moon"))
M_S = ForceModel("sun", third_bodies=("earth", "jupiter"))


def arcs(shift=0.0, n=(300, 70, 90), span=(1.5, 3.0, 5.0)):
    t = [T0 + shift] + [T0 + shift + s * 86400 for s in span]
    ms = [M_E, M_E, M_S]
    return [Arc(ms[i], t[i], t[i + 1], step=(t[i + 1] - t[i]) / n[i]) for i in range(3)]


def compiled():
    """Total number of compiled executables held by the shared kernels."""
    fns = [f for mk, _ in K._REGISTRY.values() for f in mk._cache.values()] + [f for pair in K._SHIFT.values() for f in pair]
    return sum(f._cache_size() for f in fns)


X0 = np.array([x_ecc() + np.array([d, 0, 0, 0, 0, 0]) for d in (0.0, 1.0, 5.0)])
DV = [np.array([0.01, 0, 0.02]), np.array([0.0, 0.03, 0.0])]
T_OUT = np.sort(T0 + np.random.default_rng(0).uniform(0, 5 * 86400, 37))


def test_values_and_errors_agree_with_the_jitted_engine():
    for frame in (None, "earth", "sun"):
        a = np.asarray(JitPropagator(arcs(), EPH, frame)(X0, 0.01, DV, T_OUT)); b = np.asarray(Propagator(arcs(), EPH, frame)(X0, 0.01, DV, T_OUT))
        # the stage epochs are formed in another operation order: one ulp of a 3e8 s epoch (6e-8 s) times 30 km/s is 2e-6 km in the ephemeris
        assert np.abs(a - b)[..., :3].max() < 1e-4 and np.abs(a - b)[..., 3:].max() < 1e-8
    ea = JitPropagator(arcs(), EPH).step_errors(X0, 0.01, DV); eb = Propagator(arcs(), EPH).step_errors(X0, 0.01, DV)
    assert all(np.abs(p - q).max() < 1e-6 * max(p.max(), 1e-12) for p, q in zip(ea, eb))


def test_sensitivities_agree_with_the_jitted_engine():
    for cols in (None, ("state", "dv2"), ("tau1", "tau2", "epoch")):
        _, Jo = JitPropagator(arcs(), EPH, "earth").sensitivities(X0, 0.01, DV, T_OUT, columns=cols)
        _, Jn = Propagator(arcs(), EPH, "earth").sensitivities(X0, 0.01, DV, T_OUT, columns=cols)
        assert np.abs(np.asarray(Jo) - np.asarray(Jn)).max() < 1e-7 * np.abs(np.asarray(Jo)).max()


def test_sample_chunks_give_the_same_result():
    P = Propagator(arcs(), EPH, "earth")
    a = np.asarray(P(X0, 0.01, DV, T_OUT)); b = np.asarray(P(X0, 0.01, DV, T_OUT, chunk=2))
    assert np.abs(a - b).max() < 1e-12 * np.abs(a).max()


def test_a_new_epoch_layout_step_count_and_output_count_do_not_compile_again():
    Propagator(arcs(), EPH, "sun")(X0, 0.01, DV, T_OUT)                                  # compiles the kernels (values)
    Propagator(arcs(), EPH, "sun").sensitivities(X0, 0.01, DV, T_OUT, columns=("state", "dv1", "epoch"))
    Propagator(arcs(), EPH, "sun").step_errors(X0, 0.01, DV)
    before = compiled()
    shift = 86400.0 * 40
    for n, span in (((123, 45, 60), (1.5, 3.0, 5.0)), ((500, 20, 33), (0.7, 2.0, 6.0))):  # other steps, other arc lengths, other epoch
        P = Propagator(arcs(shift, n, span), EPH, "sun")
        t = T0 + shift + np.sort(np.random.default_rng(1).uniform(0, span[-1] * 86400, 29))     # another number of outputs (same power-of-two bucket per chunk)
        P(X0 + 1.0, 0.02, DV, t); P.step_errors(X0, 0.01, DV)
        P.sensitivities(X0, 0.01, DV, t, columns=("state", "dv1", "epoch"))
    assert compiled() == before


def test_events_agree_with_the_jitted_engine():
    grid = np.linspace(T0, T0 + 5 * 86400, 400)
    res = []
    for cls in (JitPropagator, Propagator):
        P = cls(arcs(), EPH, "earth")
        res.append(P.events(X0, 0.01, DV, P.event_distance("earth", 30000.0), grid, direction=0, columns=("state", "dv1", "tau1")))
    a, b = res
    assert a.found.all() and b.found.all()
    assert np.abs(a.t - b.t).max() < 1e-6 and np.abs(a.y - b.y).max() < 1e-6
    assert np.abs(a.dy_dp - b.dy_dp).max() < 1e-7 * np.abs(a.dy_dp).max()


def test_srp_scale_of_an_arc_is_a_scale_of_the_coefficient_and_survives_tune_and_refine():
    from dataclasses import replace
    ms = ForceModel("sun", ("earth", "jupiter"), srp=True)
    a = [Arc(ms, T0, T0 + 5 * 86400, step=86400.0), Arc(ms, T0 + 5 * 86400, T0 + 10 * 86400, step=86400.0)]
    x = np.array([1.4e8, 2e7, 5e6, -5.0, 28.0, 10.0]); t = T0 + np.array([3.0, 8.0, 10.0]) * 86400
    scaled = Propagator([a[0], replace(a[1], srp_scale=2.0)], EPH, "sun")
    plain = Propagator(a, EPH, "sun")
    assert np.abs(np.asarray(scaled(x, 0.01, t_out=t))[:1] - np.asarray(plain(x, 0.01, t_out=t))[:1]).max() < 1e-9      # arc 0 unchanged
    # second arc alone from the same state: scale 2 with k equals scale 1 with 2k
    b0 = Propagator([replace(a[1], srp_scale=2.0)], EPH, "sun"); b1 = Propagator([a[1]], EPH, "sun")
    assert np.abs(np.asarray(b0(x, 0.01, t_out=t[1:])) - np.asarray(b1(x, 0.02, t_out=t[1:]))).max() < 1e-9
    assert all(p.arcs[1].srp_scale == 2.0 for p in (scaled.refined(2), scaled.tune(x, 0.01, tol_pos=1e-2)[0]))
