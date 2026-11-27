"""OEM files as ephemeris bodies: the Chebyshev fit and `Ephemeris.with_segment`."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from orbprop.ephemeris import Ephemeris, fit_segment, read_oem

from test_integrate import EPH, T0

DAY = 86400.0


def synthetic_oem(path, t, x, centre="SUN"):
    from datetime import datetime, timedelta
    f = lambda s: (datetime(2000, 1, 1, 12) + timedelta(seconds=float(s))).isoformat(timespec="microseconds")
    with open(path, "w") as fh:
        fh.write("CCSDS_OEM_VERS = 1.0\n\nMETA_START\nOBJECT_NAME = X\nCENTER_NAME = %s\nREF_FRAME = EME2000\nTIME_SYSTEM = TDB\nMETA_STOP\n\n" % centre)
        for ti, xi in zip(t, x):
            fh.write(f(ti) + " " + " ".join(f"{v:.12f}" for v in xi) + "\n")


def test_fit_through_oem_states_reproduces_the_ephemeris_off_the_grid(tmp_path):
    t = T0 + np.arange(0, 40 * DAY + 1, 3 * 3600.0)
    x = np.asarray(EPH.state("earth", t) - EPH.state("sun", t))
    synthetic_oem(tmp_path / "e.oem", t, x)
    blocks = read_oem(tmp_path / "e.oem")
    assert len(blocks) == 1 and blocks[0]["CENTER_NAME"] == "SUN" and blocks[0]["t"].shape == t.shape
    assert np.abs(blocks[0]["t"] - t).max() < 1e-5 and np.abs(blocks[0]["x"] - x).max() < 1e-9
    seg, rep = fit_segment(blocks[0]["t"], blocks[0]["x"], intlen=4 * DAY, n_coef=20)
    assert rep["max_position_residual_km"] < 1e-5 and rep["max_velocity_residual_km_s"] < 1e-9 and rep["n_records"] == 10
    assert rep["max_position_jump_km"] < 1e-4
    eph2 = EPH.with_segment("probe", seg, centre="sun")
    te = T0 + np.sort(np.random.default_rng(2).uniform(0, 40 * DAY, 200))                    # between the OEM epochs
    d = np.asarray(eph2.state("probe", te) - (EPH.state("earth", te) - EPH.state("sun", te) + EPH.state("sun", te)))
    assert np.abs(d[:, :3]).max() < 1e-4 and np.abs(d[:, 3:]).max() < 1e-8                  # 10 cm, 0.01 mm/s
    assert eph2.coverage("probe") == (float(T0), float(T0) + 40 * DAY)


def test_added_body_works_under_jit_vmap_and_grad_and_old_bodies_are_unchanged():
    t = T0 + np.arange(0, 8 * DAY + 1, 3 * 3600.0)
    seg, _ = fit_segment(t, np.asarray(EPH.state("moon", t) - EPH.state("sun", t)), intlen=2 * DAY, n_coef=16)
    eph2 = EPH.with_segment("probe", seg)
    f = jax.jit(lambda e, tt: e.position("probe", tt) - e.position("moon", tt))
    assert np.abs(np.asarray(f(eph2, jnp.asarray(T0 + 3 * DAY)))).max() < 1e-3
    g = jax.grad(lambda tt: jnp.sum(eph2.position("probe", tt)))(T0 + 3 * DAY)
    assert np.isfinite(float(g))
    assert np.abs(np.asarray(eph2.position("earth", T0 + 2 * DAY) - EPH.position("earth", T0 + 2 * DAY))).max() == 0
    assert np.asarray(jax.vmap(lambda tt: eph2.positions(("probe", "sun"), tt))(jnp.asarray(t[:5]))).shape == (5, 2, 3)


def test_errors():
    t = T0 + np.arange(0, 8 * DAY + 1, 3 * 3600.0)
    seg, _ = fit_segment(t, np.asarray(EPH.state("moon", t) - EPH.state("sun", t)), intlen=2 * DAY, n_coef=16)
    with pytest.raises(ValueError):
        EPH.with_segment("earth", seg)
    eph2 = EPH.with_segment("probe", seg)
    with pytest.raises(ValueError):
        eph2.with_segment("probe", seg)
    with pytest.raises(ValueError):
        fit_segment(t[:5], np.zeros((5, 6)), intlen=2 * DAY, n_coef=16)
    with pytest.raises(ValueError):
        eph2.position("nobody", T0)


def test_shipped_apophis_segment():
    from orbprop.ephemeris import with_apophis
    e = with_apophis(EPH)
    a, b = e.coverage("apophis")
    t0 = 631108800.0                                           # 2020-01-01 TDB
    assert abs(a - t0) < 1.0 and abs(b - 923832000.0) < 1.0 and b < 10695.375 * DAY                       # ends before the April 2029 encounter
    t = np.linspace(a, b - 1.0, 400)
    r = np.linalg.norm(np.asarray(e.position("apophis", t) - e.position("sun", t)), axis=1) / 1.495978707e8
    assert 0.7 < r.min() and r.max() < 1.35                                                        # Apophis orbit: 0.746 to 1.099 AU (+ the Earth-perturbed range)
    h = 5.0
    v = np.asarray(e.velocity("apophis", t[::40]))
    fd = np.asarray(e.position("apophis", t[::40] + h) - e.position("apophis", t[::40] - h)) / (2 * h)
    assert np.abs(v - fd).max() < 1e-7                                                              # the velocity is the derivative of the position
    with pytest.raises(ValueError):
        e.check_range(a, b + 3 * DAY, "apophis")
