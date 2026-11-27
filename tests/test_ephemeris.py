import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))
import ephemeris_np as ref

from orbprop import DATA_DIR
from orbprop.ephemeris import BODIES, Ephemeris, body_gm, build_table, stage_times
from orbprop.orientation import iau_model

EPH = Ephemeris.load()
T = np.linspace(1e6, 3.1e9, 41)
BSP = Path(os.environ.get("ORBPROP_DE440_BSP", "/mnt/user-data/uploads/de440.bsp"))


@pytest.mark.parametrize("body", ["sun", "earth", "moon", "mars"])
def test_position_matches_numpy_reference(body):
    assert np.abs(np.asarray(EPH.position(body, T)) - ref.body(body, T)).max() < 1e-6


def test_all_segments_match_numpy_chebval():
    for (c, t) in EPH.keys:
        assert np.abs(np.asarray(EPH.segment(c, t).position(T)) - ref.segment(c, t, T)).max() < 1e-6


def test_velocity_is_the_exact_derivative_of_position():
    t = jnp.asarray(T[:9])
    for body in ("earth", "moon", "mercury"):
        v = EPH.velocity(body, t)
        jac = jax.vmap(jax.jacfwd(lambda s: EPH.position(body, s)))(t)
        assert np.abs(np.asarray(v) - np.asarray(jac)).max() < 1e-12


def test_velocity_matches_finite_difference_and_is_physical():
    t, dt = 1.2e9, 10.0
    fd = (np.asarray(EPH.position("moon", t + dt)) - np.asarray(EPH.position("moon", t - dt))) / (2 * dt)
    assert np.abs(fd - np.asarray(EPH.velocity("moon", t))).max() < 1e-7
    assert 29.0 < np.linalg.norm(EPH.velocity("earth", t)) < 30.6          # km/s


def test_continuity_across_record_boundaries():
    seg = EPH.segment(0, 3)
    tb = float(seg.init) + 100 * float(seg.intlen)
    for eps in (1e-6, 1e-3):
        a = np.asarray(seg.position(tb - eps)); b = np.asarray(seg.position(tb + eps))
        assert np.abs(a - b).max() < 31.0 * 2 * eps * 1.5 + 1e-7      # <= speed x gap (the EMB moves ~30 km/s)
    va, vb = np.asarray(seg.velocity(tb - 1e-6)), np.asarray(seg.velocity(tb + 1e-6))
    assert np.abs(va - vb).max() < 1e-9


def test_window_ends_and_range_errors():
    a, b = EPH.coverage()
    EPH.check_range(a, b)
    with pytest.raises(ValueError, match="outside the extracted"):
        EPH.check_range(a - 1.0, b)
    with pytest.raises(ValueError, match="outside the extracted"):
        EPH.check_range(a, b + 1.0)
    assert np.isfinite(np.asarray(EPH.position("earth", a))).all() and np.isfinite(np.asarray(EPH.position("earth", b))).all()


def test_single_record_offset_segments():
    for key in ((1, 199), (2, 299)):
        seg = EPH.segment(*key)
        assert seg.coef.shape[0] >= 1
        assert np.isfinite(np.asarray(seg.position(T))).all()
    assert np.abs(np.asarray(EPH.position("mercury", T)) - np.asarray(EPH.position("emb", T))).max() > 1e6      # sanity: different bodies


def test_unknown_body_names_the_options():
    with pytest.raises(ValueError, match="unknown body.*earth"):
        EPH.position("vulcan", 0.0)
    with pytest.raises(ValueError, match="no GM"):
        body_gm("vulcan")


def test_gm_values():
    assert abs(body_gm("earth") + body_gm("moon") - body_gm("emb")) < 1e-6
    assert 1.327e11 < body_gm("sun") < 1.3275e11
    assert 398600.0 < body_gm("earth") < 398602.0


def test_shapes_and_batching():
    t = jnp.zeros((4, 3))
    assert EPH.position("earth", t).shape == (4, 3, 3)
    assert EPH.state("earth", t).shape == (4, 3, 6)
    assert EPH.positions(("sun", "earth", "moon"), t).shape == (4, 3, 3, 3)
    assert EPH.position("earth", 0.0).shape == (3,)


def test_ephemeris_is_a_pytree_and_jit_argument():
    f = jax.jit(lambda e, t: e.position("moon", t) - e.position("earth", t))
    d = np.asarray(f(EPH, jnp.asarray(T)))
    assert np.abs(d - (ref.body("moon", T) - ref.body("earth", T))).max() < 1e-6
    assert 350000 < np.linalg.norm(d, axis=-1).min() and np.linalg.norm(d, axis=-1).max() < 410000


def test_table_values_and_shapes():
    c = (0.0, 0.5, 1.0)
    tab = build_table(EPH, ("sun", "earth", "moon"), 1e8, 600.0, 50, c, orientation=("earth", "moon"))
    assert tab.positions.shape == (50, 3, 3, 3) and tab.rotations.shape == (50, 3, 2, 3, 3)
    tt = stage_times(1e8, 600.0, 50, c)
    assert np.allclose(np.asarray(tab.times), tt)
    assert np.abs(np.asarray(tab.positions[:, :, tab.index("moon")]) - np.asarray(EPH.position("moon", tt))).max() == 0
    R = np.asarray(iau_model("moon").rotation(tt))
    assert np.abs(np.asarray(tab.rotations[:, :, tab.oriented_index("moon")]) - R).max() < 1e-14
    # stage times of consecutive steps coincide where c=1 of step k meets c=0 of step k+1
    assert np.allclose(tt[:-1, 2], tt[1:, 0])


def test_table_is_a_jit_argument_and_static_names():
    tab = build_table(EPH, ("sun", "earth"), 0.0, 600.0, 10)
    f = jax.jit(lambda t: t.positions[:, :, t.index("earth")].sum())
    assert np.isfinite(float(f(tab)))
    assert tab.rotations is None


def test_table_refuses_a_grid_outside_the_window():
    with pytest.raises(ValueError, match="outside"):
        build_table(EPH, ("sun",), 3.15e9, 3600.0, 10000)


@pytest.mark.skipif(not BSP.exists(), reason="de440.bsp not available")
def test_against_jplephem_de440():
    from jplephem.spk import SPK
    k = SPK.open(str(BSP))
    t = np.array([1e7, 4e8, 1.5e9, 2.9e9])
    jd0, jd1 = 2451545.0, t / 86400.0                      # two-part JD (avoids reference rounding)
    for body in ("earth", "moon", "mars", "sun"):
        r = sum(k[c, tg].compute(jd0, jd1) for c, tg in BODIES[body])          # km, shape (3, n)
        assert np.abs(np.asarray(EPH.position(body, t)).T - r).max() < 1e-3       # km (1 m): the reference's own epoch resolution is ~1 cm
