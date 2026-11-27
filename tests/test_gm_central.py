"""ForceModel.gm_central overrides the ephemeris GM in the central point-mass term only."""
import numpy as np
import jax.numpy as jnp
from orbprop.ephemeris import body_gm
from orbprop.forces import ForceModel
from orbprop.forces import point_mass


class _Table:
    bodies = ("earth",)
    oriented = ()
    def index(self, b): return 0


def test_gm_central_override():
    r = np.array([40000.0, 10000.0, 5000.0]); pos = jnp.zeros((1, 3))
    default = ForceModel("earth").bind(_Table())(r, pos)
    gm = 398600.4415
    over = ForceModel("earth", gm_central=gm).bind(_Table())(r, pos)
    assert np.allclose(over, point_mass.central(jnp.asarray(r), gm))
    assert np.allclose(default, point_mass.central(jnp.asarray(r), body_gm("earth")))
    assert not np.allclose(default, over, rtol=1e-12, atol=0)
