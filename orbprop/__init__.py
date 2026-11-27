"""orbprop: a fast, differentiable, batched numerical orbit propagator (JAX).

Layout (see PLAN.md): `ephemeris` (Chebyshev bodies, hoisted tables), `gravity` (spherical harmonics, point masses), `orientation` (IAU
pole and prime meridian), `forces` (SRP, thrust), `integrate` (RK8 arcs, impulses, dense output), `ensemble` (vmap over samples,
derivatives), `validate` (oracles and comparisons).
"""
from . import constants
from .config import DATA_DIR, enable_cache, enable_x64

enable_x64()

__version__ = "0.0.1"
__all__ = ["constants", "DATA_DIR", "enable_cache", "enable_x64", "__version__"]
