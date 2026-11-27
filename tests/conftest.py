"""Test configuration: the persistent compilation cache in `.jax_cache` of the project, so the test files and later runs share compiled
computations. `ORBPROP_NO_CACHE=1` runs without it (a cold run)."""
import os
from pathlib import Path

if not os.environ.get("ORBPROP_NO_CACHE"):
    import orbprop
    orbprop.enable_cache(Path(__file__).resolve().parent.parent / ".jax_cache")
