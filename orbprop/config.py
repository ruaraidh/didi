"""Process-wide switches: 64-bit floats and the persistent JAX compilation cache.

    import orbprop
    orbprop.enable_cache()                  # ~/.cache/orbprop/jax, or the folder in $ORBPROP_JAX_CACHE
    orbprop.enable_cache("my/folder")

64-bit arithmetic is switched on when `orbprop` is imported: positions of 1e8 km at metre accuracy need it. The cache keeps compiled code on
disk, so a new Python process does not pay the JAX compile time again for array shapes it has seen (the same idea as `gogo.enable_cache`).
"""
from __future__ import annotations

import os
from pathlib import Path

import jax

DATA_DIR = Path(__file__).resolve().parent.parent / "data"      # extracted ephemeris, GM values, gravity fields


def enable_x64() -> None:
    """Use float64 in JAX (done once at import of `orbprop`; calling it again is harmless)."""
    jax.config.update("jax_enable_x64", True)


def enable_cache(directory=None) -> Path:
    """Turn on JAX's persistent compilation cache in `directory` (default `$ORBPROP_JAX_CACHE`, else `~/.cache/orbprop/jax`); returns the folder.
    Call it once, before the first computation."""
    path = Path(directory or os.environ.get("ORBPROP_JAX_CACHE") or Path.home() / ".cache" / "orbprop" / "jax").expanduser()
    path.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(path))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)       # cache every function, not only the slow ones
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    return path
