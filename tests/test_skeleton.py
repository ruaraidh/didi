"""Phase 0: the package imports, runs in 64-bit, the data are in place, the compile cache is used."""
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import orbprop

SUBPACKAGES = ("ephemeris", "gravity", "orientation", "forces", "integrate", "ensemble", "validate")


def test_the_package_runs_in_64_bit():
    assert jax.config.jax_enable_x64
    assert jnp.ones(3).dtype == jnp.float64 and jnp.asarray(1.0).dtype == jnp.float64


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_the_subpackages_import_and_are_documented(name):
    module = importlib.import_module(f"orbprop.{name}")
    assert module.__doc__ and "phase" in module.__doc__


def test_the_conventions_are_exact():
    c = orbprop.constants
    assert c.DAY_S == 86400.0 and c.AU_KM == 149597870.7 and c.J2000_JD == 2451545.0


def test_the_extracted_ephemeris_covers_2000_to_2100():
    d = np.load(orbprop.DATA_DIR / "de440_2000_2100.npz")
    segments = sorted({k.rsplit("_", 1)[0] for k in d.files})
    assert len(segments) == 14 and "c0_t10" in segments and "c3_t301" in segments
    for seg in segments:
        init, intlen, coef = float(d[seg + "_init"]), float(d[seg + "_intlen"]), d[seg + "_coef"]
        assert coef.ndim == 3 and coef.shape[1] == 3
        if seg in ("c1_t199", "c2_t299"):                      # constant offsets: one record for the whole kernel
            continue
        assert init <= -43200.0 and init + coef.shape[0] * intlen >= 36524 * 86400.0    # 2000-01-01 00:00 to 2100-01-01


def test_the_gm_values_are_consistent():
    gm = {int(k): v for k, v in json.loads((orbprop.DATA_DIR / "gm_de431.json").read_text()).items()}
    assert gm[10] == pytest.approx(1.3271244004193938e11, rel=1e-15)
    assert gm[399] + gm[301] == pytest.approx(gm[3], rel=1e-14)         # Earth + Moon = the barycentre


def test_enable_cache_sets_the_folder_and_caches_everything(tmp_path):
    before = jax.config.jax_compilation_cache_dir
    try:
        folder = orbprop.enable_cache(tmp_path / "jax")
        assert folder.is_dir() and jax.config.jax_compilation_cache_dir == str(folder)
        assert jax.config.jax_persistent_cache_min_compile_time_secs == 0.0
    finally:
        jax.config.update("jax_compilation_cache_dir", before)


def test_a_new_process_writes_its_compiled_code_to_the_cache(tmp_path):
    """JAX fixes its cache at the first compilation of a process, so this is checked in a fresh process."""
    code = ("import orbprop, jax, jax.numpy as jnp; orbprop.enable_cache(); "
            "jax.jit(lambda x: jnp.sin(x) * 3.0 + 1.0)(jnp.arange(7.0)).block_until_ready()")
    env = {**os.environ, "ORBPROP_JAX_CACHE": str(tmp_path / "c")}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=Path(__file__).resolve().parent.parent)
    assert any((tmp_path / "c").iterdir())
