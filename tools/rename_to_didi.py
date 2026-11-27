"""Rename the project orbprop -> didi in place.  Run from the repository root:   python tools/rename_to_didi.py [--dry-run]

* the package directory orbprop/ becomes didi/
* every text file: `orbprop` -> `didi`, `Orbprop` -> `Didi`, `ORBPROP_` -> `DIDI_` (environment variables)
* binary files, .git, .jax_cache and __pycache__ are left alone
Afterwards: pip install -e . ; run the test suite one file at a time; delete stale caches (~/.cache/orbprop is not touched)."""
import os, sys

DRY = "--dry-run" in sys.argv
SKIP_DIRS = {".git", ".jax_cache", "__pycache__", ".pytest_cache", "site", "build", "dist"}
SUBS = (("ORBPROP_", "DIDI_"), ("Orbprop", "Didi"), ("orbprop", "didi"))
changed = 0
for root, dirs, files in os.walk("."):
    dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.endswith(".egg-info")]
    for f in files:
        p = os.path.join(root, f)
        try:
            with open(p, encoding="utf-8") as fh:
                s = fh.read()
        except (UnicodeDecodeError, OSError):
            continue
        t = s
        for a, b in SUBS:
            t = t.replace(a, b)
        if t != s:
            changed += 1
            print("edit", p)
            if not DRY:
                with open(p, "w", encoding="utf-8") as fh:
                    fh.write(t)
if os.path.isdir("orbprop"):
    print("rename orbprop/ -> didi/")
    if not DRY:
        os.rename("orbprop", "didi")
print(f"{changed} files edited" + (" (dry run)" if DRY else ""))
