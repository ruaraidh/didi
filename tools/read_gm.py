"""Read the BODY<id>_GM values [km^3/s^2] of a NAIF text PCK (gm_de431.tpc and the like) into a JSON file.

    python tools/read_gm.py gm_de431.tpc didi/data/gm_de431.json
"""
from __future__ import annotations
import json, re, sys


def read_gm(path: str) -> dict:
    text = open(path).read()
    block = text.split("\\begindata", 1)[1].split("\\begintext", 1)[0]
    return {int(i): float(v.replace("D", "E")) for i, v in re.findall(r"BODY(\d+)_GM\s*=\s*\(\s*([-+0-9.EDed]+)\s*\)", block)}


if __name__ == "__main__":
    gm = read_gm(sys.argv[1])
    json.dump({str(k): v for k, v in sorted(gm.items())}, open(sys.argv[2], "w"), indent=1)
    print(len(gm), "values:", {k: gm[k] for k in (10, 399, 301, 4, 499)})
