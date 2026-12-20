from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

PEPS = [8, 20, 257, 282, 308, 318, 343, 380, 405, 448, 465, 484, 492, 498,
        515, 526, 557, 572, 584, 585, 604, 618, 634, 657, 695, 701, 3333]
URL = "https://raw.githubusercontent.com/python/peps/main/peps/pep-{n:04d}.rst"
OUT = Path(__file__).resolve().parents[1] / "data" / "corpus"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-download files that already exist")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for n in PEPS:
        dest = OUT / f"pep-{n:04d}.rst"
        if dest.exists() and not args.force:
            print(f"exists   {dest.name}")
            continue
        with urllib.request.urlopen(URL.format(n=n), timeout=30) as resp:
            dest.write_bytes(resp.read())
        print(f"fetched  {dest.name}")
    print(f"{len(PEPS)} PEPs in {OUT}")


if __name__ == "__main__":
    main()
