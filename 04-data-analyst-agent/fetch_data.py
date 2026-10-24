"""Fetch and verify the two public evaluation datasets (stdlib only).

Development: Palmer Penguins (CC0 1.0), allisonhorst/palmerpenguins.
Held-out:    UCI Auto MPG (CC BY 4.0), UCI ML Repository dataset id 9.

Files are pinned by SHA-256 and written to ``data/``, which is git-ignored.
Use ``--from-dir`` to import files that were downloaded by other means.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import socket
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

PENGUINS_URL = ("https://raw.githubusercontent.com/allisonhorst/palmerpenguins/"
                "8957207b78d6ccd1b4654a9dd9c9041b657478ab/inst/extdata/penguins.csv")
PENGUINS_SHA256 = "f204db2c753b0937caac3cb35258562c14f073e4bbc76be24b4c51ce22767a93"

AUTO_MPG_URL = "https://archive.ics.uci.edu/static/public/9/auto+mpg.zip"
AUTO_MPG_ZIP_SHA256 = "5fc1507522b73b8050d3aa45df51eefe1b666ae5f428a5f1347b6483339f1003"
AUTO_MPG_DATA_SHA256 = "48b830e11feee5572525f8f1691ddb9d38d3d7b7063edcd8fca672c2a5e17d8d"
AUTO_MPG_COLUMNS = ["mpg", "cylinders", "displacement", "horsepower", "weight",
                    "acceleration", "model_year", "origin", "car_name"]


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download(url: str) -> bytes:
    # Force IPv4: IPv6 routes on this machine are known to stall.
    original = socket.getaddrinfo

    def ipv4_only(host, port, family=0, *args, **kwargs):
        return original(host, port, socket.AF_INET, *args, **kwargs)

    socket.getaddrinfo = ipv4_only
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()
    finally:
        socket.getaddrinfo = original


def _checked(data: bytes, expected: str, name: str) -> bytes:
    actual = sha256(data)
    if actual != expected:
        raise SystemExit(f"{name}: SHA-256 mismatch ({actual} != {expected})")
    return data


def auto_mpg_to_csv(raw: bytes) -> str:
    """Convert the whitespace-delimited UCI file to CSV; '?' becomes empty."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(AUTO_MPG_COLUMNS)
    for line in raw.decode("ascii").splitlines():
        if not line.strip():
            continue
        numeric, name = line.split("\t", 1)
        values = numeric.split()
        if len(values) != 8:
            raise SystemExit(f"Unexpected Auto MPG row: {line!r}")
        writer.writerow(["" if v == "?" else v for v in values] + [name.strip().strip('"')])
    return out.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path,
                        help="directory holding penguins.csv and auto+mpg.zip")
    args = parser.parse_args()
    DATA_DIR.mkdir(exist_ok=True)

    if args.from_dir:
        penguins = (args.from_dir / "penguins.csv").read_bytes()
        archive = (args.from_dir / "auto+mpg.zip").read_bytes()
    else:
        penguins = _download(PENGUINS_URL)
        archive = _download(AUTO_MPG_URL)
    _checked(penguins, PENGUINS_SHA256, "penguins.csv")
    _checked(archive, AUTO_MPG_ZIP_SHA256, "auto+mpg.zip")
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        raw = _checked(zf.read("auto-mpg.data"), AUTO_MPG_DATA_SHA256, "auto-mpg.data")

    (DATA_DIR / "penguins.csv").write_bytes(penguins)
    converted = auto_mpg_to_csv(raw)
    (DATA_DIR / "auto_mpg.csv").write_text(converted, encoding="utf-8")
    print(f"penguins.csv  sha256={PENGUINS_SHA256}")
    print(f"auto_mpg.csv  sha256={sha256(converted.encode('utf-8'))} (derived)")


if __name__ == "__main__":
    main()

