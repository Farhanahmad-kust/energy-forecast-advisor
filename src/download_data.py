"""Reproducibly download and verify the UCI Appliances Energy dataset."""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip"
ARCHIVE_SHA256 = "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a"
CSV_SHA256 = "2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    archive = args.raw_dir / "appliances_energy_prediction.zip"
    csv_path = args.raw_dir / "energydata_complete.csv"
    if args.force or not archive.exists():
        urllib.request.urlretrieve(URL, archive)
    if sha256(archive) != ARCHIVE_SHA256:
        raise RuntimeError("Archive SHA-256 mismatch; delete it and download again")
    if args.force or not csv_path.exists():
        with zipfile.ZipFile(archive) as zipped:
            member = next(n for n in zipped.namelist() if n.endswith("energydata_complete.csv"))
            zipped.extract(member, args.raw_dir)
    if sha256(csv_path) != CSV_SHA256:
        raise RuntimeError("CSV SHA-256 mismatch")
    print(f"Verified {csv_path} ({CSV_SHA256})")


if __name__ == "__main__":
    main()
