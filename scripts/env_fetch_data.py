"""Download the nine datasets from CZ CELLxGENE and check them against known hashes.

About 1.3 GB. A file that is already in place with the right hash is kept, so the
script can be interrupted and run again. Only the standard library is used.

Usage: python scripts/env_fetch_data.py [--to data] [--only kidney] [--check]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://datasets.cellxgene.cziscience.com/"
#: Path under the data root, CELLxGENE file id, size in bytes, SHA-256. The hashes are
#: of the files the published results were computed from.
FILES = [
    ("tissues/kidney.h5ad", "cfd31d35-ceb2-4990-b0b5-3434ecbb7967", 343537513,
     "02d37b0cc51c2aaaf2cc27c3a2ddadd4d97bafebe247c37d64a363226ef5c6b4"),
    ("tissues/liver.h5ad", "7d2b585b-81bb-4520-a4ba-0eeeeee3bb8d", 134521993,
     "0f52c33fc90066aa79ddeed2307db47278d2c33d0d2f08b185ab8e6655aa5fb4"),
    ("tissues/pancreas.h5ad", "b257ae76-c030-4d61-9a73-775b5d195a9a", 68966719,
     "ddff1955a9949af106b14a6ed0a41d6f04c757f4e1973bbf10e7257cf03d2060"),
    ("tissues/thymus.h5ad", "3468c89a-2103-4e15-8413-3d21aa2f68df", 131391457,
     "4f2b9c3abc3f22916053e95c5f0c6f7d810ba71c232d804cb99fd10ebd6b4584"),
    ("smartseq2/kidney.h5ad", "7769f88b-96e2-46e8-a2b2-2b7282804da7", 33234927,
     "01317ea79bc33dfb927bca35930f4aec8d4138ce4aa0a60f19609a1c2158cc3e"),
    ("smartseq2/liver.h5ad", "031294f4-aaa7-4342-9086-02aa47e7e29b", 69877819,
     "f0c2b76ce3010036292aa211590d3eacd9c8e29e0944ea57c773afdd9268e81d"),
    ("smartseq2/pancreas.h5ad", "5b9778d0-b584-4b40-a288-e9aec89f74e9", 108508709,
     "d1617b35e5192551fee22361cfb293222147a996318af30e9a5989295982b17f"),
    ("smartseq2/thymus.h5ad", "e2acf5f1-ece9-4417-8a14-9299ea1df5c9", 76112842,
     "438b94df6a8aef6dea6b7d8ea906c045d02df2a9a7f3c2af465338e84ba61697"),
    ("tm-marrow.h5ad", "ed851cb0-43de-4d66-8a82-ef9a05113394", 339648372,
     "6b8050feb888ef0a860adb63aac9272853fcfc4efaff596982d9b80de4eb7081"),
]


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def good(path: Path, size: int, sha256: str) -> bool:
    return path.exists() and path.stat().st_size == size and digest(path) == sha256


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--to", type=Path,
                    default=Path(__file__).resolve().parent.parent / "data")
    ap.add_argument("--only", action="append", help="files whose path contains this")
    ap.add_argument("--check", action="store_true", help="verify only, download nothing")
    args = ap.parse_args()
    bad = 0
    for rel, file_id, size, sha256 in FILES:
        if args.only and not any(o in rel for o in args.only):
            continue
        path = args.to / rel
        if good(path, size, sha256):
            print(f"  ok       {rel}")
            continue
        if args.check:
            print(f"  {'differs' if path.exists() else 'missing'}  {rel}")
            bad += 1
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        print(f"  fetching {rel}  {size / 1e6:.0f} MB", flush=True)
        with urllib.request.urlopen(f"{BASE}{file_id}.h5ad", timeout=60) as r, \
                part.open("wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        if not good(part, size, sha256):
            part.unlink()
            print(f"  FAILED   {rel}: the download does not match the known hash")
            bad += 1
            continue
        part.replace(path)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
