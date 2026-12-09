"""Validate package integrity, manifests, raw trial layout, and fixed analysis config."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

GROUPS = ("mac1A", "mac1B", "mac2A", "mac2B")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksums(root: Path) -> None:
    checksum_file = root / "checksums.sha256"
    if not checksum_file.is_file():
        raise SystemExit("checksums.sha256 is missing")
    failures = []
    checked = 0
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, relative = line.split("  ", 1)
        path = root / Path(relative)
        if not path.is_file() or sha256(path) != expected:
            failures.append(relative)
        checked += 1
    if failures:
        raise SystemExit(f"checksum failures: {failures[:10]}")
    print(f"checksums: {checked} files OK")


def validate(root: Path, skip_checksums: bool = False, allow_nonascii: bool = False) -> None:
    if not allow_nonascii and any(ord(char) > 127 for char in str(root)):
        raise SystemExit(f"package path must be ASCII-only: {root}")
    config = json.loads((root / "config" / "analysis_config.json").read_text(encoding="utf-8"))
    if config["draws"] != [20261002, 20261003, 20261004]:
        raise SystemExit("unexpected draw list")
    if config["groups"] != list(GROUPS) or config["models"] != ["M1", "M2", "M3"]:
        raise SystemExit("unexpected group/model list")
    if config["mac2b_m3_adapt_delta"] != 0.99 or config["default_adapt_delta"] != 0.95:
        raise SystemExit("sampler configuration changed")

    raw = root / "raw_data" / "frozen_tests" / config["arm"] / config["protocol"]
    for draw in config["draws"]:
        manifest_path = root / "manifests" / f"draw_{draw}.csv"
        manifest = pd.read_csv(manifest_path)
        if len(manifest) != 120:
            raise SystemExit(f"{manifest_path}: expected 120 rows")
        for group in GROUPS:
            part = manifest.loc[manifest["group"] == group]
            if len(part) != 30 or part["episode_id"].nunique() != 30:
                raise SystemExit(f"draw {draw}/{group}: expected 30 distinct episodes")

    trial_files = sorted(raw.glob("formal_osla_seed*/mac*/trials.csv"))
    if len(trial_files) != 120:
        raise SystemExit(f"raw data has {len(trial_files)} trials.csv files; expected 120")
    for path in trial_files:
        episodes = pd.read_csv(path, usecols=["episode_id"])["episode_id"].nunique()
        if episodes != 200:
            raise SystemExit(f"{path}: {episodes} episodes; expected 200")
    print("manifests/raw data: 3 draws, 120 source files, 200 episodes/file OK")
    if not skip_checksums:
        verify_checksums(root)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--skip-checksums", action="store_true")
    parser.add_argument("--allow-nonascii", action="store_true",
                        help="local packaging check only; server execution still requires ASCII")
    args = parser.parse_args()
    validate(args.root.resolve(), args.skip_checksums, args.allow_nonascii)


if __name__ == "__main__":
    main()

