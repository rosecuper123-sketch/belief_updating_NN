"""Validate the frozen extra-ten manifests without touching formal-fit outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_DRAWS = list(range(20261010, 20261020))
EXPECTED_NETWORKS = 30
EXPECTED_TRIALS = 120


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate(root: Path) -> None:
    config = json.loads((root / "config" / "mac2b_m3_extra10.json").read_text(encoding="utf-8"))
    required = {
        "draws": EXPECTED_DRAWS,
        "group": "mac2B",
        "model": "M3",
        "chains": 4,
        "warmup": 2000,
        "sampling": 2000,
        "threads_per_chain": 3,
        "max_concurrent_fits": 4,
        "stan_seed": 13283435,
        "adapt_delta": 0.99,
        "max_treedepth": 14,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise SystemExit(f"extra10 config {key!r}: expected {expected!r}, got {config.get(key)!r}")

    baseline_path = root / "manifests" / config["analysis_id"] / "original_baseline_hashes.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    for relative, expected in baseline["package_files"].items():
        candidate = root / relative
        actual = sha256(candidate) if candidate.is_file() else "MISSING"
        if actual != expected:
            raise SystemExit(f"original artifact changed: {relative}; expected {expected}, got {actual}")

    raw = root / "raw_data" / "frozen_tests" / config["arm"] / config["protocol"]
    manifest_dir = root / "manifests" / config["analysis_id"]
    total_rows = 0
    for draw in config["draws"]:
        manifest_path = manifest_dir / f"draw_{draw}.csv"
        manifest = pd.read_csv(manifest_path)
        if len(manifest) != EXPECTED_NETWORKS:
            raise SystemExit(f"{manifest_path}: expected 30 rows")
        if set(manifest["group"]) != {"mac2B"}:
            raise SystemExit(f"{manifest_path}: contains a non-mac2B row")
        if manifest["subject_index"].tolist() != list(range(EXPECTED_NETWORKS)):
            raise SystemExit(f"{manifest_path}: subject_index must be 0..29 in order")
        if manifest["network_seed"].tolist() != list(range(20260804, 20260834)):
            raise SystemExit(f"{manifest_path}: network_seed order changed")
        if manifest["episode_id"].nunique() != EXPECTED_NETWORKS:
            raise SystemExit(f"{manifest_path}: episode IDs are not unique")

        outcomes: set[bytes] = set()
        for row in manifest.itertuples(index=False):
            source = raw / f"formal_osla_seed{int(row.network_seed)}" / "mac2B" / "trials.csv"
            trials = pd.read_csv(source, usecols=["episode_id", "trial_id", "action", "outcome"])
            block = trials.loc[trials["episode_id"] == int(row.episode_id)].sort_values("trial_id")
            if len(block) != EXPECTED_TRIALS or block["trial_id"].nunique() != EXPECTED_TRIALS:
                raise SystemExit(f"{source}/episode {row.episode_id}: expected 120 unique trials")
            action = block["action"].to_numpy(dtype=np.int64)
            outcome = block["outcome"].to_numpy(dtype=np.int64)
            if not np.isin(action, (0, 1)).all() or not np.isin(outcome, (0, 1)).all():
                raise SystemExit(f"{source}/episode {row.episode_id}: non-binary data")
            outcomes.add(outcome.tobytes())
            total_rows += len(block)
        if len(outcomes) != EXPECTED_NETWORKS:
            raise SystemExit(f"draw {draw}: expected 30 distinct outcome sequences")
        print(f"draw {draw}: 30 networks x 120 trials; manifest {sha256(manifest_path)}")

    if total_rows != 36000:
        raise SystemExit(f"expected 36,000 resolved rows, got {total_rows}")
    print("PASS: 10 draws, 300 assignments, and 36,000 binary trial rows validated")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    validate(args.root.resolve())


if __name__ == "__main__":
    main()
