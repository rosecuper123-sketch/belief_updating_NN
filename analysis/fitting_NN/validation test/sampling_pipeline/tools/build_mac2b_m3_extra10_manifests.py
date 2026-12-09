"""Freeze the ten additional mac2B episode draws with the original RNG semantics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = ("mac1A", "mac1B", "mac2A", "mac2B")
TARGET_GROUP = "mac2B"
NETWORK_SEEDS = tuple(range(20260804, 20260834))
EXPECTED_EPISODES = 200
EXPECTED_TRIALS = 120
MANIFEST_COLUMNS = (
    "group",
    "subject_index",
    "network_seed",
    "episode_id",
    "n_episodes_available",
    "n_trials",
    "bet_rate",
    "true_probability",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def episode_ids(raw_root: Path, group: str) -> np.ndarray:
    first = raw_root / f"formal_osla_seed{NETWORK_SEEDS[0]}" / group / "trials.csv"
    values = np.sort(pd.read_csv(first, usecols=["episode_id"])["episode_id"].unique())
    if len(values) != EXPECTED_EPISODES:
        raise SystemExit(f"{first}: expected {EXPECTED_EPISODES} episodes, found {len(values)}")
    return values


def assigned_mac2b_episodes(raw_root: Path, draw: int) -> np.ndarray:
    """Consume RNG exactly as the original four-group extractor did."""
    rng = np.random.default_rng(draw)
    selected: np.ndarray | None = None
    for group in GROUPS:
        selected = rng.choice(episode_ids(raw_root, group), size=len(NETWORK_SEEDS), replace=False)
    assert selected is not None
    return selected


def build_manifest(raw_root: Path, draw: int) -> pd.DataFrame:
    selected = assigned_mac2b_episodes(raw_root, draw)
    rows: list[dict] = []
    outcome_sequences: set[bytes] = set()
    for subject_index, (network_seed, episode_id) in enumerate(zip(NETWORK_SEEDS, selected)):
        source = raw_root / f"formal_osla_seed{network_seed}" / TARGET_GROUP / "trials.csv"
        trials = pd.read_csv(
            source,
            usecols=["episode_id", "trial_id", "action", "outcome", "true_probability"],
        )
        available = np.sort(trials["episode_id"].unique())
        if len(available) != EXPECTED_EPISODES:
            raise SystemExit(f"{source}: expected {EXPECTED_EPISODES} episodes")
        block = trials.loc[trials["episode_id"] == int(episode_id)].sort_values("trial_id")
        if len(block) != EXPECTED_TRIALS:
            raise SystemExit(f"{source}/episode {episode_id}: expected {EXPECTED_TRIALS} trials")
        action = block["action"].to_numpy(dtype=np.int64)
        outcome = block["outcome"].to_numpy(dtype=np.int64)
        if not np.isin(action, (0, 1)).all() or not np.isin(outcome, (0, 1)).all():
            raise SystemExit(f"{source}/episode {episode_id}: action/outcome must be binary")
        outcome_sequences.add(outcome.tobytes())
        rows.append(
            {
                "group": TARGET_GROUP,
                "subject_index": subject_index,
                "network_seed": network_seed,
                "episode_id": int(episode_id),
                "n_episodes_available": len(available),
                "n_trials": len(block),
                "bet_rate": float(action.mean()),
                "true_probability": float(block["true_probability"].iloc[0]),
            }
        )
    frame = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    if frame["episode_id"].nunique() != len(NETWORK_SEEDS):
        raise SystemExit(f"draw {draw}: episode IDs are not unique within draw")
    if len(outcome_sequences) != len(NETWORK_SEEDS):
        raise SystemExit(f"draw {draw}: outcome sequences are not unique within draw")
    return frame


def assert_old_draw_reproduction(package_root: Path, raw_root: Path) -> None:
    for draw in (20261002, 20261003, 20261004):
        expected = pd.read_csv(package_root / "manifests" / f"draw_{draw}.csv")
        expected = expected.loc[expected["group"] == TARGET_GROUP, list(MANIFEST_COLUMNS)].reset_index(drop=True)
        actual = build_manifest(raw_root, draw)
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, rtol=1e-12, atol=1e-12)
        print(f"reproduced existing mac2B manifest: {draw}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    config_path = root / "config" / "mac2b_m3_extra10.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    raw_root = root / "raw_data" / "frozen_tests" / config["arm"] / config["protocol"]
    assert_old_draw_reproduction(root, raw_root)
    output = root / "manifests" / config["analysis_id"]
    if not args.check_only:
        output.mkdir(parents=True, exist_ok=True)

    index_rows = []
    for draw in config["draws"]:
        frame = build_manifest(raw_root, int(draw))
        target = output / f"draw_{draw}.csv"
        if not args.check_only:
            frame.to_csv(target, index=False)
        index_rows.append(
            {
                "draw": int(draw),
                "rows": len(frame),
                "unique_episodes": int(frame["episode_id"].nunique()),
                "manifest_sha256": sha256(target) if target.is_file() else "CHECK_ONLY",
            }
        )
        print(f"draw {draw}: 30 frozen mac2B assignments")
    if not args.check_only:
        pd.DataFrame(index_rows).to_csv(output / "manifest_index.csv", index=False)


if __name__ == "__main__":
    main()
