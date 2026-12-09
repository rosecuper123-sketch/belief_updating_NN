"""Rebuild one fitting dataset from an approved manifest and frozen trial files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GROUPS = ("mac1A", "mac1B", "mac2A", "mac2B")
CUE = {"mac1A": 0.3, "mac1B": 0.7, "mac2A": 0.3, "mac2B": 0.7}
EXPECTED_NETWORKS = 30
EXPECTED_TRIALS = 120
EXPECTED_EPISODES = 200


def source_file(raw_root: Path, network_seed: int, group: str) -> Path:
    return raw_root / f"formal_osla_seed{network_seed}" / group / "trials.csv"


def prepare(raw_root: Path, manifest_path: Path, out_dir: Path, arm: str) -> None:
    manifest = pd.read_csv(manifest_path)
    required = {"group", "subject_index", "network_seed", "episode_id"}
    missing = required - set(manifest.columns)
    if missing:
        raise SystemExit(f"manifest missing columns: {sorted(missing)}")
    if len(manifest) != len(GROUPS) * EXPECTED_NETWORKS:
        raise SystemExit(f"manifest has {len(manifest)} rows; expected 120")

    out_dir.mkdir(parents=True, exist_ok=True)
    audit_rows: list[dict] = []
    for group in GROUPS:
        block_manifest = manifest.loc[manifest["group"] == group].copy()
        block_manifest = block_manifest.sort_values("subject_index")
        if block_manifest["subject_index"].tolist() != list(range(EXPECTED_NETWORKS)):
            raise SystemExit(f"{group}: subject_index must be exactly 0..29")
        if block_manifest["episode_id"].nunique() != EXPECTED_NETWORKS:
            raise SystemExit(f"{group}: selected episodes are not all distinct")

        rows: list[dict] = []
        outcome_fingerprints: set[bytes] = set()
        for item in block_manifest.itertuples(index=False):
            path = source_file(raw_root, int(item.network_seed), group)
            if not path.is_file():
                raise FileNotFoundError(path)
            trials = pd.read_csv(
                path,
                usecols=["episode_id", "trial_id", "cue_probability",
                         "true_probability", "action", "outcome"],
            )
            available = np.sort(trials["episode_id"].unique())
            if len(available) != EXPECTED_EPISODES:
                raise SystemExit(f"{path}: {len(available)} episodes; expected 200")
            episode = int(item.episode_id)
            selected = trials.loc[trials["episode_id"] == episode].sort_values("trial_id")
            if len(selected) != EXPECTED_TRIALS:
                raise SystemExit(f"{path}, episode {episode}: expected 120 trials")
            if not np.allclose(selected["cue_probability"], CUE[group]):
                raise SystemExit(f"{path}: cue does not match {CUE[group]}")
            action = selected["action"].to_numpy(dtype=np.int64)
            outcome = selected["outcome"].to_numpy(dtype=np.int64)
            if not np.isin(action, (0, 1)).all() or not np.isin(outcome, (0, 1)).all():
                raise SystemExit(f"{path}: action/outcome must be binary")
            outcome_fingerprints.add(outcome.tobytes())
            subject = int(item.subject_index)
            rows.extend(
                {
                    "subject_index": subject,
                    "trial_in_block": trial + 1,
                    "choice": int(action[trial]),
                    "reward": int(outcome[trial]),
                    "p0": CUE[group],
                }
                for trial in range(EXPECTED_TRIALS)
            )
            audit_rows.append({
                "group": group,
                "subject_index": subject,
                "network_seed": int(item.network_seed),
                "episode_id": episode,
                "source": str(path.relative_to(raw_root.parent.parent.parent)),
                "bet_rate": float(action.mean()),
                "outcome_rate": float(outcome.mean()),
            })

        if len(outcome_fingerprints) != EXPECTED_NETWORKS:
            raise SystemExit(f"{group}: selected outcome sequences are not all distinct")
        frame = pd.DataFrame(rows)
        output = out_dir / f"formal_osla__{arm}__{group}_m3_subjects.csv"
        frame.to_csv(output, index=False)
        print(f"{group}: {EXPECTED_NETWORKS} networks x {EXPECTED_TRIALS} trials -> {output}")

    pd.DataFrame(audit_rows).to_csv(out_dir / "resolved_sampling_manifest.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--arm", default="h16_b200")
    args = parser.parse_args()
    prepare(args.raw_root.resolve(), args.manifest.resolve(), args.out_dir.resolve(), args.arm)


if __name__ == "__main__":
    main()

